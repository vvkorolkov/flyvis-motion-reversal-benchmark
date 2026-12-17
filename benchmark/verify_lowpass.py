"""Exact checks for two speed-dependent direction reversals in a first-order correlator.

Run with Python 3.9+ (standard library). The companion note gives the definitions
and proof. No input files, floating-point optimization, or saved frames are needed.
"""
from fractions import Fraction as Q
from math import comb

MU = Q(11, 32)
LOW = Q(1, 8)
COSINES = (Q(2, 3), Q(-1, 3))
ALPHA = Q(43, 50)
WEIGHT = Q(86717, 100000)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def periodic_score(gain, alpha, cosine):
    """Sum every causal lag exactly using the geometric series for periodic r."""
    period = len(gain)
    require(min(gain) >= LOW and max(gain) <= 1, "gain outside box")
    require(sum(gain) == period * MU, "incorrect gain mean")
    sin_squared = 1 - cosine**2

    def multiply(v, w):
        # Pair (s,t) represents s + i*t*sin(omega).
        return (v[0]*w[0] - sin_squared*v[1]*w[1], v[0]*w[1] + v[1]*w[0])

    step = (alpha*cosine, alpha)
    phase = (Q(1), Q(0))
    numerator = [Q(0), Q(0)]
    for lag in range(1, period + 1):
        phase = multiply(phase, step)
        corr = sum(v * gain[(t-lag) % period] for t, v in enumerate(gain)) / period
        numerator[0] += corr * phase[0]
        numerator[1] += corr * phase[1]
    conjugate = (1-phase[0], phase[1])
    norm = conjugate[0]**2 + sin_squared*conjugate[1]**2
    scale = (1-2*alpha*cosine+alpha**2) / (alpha*MU**2)
    return scale * multiply(numerator, conjugate)[1] / norm


# Polynomials in x use coefficients in ascending order.
def add(*polys):
    out = [Q(0)] * max(map(len, polys))
    for p in polys:
        for k, v in enumerate(p):
            out[k] += v
    return out


def scale(factor, p):
    return [factor * v for v in p]


def product(*polys):
    out = [Q(1)]
    for p in polys:
        new = [Q(0)] * (len(out) + len(p) - 1)
        for i, v in enumerate(out):
            for j, w in enumerate(p):
                new[i+j] += v*w
        out = new
    return out


def transfer_terms(c):
    a = ALPHA
    z = 1+a*a
    base = [z, -2*a*c]
    den = add(product(base, base), scale(-4*a*a*(1-c*c), [1, 0, -1]))
    num = scale(z-2*a*c, [-2*a*c, z])
    return num, den


def gain_constraints():
    # Each entry is (multiplier numerator, Chebyshev terms, upper bound).
    constraints = [(27500, {0: 1}, Q(147,121))]
    for lag, weight in [(2,8591),(4,16171),(8,2742),(10,2962),(16,706)]:
        constraints.append((weight, {lag: -1}, Q(49,121)))
    for i, j, signs, weight in [
        (6,7,(1,1,-1),8107), (1,13,(-1,1,1),3433),
        (6,11,(1,-1,1),5359), (6,13,(1,1,-1),1739),
        (6,17,(1,-1,1),3577), (6,18,(1,-1,1),2168),
    ]:
        constraints.append((weight, dict(zip([i,j,j-i], signs)), Q(147,121)))
    constraints.append((8009, {lag: lag-6 for lag in range(1,6)}, Q(343,121)))
    return constraints


def midpoint_children(values):
    rows = [values]
    while len(rows[-1]) > 1:
        row = rows[-1]
        rows.append([(v+w)/2 for v,w in zip(row, row[1:])])
    return [r[0] for r in rows], [r[-1] for r in reversed(rows)]


def check_polynomial(p):
    # Substitute x=2u-1, convert the power basis to Bernstein on [0,1].
    n = len(p)-1
    powers = [sum(p[j]*comb(j,i)*2**i*(-1)**(j-i) for j in range(i,n+1))
              for i in range(n+1)]
    values = [sum(powers[i]*Q(comb(k,i), comb(n,i)) for i in range(k+1))
              for k in range(n+1)]
    cells = [values]
    for _ in range(3):
        cells = [child for cell in cells for child in midpoint_children(cell)]
    minimum = min(min(cell) for cell in cells)
    require(n == 22 and minimum > Q(1,1000), "polynomial failed strict lower bound")
    return minimum


def shared_bound():
    cheb = [[1], [0,1]]
    for k in range(2,19):
        cheb.append(add(product([0,2],cheb[k-1]), scale(-1,cheb[k-2])))
    terms = []
    penalty = Q(0)
    for weight, coeffs, bound in gain_constraints():
        multiplier = Q(weight,100000)
        terms.extend(scale(multiplier*v,cheb[k]) for k,v in coeffs.items())
        penalty += multiplier*bound
    g_poly = add(*terms)
    num_a, den_a = transfer_terms(COSINES[0])
    num_b, den_b = transfer_terms(COSINES[1])
    p = add(scale(WEIGHT,product(num_a,den_b)), scale(1-WEIGHT,product(num_b,den_a)),
            product(g_poly,den_a,den_b))
    check_polynomial(p)
    floor = 1-penalty
    require(floor == Q(49671,3025000), "unexpected shared lower bound")
    return floor


def block(size, highs):
    return [Q(1) if k in highs else LOW for k in range(size)]


def binary_score_interval(gain, cosine, lags=160):
    """Bound the steady-state score by a rational finite sum and a geometric tail."""
    period = len(gain)
    require(set(gain) <= {LOW, Q(1)}, "expected a binary gain")
    require(sum(gain) == MU * period, "incorrect binary-gain mean")
    require(1 - cosine**2 > Q(1, 4), "tail estimate requires sin(omega) > 1/2")
    # The floor expansion gives r_lag = 2*b*mu-b**2 + (1-b)**2*overlap/P.
    high = [i for i, value in enumerate(gain) if value == 1]
    high_set = set(high)
    corr_floor = 2*LOW*MU - LOW**2
    previous, current = Q(0), Q(1)  # sin(0)/sin(omega), sin(omega)/sin(omega)
    power, total = Q(1), Q(0)
    for lag in range(1, lags+1):
        overlap = sum((index-lag) % period in high_set for index in high)
        corr = corr_floor + (1-LOW)**2 * Q(overlap, period)
        total += power * current * corr
        previous, current = current, 2*cosine*current-previous
        power *= ALPHA
    factor = (1-2*ALPHA*cosine+ALPHA**2) / MU**2
    max_corr = (1+LOW)*MU - LOW
    error = factor * 2 * max_corr * power / (1-ALPHA)
    return factor*total-error, factor*total+error


def check_longer_witnesses():
    expected = {
        10: (("-0.006210", "-0.006209"), ("0.88495", "0.88496")),
        100: (("-0.009859", "-0.009858"), ("0.90850", "0.90852")),
    }
    for copies, limits in expected.items():
        gain = (3*copies)*block(6, {1}) + (2*copies)*block(13, {1,2,7,8})
        for name, cosine, (lower, upper) in zip(("A","B"), COSINES, limits):
            lo, hi = binary_score_interval(gain, cosine)
            require(Q(lower) < lo <= hi < Q(upper), "long-witness check failed")
            print(f"alpha=0.86, P={len(gain)} analytic amplitude check: "
                  f"{lower} < S_{name} < {upper}")


def main():
    gain_a = 10*block(6,{3}) + 4*block(19,{3,4,9,10,15,16})
    gain_b = [Q(25,32),LOW,LOW]
    for name, gain, scene in [('A',gain_a,0),('B',gain_b,1)]:
        scores = [periodic_score(gain,ALPHA,c) for c in COSINES]
        require(scores[scene] < 0 < scores[1-scene], "invalid individual witness")
        print(f"alpha=0.86, witness {name}, P={len(gain)}: "
              f"{float(scores[0]):.12f}, {float(scores[1]):.12f}")
    check_longer_witnesses()
    floor = shared_bound()
    print(f"alpha=0.86, all periods, shared lower bound: {floor} = {float(floor):.12f}")
    # The period-13 waveform reverses both gratings at retention 19/20.
    gain_long_memory = block(13,{0,6,12})
    gain_long_memory[7] = MU
    scores = [periodic_score(gain_long_memory,Q(19,20),c) for c in COSINES]
    require(max(scores) < 0, "invalid long-memory witness")
    print(f"alpha=0.95, shared witness, P=13: {float(scores[0]):.12f}, {float(scores[1]):.12f}")


if __name__ == "__main__":
    main()
