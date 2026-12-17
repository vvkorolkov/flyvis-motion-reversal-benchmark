"""Verify finite-word dual lower bounds for the analytic first-order correlator.

A word has k+1 consecutive binary samples. Its suffix and prefix of length k
are the states of a stationary de Bruijn flow. For gains inside the box, round
each time independently to a Bernoulli bit conditional on its gain: nonzero
lag products are preserved at distinct times, even if phases recur. The zero
lag uses the original (unrounded) gain variance and its independent box bound. The period-average of
the original gains supplies stationarity by a uniformly random starting phase.
"""
from fractions import Fraction as Q
from map_certificates import COSINES, MU, add, gain_bounds, product, ratio_bound, scale, transfer


def spectral_polynomial(coeff):
    polynomials = [[1], [0, 1]]
    for i in range(2, len(coeff)):
        polynomials.append(add(product([0, 2], polynomials[-1]), scale(-1, polynomials[-2])))
    return add(*(scale(v, polynomial) for v, polynomial in zip(coeff, polynomials)))


def edge_margin(certificate, floor):
    """Lower bound the word-side dual residual on all 2^(k+1) words."""
    denominator = certificate["scale"]
    k = certificate["window"]
    dual = certificate["multipliers"]
    potentials = certificate["potential"]
    if (denominator <= 0 or k < 1 or len(dual) != k + 3 or len(potentials) != 2**k
            or any(type(v) is not int for v in [denominator, *dual, *potentials])):
        raise ValueError("Malformed finite-word dual")
    factor = (1-floor)**2 / MU**2
    a, b = factor.numerator, factor.denominator
    minimum = None
    for word in range(2**(k+1)):
        bit = word & 1
        lag_term = sum(v for lag, v in enumerate(dual[3:], 1) if bit and word & (1 << lag))
        residual = a*lag_term - b*(dual[0] + bit*dual[1] + potentials[word >> 1]
                                    - potentials[word % (1 << k)])
        minimum = residual if minimum is None else min(minimum, residual)
    return Q(minimum, b*denominator)


def frequency_margin(rho, cosine, coefficients):
    """Rational lower bound for H minus its proposed polynomial, all cosines."""
    n, d = transfer(rho, cosine)
    g = spectral_polynomial(coefficients)
    return ratio_bound(add(n, scale(-1, product(g, d))), d, depth=6)


def score_bound(certificate, floor, spectral_residual):
    coeff = [Q(v, certificate["scale"]) for v in certificate["multipliers"]]
    density = (MU-floor)/(1-floor)
    variance, negative, _ = gain_bounds(floor, MU)
    # The zero-lag equation for the unrounded spectral measure has slack:
    # E[g^2]/mu^2 - 1 <= variance; the equality multiplier may have either sign.
    # Only a nonpositive multiplier may safely be multiplied by the cap.
    zeroth = min(Q(0), coeff[2] + spectral_residual)
    return 1 + coeff[0] + density*coeff[1] + variance*zeroth - negative*sum(coeff[3:]) + edge_margin(certificate,floor)


def point_bound(certificate, rho, floor):
    coeff = [Q(v, certificate["scale"]) for v in certificate["multipliers"][2:]]
    weight = Q(certificate['weight'])
    if not 0 <= weight <= 1:
        raise ValueError("Expected a convex combination of carriers")
    if weight == 1:
        h = frequency_margin(rho, COSINES[0], coeff)
    else:
        na, da = transfer(rho, COSINES[0]); nb, db = transfer(rho, COSINES[1])
        denominator = product(da, db)
        numerator = add(scale(weight, product(na, db)), scale(1-weight, product(nb, da)),
                        scale(-1,product(spectral_polynomial(coeff),denominator)))
        h = ratio_bound(numerator,denominator,depth=6)
    return score_bound(certificate, floor, h)
