"""Generate B3 component tables from raw mirror pairs and independent tuning."""
import argparse
import json
from pathlib import Path
import numpy as np

WEIGHTS = np.array([.5,.5,-.5,-.5])
PARTS = ('C','U','L','CU','CL','UL','CUL')


def signed_fold(f):
    return (f+25)%50-25


def calibration(rows, dt):
    points = sorted((r['frequency_hz'],r['D']) for r in rows if r['dt_ms']==dt)
    freq,raw = np.asarray(points).T
    assert freq[0]==0 and freq[-1]==25 and np.all(np.diff(freq)>0)
    peak = max(raw[(freq > 0) & (freq <= 12)])
    odd = raw.copy()
    odd[[0,-1]] = 0
    def curve(f):
        folded = signed_fold(f)
        return np.sign(folded)*np.interp(abs(folded),freq,odd)
    return curve, float(peak)


def readouts(row):
    cells = np.asarray(row['mean_cell_activity'])
    types = (cells[:,0]-cells[:,1])/2
    phases = types @ WEIGHTS
    np.testing.assert_allclose(row['D_phase'],phases,rtol=0,atol=1e-15)
    np.testing.assert_allclose(row['D'],np.mean(phases),rtol=0,atol=1e-15)
    return phases, types


def compute(raw, clock, contrast):
    weights = {'C':1.,'U':(7/22)**2,'L':(7/22)**2}
    tuning = {12:[r for r in clock['rows'] if r['mode']=='50-native' and r['kind']=='tuning'],
              16:[r for r in contrast['tuning'] if r['wavelength']==16]}
    measured = {(r['dt_ms'],r['wavelength'],r['name']):r for r in raw['rows']}
    results = []
    for wl in (12,16):
        for dt in (5,10,20):
            curve, peak = calibration(tuning[wl],dt)
            for pair in raw['pairs']:
                f, m = pair['carrier_hz'], pair['modulation_hz']
                data = {k:readouts(measured[dt,wl,key]) for k,key in pair['condition'].items()}
                freq = dict(C=f,U=f+m,L=f-m)
                d = {k:float(np.mean(data[k][0])) for k in PARTS}
                full = {k:float(np.mean(data['T'+k][0])) for k in 'CUL'}
                exact = {k:weights[k]*full[k] for k in 'CUL'}
                grid = {k:weights[k]*float(curve(freq[k])) for k in 'CUL'}
                info = dict(carrier_hz=f,modulation_hz=m,wavelength=wl,dt_ms=dt,
                            inband=all(abs(v)<=12 for v in freq.values()),
                            peak_in_0_to_12_hz=peak, frequencies_hz=freq,
                            signed_aliased_hz={k:float(signed_fold(v)) for k,v in freq.items()},
                            D=d, prediction_grid=grid,prediction_exact_signed_tones=exact,
                            sum_grid=sum(grid.values()),sum_exact_signed_tones=sum(exact.values()),
                            ratio_to_grid={k:d[k]/grid[k] if grid[k] else None for k in 'UL'},
                            ratio_to_exact={k:d[k]/exact[k] if exact[k] else None for k in 'UL'},
                            components_sum=d['U']+d['C']+d['L'],interactions={})
                for subset in ('CU','CL','UL','CUL'):
                    typ = data[subset][1] - sum(data[k][1] for k in subset)
                    raw_phase = typ @ WEIGHTS
                    info['interactions'][subset] = dict(
                        subtype_half_difference_residual_by_phase=typ.tolist(),
                        subtype_weighted_mean=(typ.mean(axis=0)*WEIGHTS).tolist(),
                        D_residual_by_phase=raw_phase.tolist(), D_residual=float(np.mean(raw_phase)),
                        fraction_of_peak=float(np.mean(raw_phase)/peak))
                # Third-order inclusion-exclusion. A spatially uniform gray movie
                # is identical under reflection and has zero mirror-odd readout.
                third = (data['CUL'][1] - sum(data[k][1] for k in ('UL','CU','CL'))
                         + sum(data[k][1] for k in ('U','L','C')))
                info['third_order_inclusion_exclusion'] = dict(
                    subtype_half_difference_by_phase=third.tolist(),
                    subtype_weighted_mean=(third.mean(axis=0)*WEIGHTS).tolist(),
                    D_by_phase=(third @ WEIGHTS).tolist(),
                    D=float(np.mean(third @ WEIGHTS)))
                results.append(info)
    return results


def tex(rows):
    canonical = [r for r in rows if r['dt_ms']==10 and r['wavelength']==12]
    def original(r):
        return (r['carrier_hz'],r['modulation_hz'])!=(4.,2.)
    initial = [r for r in canonical if original(r)]
    s = [r"\paragraph{Do the spectral components add?}",
         r"At carrier frequency $f$ and modulation frequency $m$, the contrast waveform contains the carrier $C$ and two sidebands $U,L$ at $f\pm m$. "
         r"Their contrast amplitudes are $0.37(11/32)$ for $C$ and $0.37(7/64)$ for each sideband. "
         r"All three start with the same phase. We presented each tone, each pair and the triple, using the same two mirror pairs, and averaged over 250 frames (five seconds). "
         r"Each constituent completes an integer number of cycles in the scored window. "
         r"The six original frequency pairs are accompanied by a further pair whose lines all lie between 2 and 6 Hz.",
         r"\begin{table}[htbp]\centering\small",
         r"\caption{Component addition at $\lambda=12$, $\Delta t=10$ ms. The rule weights the independently measured, interpolated tuning curve by squared relative amplitude. The measured sum adds the three single-tone responses. The last column gives the residual $I=D_{CUL}-D_C-D_U-D_L$ divided by the in-band tuning maximum $T_{\max}$. Responses are means over both phases.}\label{tab:component-addition}",
         r"\begin{tabular}{rrrrrr}\toprule $f$ (Hz)&$m$ (Hz)&Rule&Measured sum&Measured $D_{CUL}$&$I/T_{\max}$\\\midrule"]
    for r in canonical:
        if not original(r): s.append(r"\midrule")
        s.append(f"{r['carrier_hz']:.1f} & {r['modulation_hz']:.1f} & ${r['sum_grid']:+.4f}$ & "
                 f"${r['components_sum']:+.4f}$ & ${r['D']['CUL']:+.4f}$ & "
                 f"${r['interactions']['CUL']['fraction_of_peak']:+.3f}$ "+r"\\")
    s += [r"\bottomrule\end{tabular}\end{table}"]
    ratios = [r['ratio_to_grid'][k] for r in initial for k in 'UL']
    exact = [r['ratio_to_exact'][k] for r in initial for k in 'UL']
    upper = [r['ratio_to_grid']['U'] for r in initial]
    lower = [r['ratio_to_grid']['L'] for r in initial]
    s += [f"For the six original pairs, the twelve separate sideband responses at the reference setting range from {min(ratios):.2f} to {max(ratios):.2f} "
          f"times their corresponding quadratic predictions. The upper-sideband ratios span {min(upper):.2f}--{max(upper):.2f}, and lower-sideband ratios span {min(lower):.2f}--{max(lower):.2f}. Replacing the interpolated tuning values with matched full-amplitude measurements on exactly the same signed tones and time windows gives {min(exact):.2f} to {max(exact):.2f}. "
          f"A locally linear amplitude dependence would give a ratio of {22/7:.2f}."]
    largest = max(initial,key=lambda r:abs(r['interactions']['CUL']['D_residual']))
    z = largest['interactions']['CUL']
    vals = ', '.join(f'{v:+.4f}' for v in z['subtype_weighted_mean'])
    s += [f"Among the six original frequency pairs at 10 ms and wavelength 12, the largest absolute three-tone residual occurs at "
          f"$f={largest['carrier_hz']:.1f}$ and $m={largest['modulation_hz']:.1f}$ Hz. "
          "The signed contributions of T4b, T5b, T4a and T5a to this residual are, respectively, "
          + "$" + vals + "$, summing to $" + f"{z['D_residual']:+.4f}" + "$ in membrane-activity units.",
          r"\begin{table}[htbp]\centering\small",
          r"\caption{Component tests across integration steps and spatial wavelengths. The sign tally compares the tuning rule with $D_{CUL}$ for the six original pairs. The middle column shows the largest absolute residual on those pairs relative to the maximum positive unmodulated readout sampled in $(0,12]$ Hz for that step and wavelength. The right-hand columns give the additional in-band case $(f,m)=(4,2)$ Hz.}\label{tab:component-extension}",
          r"\begin{tabular}{rrrrrr}\toprule $\lambda$ & $\Delta t$ (ms) & Correct signs & $\max |I|/T_{\max}$ & In-band rule & In-band $D_{CUL}$\\\midrule"]
    for wl in (12,16):
        for dt in (5,10,20):
            group = [r for r in rows if r['dt_ms']==dt and r['wavelength']==wl]
            six = [r for r in group if original(r)]
            band = next(r for r in group if not original(r))
            correct = sum(np.sign(r['sum_grid'])==np.sign(r['D']['CUL']) for r in six)
            residual = max(abs(r['interactions']['CUL']['fraction_of_peak']) for r in six)
            s.append(f"{wl} & {dt} & {correct}/{len(six)} & {residual:.3f} & "
                     f"${band['sum_grid']:+.4f}$ & ${band['D']['CUL']:+.4f}$ "+r"\\")
    s += [r"\bottomrule\end{tabular}\end{table}",
          r"Across steps and wavelengths, the tuning rule consistently overestimated the additional in-band response, even though it predicted its sign correctly (Table~\ref{tab:component-extension}). The complete results include signed pair residuals, phase-specific responses and the contribution of each subtype for every setting. "
          r"The residual for the complete stimulus includes all pair interactions and any interaction involving all three tones."]
    return '\n'.join(s)+'\n'


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results',type=Path,required=True)
    cli.add_argument('--tex',type=Path,required=True)
    args=cli.parse_args()
    def data(name): return json.loads((args.results/name).read_text())
    items=compute(data('probe-components.json'),data('clock-sensitivity.json'),data('probe-contrast.json'))
    (args.results/'component-interactions.json').write_text(json.dumps(dict(
        units='model membrane activity',subtype_order=['T4b','T5b','T4a','T5a'],
        weights=WEIGHTS.tolist(),rows=items),indent=2,allow_nan=False)+'\n')
    args.tex.write_text(tex(items))


if __name__=='__main__':
    main()
