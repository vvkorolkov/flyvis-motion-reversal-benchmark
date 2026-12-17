"""Validate intact B3 replication and report checkpoint-000 synaptic interventions."""
import argparse
import json
from pathlib import Path

import numpy as np

W = np.array([.5,.5,-.5,-.5])
MODES = ['intact','leaky_0.1','tangent']
LABELS = ['ReLU','Leaky','Frozen']
CELLS = ['T4b','T5b','T4a','T5a']


def reference_set(contrast, components, background):
    refs = {}
    for r in contrast['rows']:
        if r['wavelength']==12 and r['frequency_hz'] in (2.,5.5):
            tag = 'calibration' if r['frequency_hz']==2 else f"g{r['gain']}"
            if tag!='calibration' or r['gain']==11/32:
                refs[r['dt_ms'],tag] = r
    pair = next(p for p in components['pairs'] if (p['carrier_hz'],p['modulation_hz'])==(4.,2.))
    for k in ('C','U','L','CUL'):
        for r in components['rows']:
            if r['wavelength']==12 and r['name']==pair['condition'][k]:
                refs[r['dt_ms'],k] = r
    for r in background['rows']:
        if r['family']=='quarter' and r['wavelength']==12 and r['gap_frames'] in (0,4):
            refs[r['dt_ms'],f"K{r['gap_frames']}_{r['background']}"] = r
    return refs


def compare(raw,refs):
    max_diff = 0.
    for r in raw['rows']:
        if not r['finite']:
            if r['intervention']=='intact':
                raise ValueError('Intact network failed')
            continue
        cells=np.asarray(r['mean_cell_activity'])
        phase=(cells[:,0]-cells[:,1])/2
        assert np.allclose(phase @ W,r['D_phase'],atol=1e-15,rtol=0)
        if r['intervention']=='intact':
            ref = refs[r['dt_ms'],r['name']]
            difference = abs(cells-np.asarray(ref['mean_cell_activity'])).max()
            max_diff = max(max_diff, difference)
    if max_diff>1e-6:
        raise ValueError(f'Intact B3 replication differs by {max_diff}')
    return float(max_diff)


def summaries(raw,clocks):
    rows = []
    for dt in (10,20):
        peak=max(r['D'] for r in clocks['rows'] if r['kind']=='tuning' and
                 r['mode']=='50-native' and r['dt_ms']==dt and 0<r['frequency_hz']<=12)
        for mode in MODES:
            group={r['name']:r for r in raw['rows'] if r['dt_ms']==dt and r['intervention']==mode}
            assert len(group)==17
            failed=[k for k,r in group.items() if not r['finite']]
            if failed:
                rows.append(dict(dt_ms=dt,mode=mode,quality='nonfinite',failed=failed))
                continue
            control=group['calibration']
            q=np.asarray(control['D_phase'])
            if q.min()*q.max()<=0:
                quality='mixed'
            elif np.min(abs(q)) < .1*peak:
                quality='weak'
            elif max(q)<0:
                quality='flipped'
            else:
                quality='pass'
            gs=sorted(group[k]['gain'] for k in group if k.startswith('g'))
            phase=np.array([group[f'g{g}']['D_phase'] for g in gs])
            def slope(phase):
                if not np.all(phase>0) and not np.all(phase<0):
                    return None
                return float(np.polyfit(np.log(gs),np.log(abs(phase.mean(axis=1))),1)[0])
            response=lambda name:np.mean(group[name]['subtype_mirror_by_phase'],axis=0)
            i=response('CUL')-sum(response(k) for k in 'CUL')
            gray=response('K4_0.5')
            all_final=max(r['max_abs_final_any_node'] for r in group.values())
            rows.append(dict(dt_ms=dt,mode=mode,quality=quality,control_min_phase=min(q),
                calibration=control['D'],calibration_fraction=float(min(abs(q))/peak),
                peak_intact=peak, contrast_exponent=slope(phase) if quality=='pass' else None,
                full=group['CUL']['D'], residual=float(i@W),residual_by_subtype=(i*W).tolist(),
                quarter={k:group[k]['D'] for k in ('K0_0.5','K4_0.0','K4_0.5','K4_1.0')},
                gray_K4_by_subtype=(gray*W).tolist(),max_abs_final_graph=all_final))
    return rows


def material(raw, summary, replication):
    def arr(r,f):
        if f not in r or r[f] is None: return '--'
        if abs(r[f])<5e-7: return r'$\sim 0$'
        if abs(r[f])<.00005:
            mantissa, exponent = f"{r[f]:+.1e}".split("e")
            return rf"${mantissa}\times 10^{{{int(exponent)}}}$"
        return f"${r[f]:+.4f}$"
    reported = [r for r in summary if r['mode'] in ('intact', 'leaky_0.1')]
    included = [r for r in raw['rows'] if r['intervention'] in ('intact', 'leaky_0.1')]
    lines = [
        r"\paragraph{Dependence on the presynaptic transfer function.}",
        r"We tested whether complete suppression of negative presynaptic activity is necessary for the three-tone interaction and the 80-ms gray-gap reversal. For each presynaptic cell $i$, let $a_i$ denote its activity after one second of uniform gray at the chosen step. The original transfer is $h(x)=\max(x,0)$. We replaced it throughout the network with $h(x)+0.1[\min(x,0)-\min(a_i,0)]$. This gives the negative branch a slope of 0.1 and preserves the original value at $a_i$. The graph, weights, time constants and stimulus movies were identical between runs.",
        r"The intact run checks the repeatability of the reference effect. The maximum absolute discrepancy between its subtype means and the original measurements was "
        + f"{replication:.2g}. "
        + r"For the modified network we separately checked that each 2-Hz calibration phase remained positive and reached 10\% of the intact tuning peak at the same step. Given that control, disappearance or sign reversal of the three-tone residual or of the gray-gap response would show sensitivity of the corresponding effect to this perturbation.",
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Intact and leaky presynaptic responses at wavelength 12. $D_2$ is the 2-Hz calibration, $p$ the exponent over all eight gains at 5.5~Hz, and $I$ the response to a 4-Hz carrier with its two sidebands at 2 and 6~Hz minus their separately measured responses. $K=0$ denotes contiguous quarter-steps. The last columns give the responses with an 80-ms uniform gap. All $D$ and $I$ entries are in native membrane-activity units.}\label{tab:synapse-ablation}",
        r"\setlength{\tabcolsep}{2.5pt}\begin{tabular}{rlrrrrrrrr}\toprule ms&Transfer&Control&$D_2$&$p$&$I$&$K=0$&Dark&Gray&Light\\\midrule"
    ]
    for row in reported:
        p = row.get('contrast_exponent')
        fields = [str(row['dt_ms']), LABELS[MODES.index(row['mode'])], row['quality'],
                  arr(row, 'calibration'), '--' if p is None else f'{p:.2f}', arr(row, 'residual')]
        fields += [arr(row.get('quarter', {}), key) for key in ('K0_0.5','K4_0.0','K4_0.5','K4_1.0')]
        lines.append(' & '.join(fields) + r' \\')
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    if not all(r['finite'] for r in included):
        raise ValueError("Invalid intact/leaky condition in the archived sample")
    if not all(r['quality'] == 'pass' and r['residual'] < 0 and r['quarter']['K4_0.5'] < 0 for r in reported):
        raise ValueError("The archived response does not support the stated intact/leaky comparison")
    lines.append(f"All {len(included)} reported condition records were finite. "
                 "The modified network retained its positive calibration at both model steps. "
                 r"The three-tone residual and gray-gap response remained negative with the leaky transfer (Table~\ref{tab:synapse-ablation}). "
                 "These two signs survive a small negative-branch slope in this checkpoint. "
                 "Because the transfer changed throughout the graph, the intervention tests sensitivity to that slope at the network level.")
    at20 = {r['mode']: r for r in reported if r['dt_ms'] == 20}
    contributions = [', '.join(f'{v:+.4f}' for v in at20[key]['residual_by_subtype'])
                     for key in ('intact', 'leaky_0.1')]
    lines.append(r"At 20~ms the signed T4b, T5b, T4a and T5a contributions to $I$ were "
                 + f"$({contributions[0]})$ in the intact network and $({contributions[1]})$ with the leaky transfer.")
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',required=True,type=Path)
    parser.add_argument('--tex',required=True,type=Path)
    args=parser.parse_args()
    read=lambda name:json.loads((args.results/(name+'.json')).read_text())
    refs=reference_set(read('probe-contrast'),read('probe-components'),read('probe-brightness'))
    raw=read('synapse-ablation')
    discrepancy=compare(raw,refs)
    rows=summaries(raw,read('clock-sensitivity'))
    args.tex.write_text(material(raw,rows,discrepancy))
    print('maximum intact cell discrepancy',discrepancy)
    for row in rows:
        print(row)


if __name__=='__main__':
    main()
