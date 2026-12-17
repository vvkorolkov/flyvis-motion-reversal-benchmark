"""Draw the A2 pointwise feasibility maps as vector TikZ. Run from any directory."""
import json
from fractions import Fraction as Q
from pathlib import Path

DATA=Path(__file__).resolve().parent/'data'
STYLES={
    'shared': 'fill=mapRust,draw=mapRust',
    'witness':'fill=mapRust,draw=mapRust',
    'excluded':'fill=mapBlue,draw=mapBlue',
    'unknown':'fill=white,draw=black!70',
    'excluded_A':'fill=black!55,draw=black!55',
    'separate':'fill=mapBlue,draw=mapBlue',
}


def point(x,y,style,radius=2):
    if style == 'separate':
        return fr'\begin{{scope}}[shift={{({x:.4f},{y:.4f})}}]\fill[mapBlue] (0,{1.35*radius:.2f}pt)--({1.35*radius:.2f}pt,0)--(0,{-1.35*radius:.2f}pt)--({-1.35*radius:.2f}pt,0)--cycle;\end{{scope}}'
    if style == 'excluded_A':
        return fr'\begin{{scope}}[shift={{({x:.4f},{y:.4f})}}]\fill[black!55] ({-.78*radius:.2f}pt,{-.78*radius:.2f}pt) rectangle ({.78*radius:.2f}pt,{.78*radius:.2f}pt);\end{{scope}}'
    return fr'\draw[{STYLES[style]}] ({x:.4f},{y:.4f}) circle ({radius}pt);'


def label(x,y,txt,anchor='center'):
    return fr'\node[anchor={anchor}] at ({x:.4f},{y:.4f}) {{{txt}}};'


def main():
    j=json.loads((DATA/'feasibility-map.json').read_text())
    f=json.loads((DATA/'carrier-map.json').read_text())
    xs,ys=j['retentions'],j['floors']
    lines=[r'\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\sffamily\scriptsize}]',
           r'\definecolor{mapRust}{RGB}{168,69,28}\definecolor{mapBlue}{RGB}{18,101,114}',
           label(-.90,5.10,r'\textbf{a}\quad Separate and shared reversal of the two reference gratings','west')]
    # Categorical rows and columns deliberately show samples, without interpolating gaps.
    for i,s in enumerate(xs):
        x=i*.59
        lines.append(fr'\node[rotate=52,anchor=east] at ({x},-.11) {{{float(Q(s)):.3f}}};')
    for i,s in enumerate(ys):
        lines.append(label(-.14,i*.45,str(Q(s)),'east'))
    for row in j['rows']:
        x,y=xs.index(row['rho'])*.59,ys.index(row['floor'])*.45
        lines.append(point(x,y,row['status'],2.6))
        if Q(row['rho'])==Q(43,50) and Q(row['floor'])==Q(1,8):
            lines.append(fr'\draw[black,line width=.7pt] ({x},{y}) circle (4.5pt);')
    lines += [label(4.15,-1.39,r'Retention per frame $\rho$ (listed settings)'),
        r'\node[rotate=90] at (-1.17,2.05) {Minimum gain $b$};',
        point(-.05,-1.84,'excluded_A',2.6),label(.09,-1.84,'Slow excluded','west'),
        point(2.38,-1.84,'separate',2.6),label(2.52,-1.84,'Separate only','west'),
        point(4.95,-1.84,'shared',2.6),label(5.09,-1.84,'Shared','west'),
        point(6.87,-1.84,'unknown',2.6),label(7.01,-1.84,'Joint undecided','west'),
        label(-.90,-2.53,r'\textbf{b}\quad Individual reversal, retention 0.86 and minimum gain 1/8','west')]
    x=lambda v: float(v)*17
    y=-3.40
    for row in f['rows']:
        xx=x(row['frequency_cycles_per_frame'])
        lines.append(point(xx,y,row['status'],2.05))
        if row['label'] in ('A','B'):
            lines += [fr'\draw[black,line width=.6pt] ({xx:.5f},{y}) circle (3.7pt);',
                      label(xx,-3.00,row['label'])]
    for k in range(6):
        xx=x(k/10)
        lines += [fr'\draw ({xx},-3.60)--({xx},-3.68);',label(xx,-3.71,f'{k/10:.1f}','north')]
    lines.extend([r'\draw[black!60] (0,-3.60)--(8.5,-3.60);',
                  label(4.2,-4.35,'Carrier frequency (cycles per display frame)')])
    for xx,st,txt in [(0,'excluded','Excluded by bound'),(3.15,'shared','Reversing signal found'),(6.8,'unknown','Unresolved')]:
        lines += [point(xx,-4.95,st,2.5),label(xx+.12,-4.95,txt,'west')]
    print('\n'.join(lines+[r'\end{tikzpicture}']))


if __name__=='__main__':
    main()
