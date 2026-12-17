#!/usr/bin/env python3
"""Emit manuscript TikZ from raw two-phase scores.

Run: python3 pilot/make_figure.py > paper/pilot-figure.tex
"""
import csv
from decimal import Decimal as D
from pathlib import Path

GAINS = [
    ("constant", "Constant contrast"),
    ("delay_A8", "Peaks 0 and 4, 8"),
    ("delay_B8", "Peaks 0 and 3, 8"),
    ("delay_opt8", "Adjacent peaks, 8"),
    ("memory_A136", "Two block lengths, 136"),
    ("memory_B3", "One peak, 3"),
    ("memory_shared13", "Three full peaks, 13"),
]


def xpos(value):
    if not D("-0.02") <= value <= D("0.08"):
        raise ValueError("Score outside the shared axis")
    return float(50*(value+D("0.02")))


def main():
    path = Path(__file__).resolve().parent / "results" / "scores.csv"
    with path.open(newline="",encoding="utf-8") as source:
        rows = {(r["scene"],r["gain"]):r for r in csv.DictReader(source)}
    if rows.keys() != {(s,g) for s in "AB" for g,_ in GAINS}:
        raise ValueError("Unexpected set of scored conditions")
    print(r"""\begin{figure}[tbp]\centering
\resizebox{\linewidth}{!}{%
\begin{tikzpicture}[x=1cm,y=0.57cm,every node/.style={font=\sffamily\small}]
\definecolor{pilotPOS}{RGB}{12,99,108}
\definecolor{pilotNEG}{RGB}{150,68,17}""")
    for scene in "AB":
        offset = 0 if scene=="A" else 5.73
        title = r"a \quad Slow grating (6.69 Hz)" if scene=="A" else r"b \quad Fast grating (15.20 Hz)"
        print(r"\begin{scope}[xshift="+str(offset)+"cm]")
        print(r"\node[anchor=west,font=\sffamily\bfseries\small] at (0,7.87) {"+title+"};")
        print(r"\draw[black!17] (0,6.5) -- (5,6.5);")
        print(r"\draw[black!58,line width=.6pt] (1,.7) -- (1,7.32);")
        for val in map(D,["-0.02","0","0.02","0.04","0.06","0.08"]):
            x=xpos(val)
            label="0" if val==0 else f"{val:.2f}"
            print(r"\draw[black!68] "+f"({x:.3f},.65) -- ({x:.3f},.48)"+
                  r" node[below,font=\sffamily\scriptsize] {$"+label+"$};")
        print(r"\draw[black!68,line width=.5pt] (0,.65) -- (5,.65);")
        for idx,(gain,label) in enumerate(GAINS):
            y=7-idx
            row=rows[scene,gain]
            if row["calibration_pass"]!="True" or row["control_pass"]!="True":
                raise ValueError(f"Failed control on {scene} {gain}")
            vals=[D(row["D_phase1"]),D(row["D_phase2"])]
            mid=sum(vals)/2
            color="pilotNEG" if max(vals)<0 else "pilotPOS"
            if scene=="A":
                print(r"\node[anchor=east,font=\sffamily\small] at (-.15,"+str(y)+") {"+label+"};")
            # The two endpoints often fall closer than a plotting symbol width.
            lo,hi=sorted(map(xpos,vals))
            print(r"\draw["+color+",line width=.68pt] "+
                  f"({lo:.5f},{y-.14:.3f}) -- ({lo:.5f},{y+.14:.3f}) "+
                  f"({hi:.5f},{y-.14:.3f}) -- ({hi:.5f},{y+.14:.3f}) "+
                  f"({lo:.5f},{y}) -- ({hi:.5f},{y});")
            point=f"({xpos(mid):.5f},{y})"
            shape=" +(-2pt,-2pt) rectangle +(2pt,2pt)" if mid<0 else " circle (2.05pt)"
            print(r"\fill["+color+"] "+point+shape+";")
            if scene=="B" and gain in ("constant","memory_shared13"):
                score=D(row["score_mean"])
                tag="control" if gain=="constant" else "$"+f"{score:.2f}"+r"\times$ control"
                print(r"\node[anchor=west,font=\sffamily\scriptsize,text=black!75] at "+
                      f"({xpos(mid)+.15:.4f},{y})"+" {"+tag+"};")
        print(r"\end{scope}")
    print(r"""\node at (5.36,-.62) {Raw mirror difference $D$ (activity units)};
\end{tikzpicture}}
\caption{FlyVis directional responses in raw model activity units on a common horizontal scale.
Row labels give the waveform and its period in display frames.
Markers show the two-phase mean. End ticks give the phase range, often narrower than a marker.
Circles indicate positive responses and squares indicate reversals.
The constant row shows the 272-frame baseline. Ratios use controls matched by phase and window length.
Scene B is diagnostic. The two negative responses in that panel have phase means of \FastEightPercent{}\% and \FastThreePercent{}\% of the 10-ms tuning peak.}
\label{fig:fly-pilot}
\end{figure}""")


if __name__ == "__main__":
    main()
