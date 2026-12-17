"""Typeset the archived contrast report without changing the attested probe driver."""
import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from probe_contrast import CELLS, ROOT, report


def typeset(text):
    """Add the manuscript references and typeset signed readouts as mathematics."""
    start = "We varied constant grating contrast at five carrier frequencies and eight gains."
    if text.count(start) != 1:
        raise ValueError("Unexpected contrast report introduction")
    text = text.replace(
        start, start +
        r" Figure~\ref{fig:contrast-probe} compares the measured gain dependence with"
        r" quadratic scaling. Table~\ref{tab:contrast-exponents} gives the fitted"
        r" exponents for both gain ranges."
    )
    # Only in prose: never change numeric TikZ coordinates or the underlying fits.
    means, n_means = re.subn(
        r"(?<= )([+-]\d+\.\d+)", r"$\1$", text.split(r"\begin{figure}", 1)[0]
    )
    _, sep, rest = text.partition(r"\begin{figure}")
    rest, n_cells = re.subn(
        r"(\bT[45][ab] )(\([+-]\d+\.\d+, [^()]+, [^()]+\))", r"\1$\2$", rest
    )
    if n_means != 3 or n_cells != len(CELLS) or not sep:
        raise ValueError("Unexpected contrast report layout")
    return means + sep + rest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"pilot/results/probe-contrast.json")
    parser.add_argument("--tex", type=Path, default=ROOT/"paper/probe-contrast.tex")
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.tex.parent) as tmp:
        raw = Path(tmp)/"contrast.tex"
        report(argparse.Namespace(input=args.input, tex=raw))
        args.tex.write_text(typeset(raw.read_text()))


if __name__ == "__main__":
    main()
