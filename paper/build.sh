#!/usr/bin/env bash
# Build paper/paper.tex and paper/paper.pdf from paper/paper.md (pandoc + xelatex + bibtex).
# Figure 1 is drawn with pgfplots from paper/fig1_g0045_hota.csv.
set -euo pipefail
cd "$(dirname "$0")"
pandoc paper.md -s --natbib --bibliography=references.bib -V documentclass=article \
  -V geometry:margin=1in -V fontsize=10pt -V mainfont='Liberation Serif' -V sansfont='DejaVu Sans' -V monofont='DejaVu Sans Mono' -V biblio-style=unsrtnat -V natbiboptions=numbers,sort \
  -V header-includes='\usepackage{pgfplots}\pgfplotsset{compat=1.16}' -o paper.tex
python3 - <<'PY'
import re
s = open("paper.tex").read()
fig = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth,height=5cm,ybar,bar width=4pt,xlabel={sequence (sorted)},
ylabel={HOTA difference},xmin=0,xmax=26,ymajorgrids=true]
\addplot table[x=rank,y=hota_diff,col sep=comma]{fig1_g0045_hota.csv};
\end{axis}
\end{tikzpicture}
\caption{Per-sequence HOTA difference behind G-0045 (D10 stride 12 $-$ LK stride 4, DanceTrack val, 25 sequences), sorted; 20 of 25 are negative.}
\end{figure}
"""
m = re.search(r"\\textbf\{Figure 1\.\}.*?\n\n", s, re.S)
assert m, "Figure 1 paragraph not found"
s = s[:m.start()] + fig + "\n" + s[m.end():]
open("paper.tex", "w").write(s)
PY
xelatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
bibtex paper >/dev/null
xelatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
xelatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
grep -c "Missing character" paper.log || true
grep -o "Output written on paper.pdf ([0-9]* pages" paper.log || true
rm -f paper.aux paper.log paper.out paper.bbl paper.blg
echo "built paper.tex and paper.pdf"
