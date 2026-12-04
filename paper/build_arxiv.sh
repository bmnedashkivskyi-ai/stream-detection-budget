#!/usr/bin/env bash
# Build an arXiv submission (pdfLaTeX, which arXiv compiles) from paper/paper.md:
#   paper/arxiv/main.tex, main.bbl, fig1_g0045_hota.csv  -> paper/arxiv/stream-detection-budget-arxiv.tar.gz
# The text is the same as paper/paper.tex (build.sh, XeLaTeX); only the engine set-up differs:
# T2A+T1 font encodings and babel (ukrainian, english) for the Ukrainian abstract, and
# \DeclareUnicodeCharacter for the non-ASCII symbols the text uses; microtype without font
# expansion (works with bitmap Cyrillic fonts where cm-super is not installed). A local pdflatex + bibtex
# run checks that it compiles; main.pdf is kept for inspection, not submitted.
set -euo pipefail
cd "$(dirname "$0")"
OUT=arxiv
rm -rf "$OUT"; mkdir -p "$OUT"
HDR='\usepackage[T2A,T1]{fontenc}\usepackage[ukrainian,english]{babel}\usepackage{pgfplots}\pgfplotsset{compat=1.16}\DeclareUnicodeCharacter{2212}{\ensuremath{-}}\DeclareUnicodeCharacter{2264}{\ensuremath{\le}}\DeclareUnicodeCharacter{2265}{\ensuremath{\ge}}\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}\DeclareUnicodeCharacter{2020}{\ensuremath{\dagger}}'
pandoc paper.md -s --natbib --bibliography=references.bib --pdf-engine=pdflatex -V documentclass=article \
  -V geometry:margin=1in -V fontsize=10pt -V biblio-style=unsrtnat -V natbiboptions=numbers,sort -V microtypeoptions=expansion=false \
  -V header-includes="$HDR" -o "$OUT/main.tex"
python3 - "$OUT/main.tex" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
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
m = re.search(r"\\textbf\{Анотація.*?\n\n", s, re.S)
assert m, "Ukrainian abstract paragraph not found"
s = s[:m.start()] + "\\begin{otherlanguage}{ukrainian}\n" + m.group(0).rstrip("\n") + "\n\\end{otherlanguage}\n\n" + s[m.end():]
open(p, "w").write(s)
PY
cp fig1_g0045_hota.csv "$OUT/"
cp references.bib "$OUT/"
cd "$OUT"
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
! grep -E "Missing character|Citation .* undefined|Reference .* undefined|There were undefined" main.log || { echo "missing characters or undefined references (see paper/arxiv/main.log)" >&2; exit 1; }
grep -o "Output written on main.pdf ([0-9]* pages" main.log
tar -czf stream-detection-budget-arxiv.tar.gz main.tex main.bbl fig1_g0045_hota.csv
rm -f main.aux main.out main.blg references.bib
echo "built paper/arxiv/stream-detection-budget-arxiv.tar.gz"
