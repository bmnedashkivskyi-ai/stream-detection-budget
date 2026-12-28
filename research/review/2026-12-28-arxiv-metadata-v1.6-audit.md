claim-audit: paper/arxiv_metadata.md @ working tree (re-audit of paper/arxiv_metadata.v1.6.diff; previous: v1.5 audit 2026-12-23, clear)
Verdict: clear
Numbers:
- "twenty-two research questions" / title "Twenty-Two" → paper/paper.md abstract and title; Ledger: Goal 22 closed; verified by running `rg -n 'wenty-[Tt]wo' paper/paper.md`
- "28 pages" → paper/arxiv/main.log "Output written on main.pdf (28 pages" ; verified by running `rg 'Output written' paper/arxiv/main.log`
- "12 tables" → 12 "Table: Table N" lines in paper.md (Table 12 = Goal 22); verified by running `grep -c '^Table: Table' paper/paper.md`
- "1 figure" → unchanged; figure count in main.tex checked; verified by running `rg -c 'begin\{figure' paper/arxiv/main.tex`
- "10.5281/zenodo.25699876" → Ledger: Release v1.6: publication copy pushed, tagged and released; read only
- "about 2 HOTA on all three" → d28_reported_output.txt S = +2.256 (PersonPath22), +1.964 (MOTSynth), +1.663 (Caltech); verified by running `head -60 research/diagnostics/d28_reported_output.txt`
- "LK's own loss from every frame to stride 8" (no figure given) → d28_posthoc_output.txt E = +5.036 / +1.158 / −0.639; read only
- Abstract length 1908 characters (≤1920) → verified by running python len() of the paragraph under the Abstract heading
Claims:
- "In an exploratory diagnosis on these used videos, replacing the light boxes by RT-DETR's gained about 2 HOTA on all three, so they do not explain the contrast" → tested: D10rt − D10 stride 12 HOTA on 120 used videos; labelled exploratory; S equal across sets within noise (unpaired CIs include 0); OK (note: "about 2" covers 1.66 on Caltech; acceptable rounding, paper uses same wording)
- "post hoc, it follows LK's own loss from every frame to stride 8" → tested: 3-set pattern of E; labelled post hoc; OK (Caltech E is negative, i.e. a gain, which "follows" covers; not stated as cause)
- Removed "why is unknown…" sentence → no longer contradicts the diagnosis; OK
- Oracle sentence removal → no other statement depends on it ("No trigger rule tried passed", counts unchanged); OK
- Comments/title/DOI lines → OK
Previous findings: v1.5 audit clear, no open findings.
