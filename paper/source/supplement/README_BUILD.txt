Supplementary Material, revised version.

Highlighted version (blue = added, red notes = removed; with line numbers):
    pdflatex supp      (run it twice; supp.bbl is included)
Clean version:
    pdflatex supp_clean      (run it twice; supp_clean.bbl is included)

To rebuild the reference list from refs.bib, run "bibtex supp" (or "bibtex supp_clean") after the first pdflatex pass, then two more passes.
The same result without the wrapper file: pdflatex -jobname=supp_clean '\def\revcolor{black}\input{supp}'
The compiled PDFs are in the folder paper/ of the repository (KBound_supplement.pdf is the clean version).
Where the material added in the revision is:
New material is in suppR.tex (Section S20); its tables are the tab_e*.tex files.
The ImageNet-R study is in suppIR.tex (label sec:imagenetr); its tables are tab_r1.tex to tab_r7.tex.
The replication on two more source models is in suppRep.tex (label sec:replication); its tables are tab_rep1.tex to tab_rep4.tex.
The section on published accuracy estimators is in suppP.tex (label sec:pubbase); it holds the results of the comparison (Tables S76 to S79, files tab_p1_regret.tex to tab_p4_other_gaps.tex).
The cost table is tab_cost.tex; the tables of the added controls are tab_random_gate.tex and tab_tolerance.tex.

The section on what is known, what is a special case and what is new is in suppQ.tex (label sec:known-new); it holds Tables S80 to S83 and no result of an experiment of this project.
The section on how the three adapters are implemented is in suppU.tex (label sec:adapters); it holds Table S84.
