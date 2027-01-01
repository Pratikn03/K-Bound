Main text, revised version.

Highlighted version (blue = added, red struck = removed, red notes = moved; with line numbers):
    pdflatex main      (run it twice; main.bbl is included)
Clean version:
    pdflatex main_clean      (run it twice; main_clean.bbl is included)

To rebuild the reference list from refs.bib, run "bibtex main" (or "bibtex main_clean") after the first pdflatex pass, then two more passes.
The same result without the wrapper file: pdflatex -jobname=main_clean '\def\revclean{1}\input{main}'
Requires the ulem and lineno packages (included in TeX Live and MacTeX).
The compiled PDFs are in the folder paper/ of the repository (KBound_main.pdf is the clean version).