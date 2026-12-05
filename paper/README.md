# Paper

* `veritasai_paper.md` – readable draft (source of truth for wording).
* `veritasai.tex` – IEEEtran conference version of the same draft. Compile with
  `pdflatex veritasai && pdflatex veritasai` (the figure is read from `generated/`).
  It has been checked statically (all citations resolve) but **not compiled**: the build
  container has no LaTeX distribution.
* `generated/` – tables and figures produced by `python -m ml.report` from `results/`. Never edit by hand.

Rules: every number must trace to a file in `results/`. Accuracy tables stay empty until real
FF++/Celeb-DF runs exist. Author, institution and guide fields are placeholders (`<…>`).
