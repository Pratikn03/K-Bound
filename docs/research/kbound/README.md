# K-Bound: proofs, earlier sources and scripts

This folder holds the Lean proofs, the scripts of the experiments, and the LaTeX sources of **earlier versions** of
the manuscript. The current manuscript, its supplement and the table map are in [`paper/`](../../../paper/) at the
top of the repository. An overview of the project is in the [main README](../../../README.md).

## What is where

| Folder | Content |
|---|---|
| [`formal/`](formal/README.md) | Lean 4 proofs: 238 registered declarations and their audit |
| `theory_v2/` | Derivation notes and numerical validators |
| `theorem_assumption_completion/`, `theorem_assumption_revision/` | Registers that link statements, assumptions and Lean declarations |
| `paper/`, `kbound_*.tex` | LaTeX sources and generated tables of earlier versions |
| `scripts/`, `runbooks/` | Experiment, analysis and build scripts |
| `tests/` | Tests of these scripts |
| `kbound_pkg/` | Frozen earlier prototype. The maintained package is [`kga/`](../../../kga/README.md) |
| `edge/` | Protocol and software for a camera study that has not been carried out |
| `dashboard/`, `notebooks/`, `figures/` | Dashboard, notebooks and figures of the earlier release |
| `next_phase/`, `journal_revision/`, `gapclose_wave5/`, `g5_finalize/` | Working folders of earlier revisions; names are kept because registers refer to them |
| `vendored_from_elara/`, `appendix_elara_opt/` | Code and notes taken over from an earlier project |
| `audits/`, `manifests/`, `release/` | Dated records and checksums |
| `archive/` | Superseded files, kept for provenance. Retired PDF builds are in [`stale_publication_builds_2026-09-02`](archive/stale_publication_builds_2026-09-02/README.md) |

More documents are listed in [DOCS_INDEX.md](DOCS_INDEX.md). Data sets are described in [DATA.md](../../../DATA.md).

## Terms

- **K-Bound**: the population theory. It uses the margin M, the residual gamma and its bound beta.
- **KGA**: the decision rule for finite samples. It uses a predicted benefit and a radius, not beta.
- **Abstain**: do not commit the update and keep the frozen model.

## Results of the earlier release

The tables in `paper/generated/` belong to the release of September 2026. The numbers of the revised paper are in
[`paper/`](../../../paper/). Two limits of the earlier tables remain in force:

- For CIFAR-10-C, a retrospective Holm adjustment over the six prospectively named contrasts gives 0.09375 for Tent
  against both fixed policies. The comparison is not confirmatory.
- The iWildCam numerical/action row is withheld, because the archived metric is not the official WILDS metric.

## Building the proofs

~~~bash
cd docs/research/kbound/formal
bash build.sh
~~~
