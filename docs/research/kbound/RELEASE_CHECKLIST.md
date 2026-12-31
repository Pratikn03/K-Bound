# How to verify the repository and a release

## Checks on a clone

Run these from the root of the repository.

```bash
pip install -e . pytest
python -m pytest tests/test_kga_package.py -q     # the package
bash scripts/smoke_kbound.sh                      # short end-to-end run without data
python paper/check_tables.py                      # tables of the paper against generated tables
```

The Lean proofs need the toolchain named in `formal/lean-toolchain`:

```bash
cd docs/research/kbound/formal
lake exe cache get
bash build.sh
python3 formal_audit.py --build --strict-core
```

The build should report 238 registered declarations. The continuous integration in `.github/workflows/` runs the same
checks and a larger set of tests.

## Checks on a release

Download all files of one release into an empty folder and compare them with the SHA-256 list of that release. Do not
mix files of different releases.

[`KBOUND_RELEASE_SHA256SUMS.txt`](KBOUND_RELEASE_SHA256SUMS.txt) lists 74 maintained files of the earlier version:

```bash
shasum -a 256 -c docs/research/kbound/KBOUND_RELEASE_SHA256SUMS.txt
```

On a clone 69 entries agree and five files are reported as missing. Two of them, `KBOUND_SHORT_RESULT_AUDIT.md` and
`KBOUND_SHORT_THEORY_AUDIT.md`, are now in `archive/audits/`. The other three, `kbound_short_final_draft.pdf`,
`kbound_tmlr.pdf` and `cct20_public_evidence_bundle.zip`, are not in Git. `scripts/verify_release_checksums.py` is
the check of a complete release folder; on a clone it stops with an error at the first missing file.

## What the checks do not show

- They do not repeat the experiments. The scripts, plans and records are in `experiments/kbound/`; the runs need a GPU
  and the data sets named in [DATA.md](../../../DATA.md).
- They do not show that a calibration transfers to other data.
- The camera study in `edge/` has not been carried out, and no result of it is claimed.

Retired PDF and Word builds are kept in
[`archive/stale_publication_builds_2026-09-02/`](archive/stale_publication_builds_2026-09-02/README.md). The evidence of
the release of 23 September 2026 is described in [`next_phase/RELEASE_CHECKLIST.md`](next_phase/RELEASE_CHECKLIST.md).
