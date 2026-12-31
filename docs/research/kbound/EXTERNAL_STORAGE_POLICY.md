# External-storage and release policy

The Git release contains the evidence needed to audit claims without embedding redistributable datasets or large derived binaries.

## Tracked in Git

- claim ledger, evidence manifests, seals, checksums, and compact summaries;
- frozen configurations and exact reproduction commands;
- source, tests, Lean files, manuscripts, generated tables, and publication figures;
- small schema-validated per-condition JSON artifacts when redistribution is permitted.

## Stored externally

- raw datasets and licensed corpora;
- model checkpoints and large prediction arrays, except the three CIFAR-10 source models in
  `experiments/kbound/replication_cifar10c_sources/checkpoints/` (about 45 MB each);
- caches, temporary files and partial runs.

Logs of the runs behind the revised paper are in Git, next to the records of each study.

Every external dependency must have a stable environment-variable location, an official acquisition or regeneration procedure, and a checksum when licensing permits. `STORAGE_MANIFEST.json` is the machine-readable index. A test rejects machine-local paths in the maintained Python and shell scripts. Some dated records and receipts name the machine on which they were made.

The existence of an artifact is not sufficient evidence. A promoted result additionally requires a valid schema, the planned seed set, a declared protocol, claim linkage, and a passing evidence seal. Partial and quarantined artifacts remain excluded from manuscript claims.
