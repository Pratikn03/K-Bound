#!/bin/zsh
# s6_officehome_rules.py, unchanged, in its own environment (scikit-learn 1.9.0), reading the 1.8.0 files of refit_sk18.py
# as the paper's run did (matched exposure of the tabulated run; the two single-candidate rows of the canonical file).
cd "${0:A:h}"; mkdir -p logs; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
for t in old new new504; do
  nice -n 10 python3.11 -B trees18/$t/experiments/kbound/revision_r5_paper_support/s6_officehome_rules.py > logs/$t.s6_sk18.txt 2>&1 || { echo "FAILED $t"; tail -5 logs/$t.s6_sk18.txt; } &
done
wait; echo ALL DONE
