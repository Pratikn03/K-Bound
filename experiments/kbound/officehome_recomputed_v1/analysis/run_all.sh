#!/bin/zsh
# The paper's Office-Home scripts, unchanged, on the three trees of prepare.py. At most 3 worker processes.
cd "${0:A:h}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
ROOT=../../../..
mkdir -p logs
trees=($@); (( $#trees )) || trees=(old new new504)
for t in $trees; do
  K=trees/$t/experiments/kbound; R=$K/revision_r1/results; S=$K/revision_r5_paper_support
  [[ -e $K/poem_aetta ]] || ln -s ../../../../$ROOT/experiments/kbound/poem_aetta $K/poem_aetta
  echo "== $t $(date +%H:%M:%S)"
  nice -n 10 python3.11 -B $K/revision_r1/e10_natural_heldout.py > logs/$t.e10.txt || exit 1
  if [[ $t == old ]]; then mv $R/e10_natural_heldout.json $R/e10_refit_here.json; mv $K/revision_r1/stored_e10.json $R/e10_natural_heldout.json; fi
  for s in s6_officehome_rules s14_officehome_cost_weighted_gate s4_natural_seed_sweep; do
    nice -n 10 python3.11 -B $S/$s.py > logs/$t.$s.txt 2>&1 || { echo "FAILED $t $s"; tail -5 logs/$t.$s.txt; }
    echo "$t $s done $(date +%H:%M:%S)"
  done
  nice -n 10 python3.11 -B run_part_f.py trees/$t > logs/$t.s10_part_f.txt 2>&1 || { echo "FAILED $t f"; tail -5 logs/$t.s10_part_f.txt; }
done
echo ALL DONE
