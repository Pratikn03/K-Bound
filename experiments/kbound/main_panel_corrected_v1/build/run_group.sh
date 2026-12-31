#!/bin/bash
# bash run_group.sh GROUP new|old        run one group of generators in its own copy of tree_new or tree_old
#   GROUP = core | r1_tables | rules | unseen_types | transfer | controls
# The copy is ../work/GROUP_new or ../work/GROUP_old (made here, never overwritten); the base trees stay as they are.
# Groups do not read each other's results: each one runs the upstream steps that it needs in its own copy.
# The order of the steps is that of run_upstream.sh, run_calibration_chain.sh, run_base.sh and run_package.sh in corrected_main_panel/.
#
# KB_PY180 must name an interpreter with scikit-learn 1.8.0 and numpy 2.4.4. The primary results and Tables 6 to 8, 11, S11, S12, S20, S21, S30 to S35, S41, S42,
# S46, S64 and S68 were printed from that version, reconcile_result_panels.py stops under any other one, and make_tables.py of revision_r5 asserts it.
# All other steps use python3.11 (numpy 2.3.5, scikit-learn 1.9.0), the version of their saved results.
# After the run, ONLY the files listed in ../logs/GROUP_TREE_outputs.txt are new. Every other result file of the copy is still the saved one: do not quote it.
set -uo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; W="$(dirname "$B")"; G=${1:?group}; V=${2:?new or old}; T="$W/work/${G}_$V"
[ -n "${KB_PY180:-}" ] || { echo "KB_PY180 is not set (see the header)"; exit 2; }
[ "$("$KB_PY180" -c 'import numpy,sklearn;print(numpy.__version__,sklearn.__version__)')" = "2.4.4 1.8.0" ] || { echo "KB_PY180 has other versions"; exit 2; }
[ "$(python3.11 -c 'import numpy,sklearn;print(numpy.__version__,sklearn.__version__)')" = "2.3.5 1.9.0" ] || { echo "python3.11 has other versions"; exit 2; }
[ -e "$T" ] && { echo "$T exists"; exit 2; }
mkdir -p "$W/work" "$W/logs" "$W/side/${G}_$V"; cp -cR "$W/tree_$V" "$T"; O="$W/side/${G}_$V"; L="$W/logs/${G}_$V"
cd "$T"; touch "$O/start"; sleep 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$B/cap3"
K=experiments/kbound; X=$K/results; S=docs/research/kbound/scripts; R1=$K/revision_r1; R2=$K/revision_r2_controls; R3=$K/revision_r3_transfer_map; R5=$K/revision_r5_paper_support
go() { local n=$1 v=$2 p; shift 2; case $v in 180) p="$KB_PY180";; 190) p=python3.11;; esac
  /usr/bin/time -p nice -n 10 "$p" ${PYOPT:-} "$@" > "${L}_$n.log" 2> "${L}_$n.err"; local e=$?; echo "$n exit $e" | tee -a "${L}_status.txt"; [ $e = 0 ] || exit 1; }
tab() { go "table_$1" 190 -c "import sys; sys.path.insert(0,'$R5'); import make_tables as m; m.$1()"; }
upstream() {
  go reconcile 180 scripts/reconcile_result_panels.py
  go cluster 180 $S/analyze_current_policy_cluster_inference.py
  go interval 180 $S/build_current_policy_interval_diagnostics.py --refresh-existing
  local h; h=$("$KB_PY180" "$B/make_replay_audit.py" "$T" "$O/replay_audit.json"); rm -rf docs/research/kbound/paper/generated/current_cifar_baselines_20260912
  go replay 180 $S/replay_cifar_current_arithmetic.py --audit "$O/replay_audit.json" --audit-sha256 "$h" --out-dir docs/research/kbound/paper/generated/current_cifar_baselines_20260912
  go task3 180 $S/evaluate_task3_decision_rules.py
  go sync 180 scripts/sync_reconciled_panels.py
  go maketables 180 $S/make_tables.py; }
calibration() { local o=output/next_phase/calibration_value_v1; rm -rf $o; mkdir -p $o
  go cal_protocol 180 "$B/calibration_inputs.py" protocol .
  go cal_run 180 $S/run_calibration_value.py run --output $o/report_03
  go cal_run_imagenet 180 $S/run_calibration_value.py run --output $o/attempt_04_imagenet_schema_corrected --datasets imagenetc/tent imagenetc/eata imagenetc/sar
  go cal_final 180 "$B/calibration_inputs.py" final .
  go cal_group_risk 180 $S/run_calibration_value.py group-risk --source-output $o --output $o/group_risk_report_05
  go cal_sources 180 "$B/calibration_inputs.py" sources .
  go cal_tables 180 "$B/render_next_phase_tables.py" .
  go synthesis 180 $S/build_empirical_synthesis.py --replace; }
s8() { go s8_180 180 $R5/s8_other_panels_and_corrections.py --refit-check "$O/s8_180.json"
  go s8 190 $R5/s8_other_panels_and_corrections.py --attach-refit-check "$O/s8_180.json"; }
case $G in
core) upstream; calibration
  go prior_policy_record 190 $K/poem_aetta/run_mixed_headtohead.py --records-dir $X/stress_grid_multiseed_v1 --dataset cifar10c --adapter tent --set-name cifar10c_tent_primary --out-dir "$O/mixed_headtohead"
  go figure5 190 "$B/fig_coordinates.py" . ;;       # quote only its "Figure 5" lines here
r1_tables) upstream
  go e1 180 $R1/e1_coverage_factorial.py 10
  PYOPT=-O go e2 180 $R1/e2_fixed_margin.py         # -O skips two assertions that hold the published Tent counts
  go e8 180 $R1/e8_heldout_family_reliability.py
  go e9 180 $R1/e9_matched_exposure_cost.py
  go e11 180 $R1/e11_frontier_real_grid.py
  go r1tables 180 $R1/make_tables.py
  go s1 190 $R5/s1_frontier_commit_audit.py
  go figureS2 190 "$B/fig_coordinates.py" .          # quote only its "Figure S2" lines here
  tab fig3 ;;
rules) upstream; calibration
  go e9 180 $R1/e9_matched_exposure_cost.py
  go r4 190 $K/revision_r4_rule_comparison/rule_comparison.py
  s8
  go s11_190 190 $R5/s11_cost_weighted_rule.py --out "$O/s11_190.json"
  go s11 180 $R5/s11_cost_weighted_rule.py --attach-other "$O/s11_190.json"
  go s15_180 180 $R5/s15_gates_matched_exposure.py --out "$O/s15_180.json"
  go s15 190 $R5/s15_gates_matched_exposure.py --attach-other "$O/s15_180.json"
  for t in tab_n11 tab_n17 tab_n21; do tab $t; done ;;
unseen_types) upstream; calibration
  go e1 180 $R1/e1_coverage_factorial.py 10
  go e9 180 $R1/e9_matched_exposure_cost.py
  go r4 190 $K/revision_r4_rule_comparison/rule_comparison.py
  s8
  go s5_180 180 $R5/s5_fold_assignment_sensitivity.py --gate-only "$O/s5_180.json"
  go s5 190 $R5/s5_fold_assignment_sensitivity.py --attach-gate "$O/s5_180.json"
  go s9 190 $R5/s9_duplicate_cells.py
  go s7 190 $R5/s7_unseen_type_designs.py --workers 3
  go s10_180 180 $R5/s10_few_cluster_intervals.py --refit-only "$O/s10_180.json"
  go s10 190 $R5/s10_few_cluster_intervals.py --attach-refit "$O/s10_180.json"
  go s12_180 180 $R5/s12_interval_value_by_type.py --workers 3 --out "$O/s12_180.json"
  go s12 190 $R5/s12_interval_value_by_type.py --workers 3 --attach-other "$O/s12_180.json"
  for t in tab_n10 tab_n14 tab_n15 tab_n18 tab_n19; do tab $t; done ;;
transfer)
  go e1 180 $R1/e1_coverage_factorial.py 10
  go e8 180 $R1/e8_heldout_family_reliability.py
  go c3 190 $R2/c3_heldout_severity.py
  go t1 190 $R3/t1_transfer_map.py
  go s3 190 $R5/s3_split_sensitivity.py
  go s13_180 180 $R5/s13_severity_cover_test.py --out "$O/s13_180.json"
  go s13 190 $R5/s13_severity_cover_test.py --attach-other "$O/s13_180.json"
  for t in tab_n5 tab_n6 tab_n20; do tab $t; done ;;
controls) upstream
  E=$K/frontier_sweep_v1/rerun_current_panels
  go e1 180 $R1/e1_coverage_factorial.py 10
  go c1 190 $R2/c1_label_shuffle.py
  go c2 190 $R2/c2_noise_features.py
  go t2 190 "$B/run_t2.py"                            # reads two typed dictionaries of published counts from the tree instead
  go necessity 190 $K/necessity_v1/rerun_current_panels/necessity_nn.py
  go beta_sweep 190 $E/beta_sweep.py
  go beta_tables 190 $E/summarize.py --write
  go episode 190 $E/beta_estimability/episode_beta.py
  go episode_compare 190 $E/beta_estimability/compare_to_sweep.py
  go episode_tables 190 $E/beta_estimability/make_tables.py
  go s2 190 $R5/s2_episode_budget_ranges.py
  for t in tab_n3 tab_n4 tab_n8; do tab $t; done ;;
*) echo "unknown group"; exit 2;; esac
find . -type f -newer "$O/start" | sort > "${L}_outputs.txt"; echo "finished; $(wc -l < "${L}_outputs.txt") files written" | tee -a "${L}_status.txt"
