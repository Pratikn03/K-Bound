#!/bin/bash
# Builds ../tree_old (saved panels) and ../tree_new (both recomputed CIFAR-10-C panels). Refuses to overwrite an existing tree.
#   bash build_trees.sh        needs ../panel/ (make_panel.py) and the 15-type panel of rerun_cifar10c_15types/colab_results/new_panel
# Folder list: that of the earlier build_trees.sh in corrected_main_panel/, with which every listed generator ran and reproduced its saved result.
# Copies are APFS clones (cp -c): independent files that use no extra space until they are changed.
set -euo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; W="$(dirname "$B")"; R="$(cd "$W/../../.." && pwd)"
K=experiments/kbound; D=docs/research/kbound; X=$K/results
FOLDERS=(kga scripts research_lock
 $D/scripts $D/next_phase $D/paper/generated $D/journal_revision
 $D/release/policy_reconciliation_v1 $D/release/recovered_gemini_evidence_v1
 $K/revision_r1 $K/revision_r2_controls $K/revision_r3_transfer_map $K/revision_r4_rule_comparison $K/revision_r5_paper_support
 $K/poem_aetta $K/necessity_v1 $K/frontier_sweep_v1
 $X/reconciled_panels_v1 $X/stress_grid_multiseed_v1 $X/cifar10c_sar_rebuild_v2 $X/mixed_headtohead_v1
 $X/task3_decision_rules_v1 $X/cifar101_multiseed_v1 $X/win_hunt_v5 $X/win_hunt_v5_imagenetc_ms
 $X/imagenetc_noise_sarfix $X/imagenetc_sar_bncorrected_v2 $X/imagenetc_sar_bncorrected_v2_seed2_restart_20260913
 $X/task4_matched_sar_v1 $X/cifar_paired_array_audit_20260912.Q4GKLg
 $D/archive/superseded_empirical_authorities_2026-09-02 audits/integrity_2026-06-20/camelyon_reconciliation
 $X/imagenetr_protocol_d_multiseed_v1 $X/officehome_protocol_M_v2 $X/mixed_protocol_oof_v2 $X/rxrx1_protocol_J_v1 $X/iwildcam_protocol_H_v2 $X/pacs_multiseed_v1
 $X/so2sat_lcz42_prospective_v1/development_mps_bn_fix_v1 $X/fmow_protocol_L_v1 $X/poverty_protocol_L_dev)
FILES=($D/claim_ledger.json $X/pacs_seed1.json $X/pacs_seed2.json $K/wilds/multiseed_paired_ci.py
 $X/task1_independent_models_replication/task1_mixed_sign_records_checkpoint.json)
for t in tree_old tree_new; do [ -e "$W/$t" ] && { echo "$t exists; remove it first"; exit 1; }; done
[ -d "$W/panel/raw/seed4" ] || { echo "panel/ is missing"; exit 1; }
T="$W/tree_old"
for f in "${FOLDERS[@]}"; do mkdir -p "$T/$(dirname "$f")"; cp -cR "$R/$f" "$T/$f"; done
for f in "${FILES[@]}"; do mkdir -p "$T/$(dirname "$f")"; cp -c "$R/$f" "$T/$f"; done
# the CCT-20 bundle in docs/research/kbound/release can be a cloud placeholder; this is the delivered copy of the same file
cp -c "$R/output/release/KBound_Paper_Release_20260921/reviewer/cct20_public_evidence_bundle.zip" "$T/$D/release/"
# s7 lists the names of the folders win_hunt_v5_*, nothing else
for f in "$R/$X"/win_hunt_v5_*; do if [ -d "$f" ]; then mkdir -p "$T/$X/$(basename "$f")"; fi; done
find "$T" \( -name __pycache__ -o -name .DS_Store \) -prune -exec rm -rf {} +
cp -cR "$T" "$W/tree_new"
python3.11 "$B/put_new_panels.py"
