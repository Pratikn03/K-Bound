# Exploratory check of a multi-candidate rule (30 December 2026)

Not part of any plan and not in the paper. Both checks use records that were already analysed, so they are exploratory.

Rule: in each condition the gate may choose among frozen, Tent, EATA and SAR; it adapts to the update with the highest lower end of
its interval if that end is above zero, and keeps the frozen model otherwise.

- CIFAR-100-C, both source models: `../cifar100c_second_benchmark/extra_after_plan/menu_check.py`, output in `out/`.
- ImageNet-R: `menu_check_imagenet_r.py`, output in `out/`.

Result in short: with the corruption types represented in calibration the rule had lower regret than every fixed single policy
(resolved, both models) with 0 to 10 harmful choices in 4,800 cells. With the type held out the difference to the best fixed policy
was not resolved. On ImageNet-R it did not beat always using EATA.

Command for the ImageNet-R part, from the repository root (about one minute; versions in
`paper/requirements-analysis-py311.txt`):

    python3.11 experiments/kbound/exploratory_menu_v1/menu_check_imagenet_r.py \
        experiments/kbound/natural_imagenet_r/records/confirmatory.jsonl /tmp/menu_check_imagenet_r.json

The CIFAR-100-C part reads the archive of the results that `../cifar100c_second_benchmark/README.md` describes.
