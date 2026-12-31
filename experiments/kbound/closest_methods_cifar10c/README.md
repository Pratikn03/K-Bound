# Notes on the closest published methods

Background notes on four published methods that are close to KGA: MORPHEUS, POEM, TTA/ALine and a method based on flip
sets (`notes/zheng.md`). They informed the choice of methods for the CIFAR-100-C benchmark. No table of the paper depends
on this folder.

Two small checks of formulas run without data, from the repository root:

```bash
python3.11 experiments/kbound/closest_methods_cifar10c/notes/aline_formula_check.py
python3.11 experiments/kbound/closest_methods_cifar10c/notes/poem_monitor_arithmetic.py
```

`notes/morpheus_feasibility_check.py` needs the source model and the CIFAR images; its log is in `test_out/`.
