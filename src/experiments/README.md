# Experiment scripts

This directory groups exploratory training and comparison scripts. They import the solver and signal model from the repository root.

- `compare_baselines.py`: STCI, unmodulated matched filter, single-window LS, V2 solver, candidate-search, and oracle-window comparisons, including end-to-end CPU runtime.
- `ablation_v3.py`: matched-seed sweep over STCI start count and retained candidate count.
- `test_matlab_port.py`: current solver versus Matlab-derived burn-in and correlation-refinement variants.
- `train_cnn1d_v3.py`: trains the experimental 1D-CNN delay-correction model.
- `train_window_net_v3.py`: earlier MLP correction-head experiment; retained as a negative result, not a recommended method.
- `test_cnn_e2e.py`: evaluates the CNN correction head end-to-end. It requires the trained weights under the root `checkpoints_dk/` folder.

Run experiments through the unified repository entry point from the repository root:

```bash
python main.py --task compare
python main.py --task cnn-train
python main.py --task cnn
python main.py --task mlp
python main.py --task unfold
```

The canonical mathematical solver is in `src/solve_window_v3_core.py` and `src/solve_window_v3_solver.py`; V2 modules are in `src/v2_expp_unfolding/`; Matlab source baselines remain under `Decov_of_unknown_location/`; manuscript sources and manuscript EPS figures remain in `manuscript/`; generated comparison EPS figures go to `results/plots/`.
