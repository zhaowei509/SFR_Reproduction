# Causal PINNs for periodic transport

This study covers Table 20, the PINN curves in Fig. E.1 and the shallow networks in Appendix E.5. It uses our own training runs with the causal weighting and resampling strategy of [Zhao, Xie and Chen](https://doi.org/10.1016/j.jcp.2026.115071). The published Allen–Cahn models belong to [a separate study](../allen_cahn/README.md).

## Offline results

Run these commands from this directory with Python 3.10+ and NumPy.

```sh
python -IB verify.py --out ../../generated/pinn
python -IB evaluate.py --batch ca_full3w512l3 --seed 984301 --out ../../../pinn-check
```

The first command verifies the original sources, pilot decisions, plans, model hashes, learning schedules, resampling events and validation records. It recomputes reference norms from the characteristics and integrates the 101 error and reference sums of squares with half weights at both endpoints. It also checks final gradient errors against the independent checks recorded at training time.

| Report | Contents |
|---|---|
| `table_cells.csv` | Four entries of the PINN row of Table 20 |
| `periodic.csv` | Each of the five checkpoints for five seeds of each deep network. Errors are fractions and times are in seconds |
| `final.csv` | Geometric mean errors in percent, arithmetic mean time in seconds, best and worst space–time errors |
| `pilots.csv` | Three held-out scores per candidate and the selected initial learning rate |

The second command runs an independent forward pass and computes the spatial gradient by the chain rule on the entire final test grid. With no filters it checks all 25 final models. The report is `terminal_fields.csv`. Add `--all-times` to evaluate all 101 outputs and write `full_fields.csv` instead. It evaluates the saved single-precision parameters in double precision and compares with the corresponding archived double-precision evaluations. The manuscript reports the original single-precision evaluations.

## Recorded batches

| Batch | Dimension | Hidden layers × width | Role |
|---|---:|---|---|
| `ca_full2w1024l3` | 2 | 3 × 1024 | Table 20 and Fig. E.1 |
| `ca_full3w512l3` | 3 | 3 × 512 | Fig. E.1 and Appendix E.5 |
| `ca_full3w1280l3` | 3 | 3 × 1280 | Fig. E.1 and Appendix E.5 |
| `ca_full2w800l1` | 2 | 1 × 800 | Appendix E.5 |
| `ca_full3w1200l1` | 3 | 1 × 1200 | Appendix E.5 |

The 2D seeds are 984201–984205 and the 3D seeds are 984301–984305. A curve follows five runs at 50, 100, 200, 250 and 300 thousand Adam steps. Each point includes cumulative training time and one prediction on the test grid at all 101 times. The first four use the checkpoint clock in `learning.json`. The final point uses the complete training time in `score.json`, including the last checkpoint write. Validation during training is included. Hyperparameter selection, exact references, separate checks, gradient evaluation and prediction at earlier checkpoints are excluded.

The 14 pilot trials cover seven architectures, including the two extra widths in the original shallow pilot plan. Each pair uses one common seed. Plans `ca_deepdev2`, `ca_deepdev3`, `ca_compactdev3` and `ca_shallowdev` compare two learning rates for 45,000 steps. The selection score is the median of the unweighted validation PDE loss plus 1000 times the initial loss at steps 35,000, 40,000 and 45,000. The lower median determines the rate. The five test plans and their `.lock` files preserve the choices made before training on the separate test seeds.

## Retraining

Use a CUDA-enabled PyTorch environment with NumPy and SciPy. The records identify PyTorch 2.4.1+cu121 and an NVIDIA GeForce RTX 4060 Ti. See the repository [environment record](../../experiments/solver/environment.json) for the original workstation. CUDA graphs and fused Adam require a supported GPU. No SDTM dependency or external weights are needed.

```sh
python -IB replay.py --out ../../../pinn-trial --batch ca_full3w512l3 --seed 984301 --prepare-only
```

This command only stages the source files and selected plan in a **new** directory outside the package. Run the two commands printed by the script from that directory to train and audit. Alternatively, omit `--prepare-only` and choose a fresh path for automatic training and auditing. Omit `--seed` for the full batch. A pilot seed selects all rate variants for that seed. Results go under `ca/<batch>/<task>/` in the work directory. Each rerun performs fresh initialization and all training steps. Numerical differences and timings depend on the GPU and software environment.

## Provenance

- `source/` contains the unmodified training, optimizer, reference and audit code and JSON plans. The trainer reads only the first task in each of `p2.json` and `p3.json` to specify the equation and test grid.
- `grid2.npy` and `grid3.npy` reproduce the 192 × 192 midpoint grid and the scrambled 8192-point Sobol set. Their raw bytes match the grid hashes recorded by the solver.
- `records/<batch>/<task>/` contains the original configuration, learning log and checkpoint scores. Every test task includes `model300000.npz`. Each batch has an independent `validation.json` from `ca_audit.py`. Keep original line endings for the embedded SHA-256 checks.
- Intermediate weight files, pilot weights and full prediction arrays are omitted. The package retains their logged hashes and per-time error statistics. The training command regenerates these files in the fresh work directory. The archive checker uses the saved records, while `ca_audit.py` in a new run reads its complete set of predictions and checkpoints.
