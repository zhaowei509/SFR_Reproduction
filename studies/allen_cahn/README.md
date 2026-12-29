# Example 7 · Periodic Allen–Cahn

This study covers Table 15, Figure 16 and the two- and three-dimensional reference checks in Appendix C.1. It is independent of the SDTM distribution. Run the commands below from this directory with Python 3.10 or newer. Use a separate directory for all new outputs.

## Offline verification

```sh
python -IB verify.py --out ../../../ac-check
python -IB plot.py --out ../../../ac-check
```

The verifier needs NumPy. Plotting also needs Matplotlib. The commands read the archived records and produce the following files.

| Output | Interpretation |
| --- | --- |
| `table_cells.csv` | The 16 numerical cells in Table 15. The two 3D rows share one CA-Resample error and one training time. |
| `runs.csv` | The 60 paired-method observations and 10 additional Fixed runs. Errors are fractions in this file. |
| `pilots.csv` | All 32 two-seed parameter comparisons for the two cube widths. A missing mean indicates that at least one run did not finish. Only settings with both runs complete enter the selection. |
| `diagnostics.csv` | 14 checks for the improvement factors, shared initial conditions, error histories, section maxima and alternative reference. |
| `Figure_16.pdf` | Three reference fields and two RMS error fields from the archived section, plus error histories computed on the full cube. |

Each method uses all 129 nodes per axis, including both endpoints. The square has 101 output times, the cube 51. The verifier takes the square root of the ratio of the trapezoidal sums of `err2` and `den2` before aggregating across seeds. It checks the per-time norms against those used in the public model evaluation. The original CA metric uses equal time weights. Table 15 uses trapezoidal weights for every method.

| Batch in `data/allen` | Dimension, width | Seeds | Arms |
| --- | --- | --- | --- |
| `bendT2val` | 2, 500 | 997201–997210 | Fixed, SFR |
| `bendJmain800` | 3, 800 | 998801–998810 | Fixed, SFR |
| `bendJfinal1200` | 3, 1200 | 998821–998830 | Fixed, SFR, Same |
| `bendJscreen800`, `bendJedge800` | 3, 800 | 975451–975452 | F0–F9, S0–S5 |
| `bendJscreen1200`, `bendJedge1200` | 3, 1200 | 975451–975452 | F0–F9, S0–S5 |

**Same** is Fixed initialized with the same features and output coefficients as SFR. The verifier compares both sets of hashes and the initial errors. The original manifests and completion records also index exploratory arms. Only the runs listed above are distributed, and the replay filters the original task list accordingly. Source files used by the solver retain the original hashes. The dispatcher omits unused experimental branches. Fixed and SFR both use the smooth symmetric embedding in `src/acbend.py`. The 3D solver uses `src/accompose.py` for the RK4 startup.

The original per-run JSON files contain the task, error sums, device timings and update events. Their `raw_sha` values identify the full predictions saved during the numerical studies. This distribution includes selected section arrays and the recorded full-grid checks. Full prediction files are regenerated on a numerical rerun. Independent reference scores in `data/reference_split` are rescored summaries, linked to each corresponding prediction hash. The offline check does not integrate the PDE.

## Upstream inputs and timing

Zhao et al. released the [CA-Resample model and reference data](https://github.com/Chenrui-Z/Causal-Attention/tree/02a82bbbd6d66cf61f46928090cc154d1c6d1fe6). One checkpoint per dimension was evaluated on the original grid. These models were not retrained for Table 15. The files `data/published2.json` and `data/published3.json` store the independent forward evaluation. Only `models.c0` is used. The training times come from iteration 300,000 in the original notebooks on an RTX 6000 Ada. The reported cumulative seconds include evaluation, plotting and checkpointing. The Fixed/SFR solve times on an RTX 4060 Ti include basis construction, integration and prediction. These timing columns refer to different workloads and hardware.

The pinned paths, sizes, SHA-256 digests and final notebook log lines are in `data/upstream.json`. The [3D release archive](https://github.com/Chenrui-Z/Causal-Attention/releases/download/AC-3D/ac_3d.zip) has a separate digest in `src/ca_assets.json`. See [the upstream license](data/UPSTREAM_LICENSE.txt). The notebooks, weights and dense reference data are fetched only on request. The loader checks hashes before reading the inputs. It reads numeric tensor buffers directly and only inspects the notebook logs.

## Optional numerical reruns

Install NumPy, SciPy, threadpoolctl and PyTorch before preparing the data. Grid preparation imports PyTorch. The full solves and model evaluations require CUDA and originally used PyTorch 2.4.1+cu121. First check the derivatives, Taylor startup, OMP and split reference on the CPU without downloading data.

```sh
python -IB src/replay.py check
```

Prepare the square and cube in fresh directories. Each command needs network access unless you supply `--from-dir /path/to/Causal-Attention` pointing at the pinned checkout. For local 3D preparation place `ac_3d.zip` in that checkout's root. Allow several GB of free disk space for the cube. The 3D reference download alone is 578 MB.

```sh
python -IB prepare.py 2 ../../../ac-square
python -IB prepare.py 3 ../../../ac-cube
```

The commands produce a grid, numeric weights, ordered task files and a copy of the solver under the selected workspace. To try one task, append `--case SFR_997201` to the square solve command. This writes to a separate subdirectory. Run each batch once per fresh workspace. CUDA is required for the following solves and model evaluations.

```sh
python -IB ../../../ac-square/run/replay.py solve bendT2val
python -IB ../../../ac-square/run/replay.py pinn
python -IB ../../../ac-cube/run/replay.py solve bendJmain800
python -IB ../../../ac-cube/run/replay.py solve bendJfinal1200
python -IB ../../../ac-cube/run/replay.py pinn
```

Use the four pilot batch names above with the same cube `solve` command to repeat parameter selection. The original manifests record the pilot settings even when one of the two runs terminated early.

After the complete 1200-feature run and 3D model evaluation, the following commands regenerate the section and rescore the solutions against independent Strang splitting references. The last command runs four CPU spectral solves, culminating in 512 Fourier points per axis and 400 time steps.

```sh
python -IB ../../../ac-cube/run/replay.py slice
python -IB plot.py --data ../../../ac-cube/run --out ../../../ac-cube/plots
python -IB ../../../ac-cube/run/replay.py split
```

Compare `run/allen/<batch>/<arm>_<seed>.json` and `run/published<d>.json` with the corresponding records in `data/`. The independent comparison is written to `run/reference_split/`. Hardware and numerical library differences may change the timing, field hashes and individual feature selections. Hashes in the original records serve to identify the archived artifacts.
