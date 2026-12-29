# Selective renewal of random features for evolution equations via orthogonal matching pursuit

Selective feature renewal (SFR) adapts a random feature basis as the solution evolves. It uses orthogonal matching pursuit to select features to keep and replaces the rest with perturbed copies of the selected features. The network width stays fixed.

Use the archived runs to **reproduce 25 tables and 28 figures** on a CPU. This requires no external datasets, SDTM installation or training. To solve the equations or train a network, see [Run a new experiment](#run-a-new-experiment).

## Reproduce the tables and figures

Run these commands from the repository root in a clean Python 3.11 environment. The first command uses only the standard library. After installation, the checks run offline.

```sh
python -IB verify.py --files-only
python -m pip install -r requirements-tested.txt
python -IB verify.py --references --plots
```

When the script prints `Verification complete.`, open the two outputs below.

- **Tables** — `generated/all_tables.csv` lists 939 entries with reported and recomputed values side by side. Row and column numbers start at one. Skip headers when counting rows and include row labels when counting columns.
- **Figures** — `generated/figures/` contains 28 PDFs. For example, `Figure_E_1.pdf` corresponds to Fig. E.1.

For the tables alone, run `python -IB verify.py` with NumPy installed. You can combine the options below.

| Option | Additional checks or outputs |
| --- | --- |
| `--references` | Reference norms, control predictions, early-time errors and regularization tests |
| `--plots` | One PDF per figure, using the [figure sources](figures/README.md) |
| `--models` | Final solution values and gradients from 100 saved transport networks and 25 trained PINNs. See `terminal_fields.csv` in `generated/transport/` and `generated/pinn/`. |
| `--manuscript PATH` | Compare each entry with the matching `main.tex` if you have the LaTeX source. |

For other Python versions (3.10 or later), use [requirements-plots.txt](requirements-plots.txt) in place of [requirements-tested.txt](requirements-tested.txt). Keep assertions enabled and preserve file names and line endings. Checks overwrite only their own reports in `generated/`.

## Find a result

| Paper | What to inspect | Files under `generated/` |
| --- | --- | --- |
| Section 4 | [Accuracy](figures/accuracy/README.md), [feature selection and renewal](figures/mechanism/README.md) | `sec4/` (Table 6 is in `sec6/`) |
| Section 5 | [Propagation of fitting errors](modules/section5.py) | `sec5/` |
| Section 6 | [Networks and computational cost](modules/section6.py), [solution fields](figures/fields/README.md) | `sec6/` |
| Table 15 and Fig. 16 | [Periodic Allen–Cahn](studies/allen_cahn/README.md) in two and three dimensions | `allen_cahn/runs.csv` |
| Tables 17 and 20 | [Compressive transport](studies/transport/README.md) on curved and periodic domains | `transport/by_seed.csv`, `transport/selection.csv` |
| Table 20 and Fig. E.1 | [Causal PINNs](studies/pinn/README.md) and the cost–accuracy comparison | `pinn/final.csv`, `pinn/periodic.csv`, `periodic_comparison.csv` |

In Fig. E.1, each Fixed or SFR point summarizes ten seeds. Each PINN curve follows five runs through five checkpoints. All 19 points appear in `generated/periodic_comparison.csv`. The [record index](provenance/README.md#experiment-records) maps the tables and figures to their source batches.

The original solver records label Fixed, FFT-R and SFR as `fixed`, `fft` and `omp`. In the selection studies, OMP denotes the selection rule. Unless stated otherwise, errors are geometric means across seeds. Runtimes and update counts are arithmetic means.

## Run a new experiment

Use a fresh directory outside the repository. The transport drivers can record machine names and library paths there. New results stay separate from the archived measurements used by `verify.py`.

| Experiment | How to start |
| --- | --- |
| One-dimensional problems and SDTM-based comparisons | [Set up public SDTM](dependencies/README.md) and run the one-seed Allen–Cahn comparison with Fixed, FFT-R and SFR. The original SDTM label files are unnecessary. |
| Feature ablations, time refinement, curved domains and cost studies | Follow the [batch guide](LATER_RUNS.md) for the execution order, shared controls and CPU or CUDA requirements. |
| Periodic Allen–Cahn in 2D and 3D | [Prepare the reference fields and published CA-Resample weights](studies/allen_cahn/README.md#optional-numerical-reruns). The 3D reference download is about 578 MB. |
| Multidimensional transport | [Run the transport checks](studies/transport/README.md) or repeat one trajectory. |
| PINNs for periodic transport | [Stage a training run](studies/pinn/README.md#retraining) or train and evaluate a full batch on CUDA. |

Table 15 uses [published Allen–Cahn checkpoints and training logs](studies/allen_cahn/README.md#upstream-inputs-and-timing). Table 20 uses [transport PINNs trained for this study](studies/pinn/README.md#recorded-batches). The timing protocols and hardware differ. Runtimes vary across machines, and the same seed can give different initial features on CPU and GPU.

### Numerical environment

For SDTM, install PyTorch in a separate Python 3.10 environment. The [original GPU runs](experiments/solver/environment.json) used PyTorch 2.4.1+cu121 and an RTX 4060 Ti. From the repository root, install the remaining packages and list the experiment plans.

```sh
python -m pip install -r requirements-rerun.txt numpy==2.1.2
python -IB experiments/cross/replay_batch.py --list
```

The second command checks all 18 plans without starting a solve. For CPU checks with PyTorch 2.2, use NumPy 1.26.4 instead.
