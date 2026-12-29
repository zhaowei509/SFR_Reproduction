# Rerun the numerical experiments

Use this guide to run new trajectories. To check the reported results from the archived data, follow the [offline instructions](README.md#reproduce-the-tables-and-figures).

For the multidimensional comparisons use [periodic Allen–Cahn](studies/allen_cahn/README.md) for Table 15, [compressive transport](studies/transport/README.md) for Tables 17 and 20 and [causal PINNs](studies/pinn/README.md) for Table 20 and Fig. E.1. Those three guides have their own workspace instructions.

## Working directory and inputs

For SDTM studies, follow the [public SDTM instructions](dependencies/README.md), then change to `experiments/cross` inside the prepared workspace. For the standalone curved-domain and shear studies, you can instead run these commands from the repository root.

```sh
python -IB prepare.py ../sfr-work --standalone
cd ../sfr-work/experiments/cross
```

Run the remaining commands from the chosen `experiments/cross` directory. Preserve file names and line endings and keep Python assertions enabled.

- The CPU studies use NumPy, SciPy and threadpoolctl. The original Windows environment used Python 3.10.15, NumPy 2.1.2 and SciPy 1.15.2. The CUDA studies used PyTorch 2.4.1+cu121 and an RTX 4060 Ti. Use one BLAS thread and avoid concurrent timing jobs.
- For SDTM studies, the directory above `cross` must contain `SDTM-master/`, `solver_runtime.json`, `solver_hashes.json`, `paired.py`, `fast_trainer.py` and `taylor_start.py`. Keep the two HDF5 references in `experiments/solver/`. The geometric solvers use `geometry19/flower.py` and `geometry19/verify.py`.
- The preparation step stages `fem19`, `refe19`, `refc19` and `parent19` from `experiments/results/followup19`. They supply the finite-element, shear and nonsmooth reference fields and the 27 frozen states. Preserve the selected control files in `main500`, `grad500`, `sizes`, `ranking` and `cost_front`. These are inputs to the replay checks.
- Each block lists commands in dependency order. Keep intermediate results. Several drivers reject existing outputs, while others resume or verify completed cases. Use a new workspace for an independent repeat. Stop at the first failed check. Hardware or library changes can alter OMP choices, timings and even the selected widths. A replay that requires identical arrays can then fail.

## Native SDTM plans

The first two commands only inspect the plans. They need Python's standard library and work before solver preparation. The third runs one CPU example. The last launches the entire 90-case `main500` study on CUDA.

```sh
python -IB replay_batch.py --list
python -IB replay_batch.py --list --study sizes
python -IB replay_batch.py --run --study sizes --case At250_987745_fixed --device cpu --out cpu-test
python -IB replay_batch.py --run --study main500 --device cuda --out cuda-test
```

Repeat `--case` to select multiple cases. The launcher follows the plan order and starts each case in its own process through `replay_native.py`. The 18 plans contain 856 cases, including pilots and historical controls. The original scheduler deadlines have expired. This launcher uses a per-solve limit in seconds (`--limit 2400` by default). It stops on the first error and preserves completed outputs. To rerun a study, choose a fresh output directory.

Inspect `OUT/STUDY/comparison.csv` for archived and new space–time errors and solver times. The time columns use the original driver's `wall` field. Setup and launching Python are excluded. The last two columns compare the initial features and prediction file with the archive. A CPU and a CUDA run with the same seed can start from different random features. Use the recorded CUDA environment for the closest comparison.

| Plans | Purpose |
| --- | --- |
| `main500`, `grad500`, `ranking`, `prefix_dev` | Primary, derivative and fixed-budget comparisons and pilot counts |
| `sizes`, `portable`, `burgers_net`, `residual_sweep`, `trigger_dev` | Network width, architecture and renewal parameters |
| `time_step`, `adv_order`, `scaled_step`, `fine_confirm` | Earlier time-refinement studies. The Section 5 controls and finer test grid follow below. |
| `cost_accuracy`, `cost_front`, `front_follow`, `cap19`, `plane_pair` | Additional cost, moving-front, FFT-R and historical 2D controls |

## Reference fields and frozen states

The following optional commands regenerate the three reference sets and the frozen states in separate folders. The last command uses the first three SFR seeds in `main500.json`. It saves the first, middle and last updates for three equations and compares 64 draws at each of the 27 states.

```sh
python -IB domain19/fem.py --out fem-new
python -IB shear19/flow_ref.py --out shear-new
python -IB native19/rough_ref.py --out rough-new
python -IB parent_study/run.py --device cuda --seeds 3 --draws 64 --out parents-new
```

For a short test of the last command use `--device cpu --smoke --out parents-test`. The downstream studies read the staged copies in `fem19`, `refe19`, `refc19` and `parent19`, respectively. To use regenerated inputs, keep a separate working copy and give the new folders those names before starting any dependent batch. Leave the original distribution intact.

## Curved domains, phase separation and shear

These CPU runs cover Tables 5, 6, 16, D.1 and E.2. The compression run here produces the width-180 profiles in Fig. 18. The first command includes the rotating and compressive layers. The shared-scale study uses both development manifests. The budget study selects widths using the new machine's development times.

```sh
python -IB -u geometry19/batch.py --out geo19
python -IB -u domain19/rotation_transfer.py --development --out rotateDev19
python -IB -u domain19/phase_run.py --mode development --out phase19dev
python -IB -u domain19/phase_run.py --mode ablation --out phase19abl
python -IB -u domain19/shared_scale.py
python -IB -u domain19/shared_check.py
python -IB -u rev20/go.py phase20 phase_equal
python -IB -u rev20/go.py prefix20 prefix_phase
python -IB -u rev20/go.py budget20 phase_dev
python -IB -u rev20/go.py budget20 phase_extra
python -IB -u rev20/go.py budget20 phase_budget
python -IB -u shear19/run.py --mode dev --out e19dev
python -IB -u shear19/run.py --mode refine --out e19steps
python -IB -u shear19/run.py --mode test --out e19
```

## Periodic advection and the selection and acceptance tests

The following SDTM runs require CUDA. For Section 5, the first two batches generate paired controls. Use the `independent` batch with 8,192 evaluation points for the reported resolution study. The uniform QR implementation is `advqr20`. The discontinued `adv20` pilot is unnecessary.

```sh
python -IB -u rev20/go.py advqr20 advection_qr
python -IB -u rev20/go.py gap20 gap
python -IB -u rev20/go.py grid20 independent
python -IB -u rev20/go.py initial20 initial
python -IB -u rev20/go.py initial20 confirmation
python -IB -u rev20/go.py initloop20 ready
```

The following commands cover Tables 5, 7, C.1 and E.1, the scale comparison in Appendix E.3 and the single-update diagnostics. The gain and retention analyses reuse the same frozen states. The timing and copy audits and the perturbation probes below require exact agreement with the archived trajectories, including their update records and prediction hashes. A different device or numerical library can interrupt these audits even when the solver completes. Keep the checks enabled and review the new case records separately.

```sh
python -IB -u rev20/go.py burg20 burg_equal
python -IB -u rev20/go.py prefix20 prefix_burg
python -IB -u rev20/go.py accept20 accept_transport
python -IB -u rev20/go.py accept20 accept_front
python -IB -u rev20/go.py timing20 timing
python -IB -u rev20/go.py scale20 scale
python -IB -u rev20/go.py gain20 gain
python -IB -u jcp21/go.py copy_audit copy_main
python -IB -u jcp21/go.py copy_audit copy_extra
python -IB -u jcp21/go.py retain retain_check
python -IB -u jcp21/go.py retain retain
```

## Sensitivity, costs and the DDAD-DT comparison

Complete `retain` before the perturbation study. The two probes verify archived controls in `jcp21/sigma_plan.csv`. Table 19 uses `compare1`. The second startup in `devad2` is a separate diagnostic. The regularization test uses QR at every parameter value.

```sh
python -IB -u jcp21/go.py sigma probe_burgers
python -IB -u jcp21/go.py sigma probe_front
python -IB -u jcp21/go.py sigma sigma_burgers
python -IB -u jcp21/go.py sigma sigma_front
python -IB -u jcp21/go.py benchmark devad1
python -IB -u jcp21/go.py second_start devad2
python -IB -u jcp21/go.py benchmark compare1
python -IB -u regularization19/run.py --device cuda --qr-only --smoke --out reg19qrcheck
python -IB -u regularization19/run.py --device cuda --qr-only --out reg19qr
python -IB -u native19/studies.py --problem cost --stage smoke --out cost19check
python -IB -u native19/studies.py --problem cost --stage dev --out cost19dev
python -IB -u native19/studies.py --problem cost --stage test --out cost19test
python -IB -u native19/studies.py --problem rough --stage smoke --out rough19check
python -IB -u native19/studies.py --problem rough --stage dev --out rough19dev
python -IB -u native19/studies.py --problem rough --stage test --out rough19test
python -IB -u native19/rough_prefix.py
```

For the FFT-R scale limits, use the main single-case replay procedure with the IDs in `cap19.json`, starting with `b_621913_cap14`. The historical batch runner enforces an absolute time limit that has expired.

## Evolving interfaces and reversible transport

The ball and disk studies use the CPU. The square Hamilton–Jacobi study uses CUDA and computes a separate Cole–Hopf reference. For Table 18, `confirm` and `initial` use different test seeds. The initial-scale study compares selection by initial error with selection by space–time error over the full trajectory. Both methods use the same starting features at each scale. The [original protocol](experiments/cross/jcp21/dynamic_protocol.md) is in Chinese. Keep it unchanged because the batch manifests record its checksum.

```sh
python -IB -u jcp21/go.py helix helix_scales
python -IB -u jcp21/go.py helix helix_mesh
python -IB -u jcp21/go.py helix helix_confirm
python -IB -u jcp21/go.py initial_scale helix_initial
python -IB -u jcp21/go.py junction junction_scale
python -IB -u jcp21/go.py junction junction_mesh
python -IB -u jcp21/go.py junction_check junction_check
python -IB -u jcp21/go.py junction junction_confirm
python -IB -u jcp21/go.py initial_scale junction_initial
python -IB -u jcp21/go.py vortex vortex_scale
python -IB -u jcp21/go.py vortex vortex_mesh
python -IB -u jcp21/go.py vortex_check vortex_check
python -IB -u jcp21/go.py vortex vortex_confirm
```

The two `go.py` launchers store each batch manifest and per-case records under their own `results/<batch>/` and arrays under `raw/<batch>/`. The earlier drivers use the specified output directory, often with an `export/` subdirectory. Check completion status, planned IDs and per-case errors before combining results. Keep the recorded times separate from new timings.
