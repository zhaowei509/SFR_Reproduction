# Compressive transport in two and three dimensions

These records reproduce the Fixed and SFR comparisons in Table 17, the first two rows of Table 20, the corresponding points in Fig. E.1 and the checks in Sections 6.2.2, 6.4.2 and Appendices D.1 and E.5. The periodic [PINN runs](../pinn/README.md) use the same evaluation grids. The earlier 180-feature curved-domain experiments are separate from the 450-feature comparison here.

## Verify without solving the equations

Run the following from this directory with Python 3.10+ and NumPy. The second command is optional and evaluates 100 saved networks on the CPU.

```sh
python -IB verify.py --out ../../generated/transport
python -IB verify_fields.py --out ../../generated/transport
```

The verifier reads 434 original run records. For each run it integrates the squared error and reference norms over 101 output times, giving the two endpoints half weight, then takes the square root of the ratio of the sums. It regenerates the initial features from each seed, checks the grid hashes, initial, peak and final errors, recorded renewal events, parameter selection and the separation of test and pilot seeds. Table errors are geometric means. Runtimes are arithmetic means of the original elapsed seconds.

| Report | Contents |
| --- | --- |
| `table_cells.csv` | All 18 error, ratio and timing entries for Fixed and SFR in Tables 17 and 20 |
| `additional.csv` | 23 checks on error ranges, ratios, extra test seeds and cost comparisons |
| `by_seed.csv` | Run IDs, relative errors as fractions, times in seconds and update counts |
| `selection.csv` | 82 candidate settings, their pilot scores and the choices passed to the next stage |
| `periodic.csv` | 40 individual results for Fig. E.1, including test-grid hashes |
| `snapshots.csv` | Network IDs, array prefixes and saved time steps for five batches |
| `terminal_fields.csv` | Optional independent final-time error and gradient checks |

Each `records/<batch>/<id>.json` contains the exact task, error sums, elapsed time, initial hashes and renewal history. The batch index lists the runs in their original order and preserves the source and record hashes, preflight checks and independent validation results. Its manifest, receipt, plan and raw prediction hashes identify the original files. The release keeps the reported comparisons and relevant pilot candidates. Unrelated experimental arms are excluded. All selected SFR tasks use the original coefficient-weighted parent sampling and perturbation rule.

The compressed archives in `snapshots/` contain the test grid `Z`, feature parameters `<prefix>_P` and output coefficients `<prefix>_c` with the output bias last. Their array hashes are checked against the original export. The saved steps are 0, 100, 200, 300 on curved domains and 0, 125, 250, 375, 500 on periodic domains. Full prediction files for all 101 times are regenerated during a numerical rerun. The optional field check recomputes reference norms at all output times using inverse characteristics, evaluates the saved final networks and compares analytical network gradients with a finite-difference reference. Add `--batch equal3test` to check only the cube.

## Experiments

Each test batch has ten paired seeds. Fixed and SFR share a seed but may use different initial scales. Each row below gives the actual batch name accepted by the replay command.

| Test batch | Comparison | Pilot selection |
| --- | --- | --- |
| `confirmdisk`, `confirmstar` | Table 17, disk and five-lobed domain, width 450 | `d_stable`, `s_stable` at the reported regularization, four seeds each |
| `disk_hold`, `star_hold` | Same curved-domain settings on fresh seeds | Unchanged |
| `confirm2w`, `check2wtilt` | Table 20 square, width 800, and independent repeat | `p2w`, nine settings per method, three seeds |
| `equal3test` | Fig. E.1 cube, width 1200 | `p3w`, nine settings per method, then `equal3wide` for SFR |
| `asp2base`, `asp3hold` | Direction-dependent initial scales for Fixed versus single-scale SFR | `asp2safe`, `asp3crange`, two seeds per Fixed candidate |
| `v06_cube` | Similar elapsed time, width 3000 for Fixed and 800 for SFR | Direct comparison, 8192 and 4096 fitting points respectively |

The pilot criterion is the smallest geometric mean space–time error within a method. In the second cube sweep, six SFR settings use three new pilot seeds. All meet the limit of 1.25 times the mean runtime of the first-stage winner. The directional and similar-time checks are separate comparisons. Their SFR perturbation scale is 0.30, whereas the main cube result uses 0.25.

In a task, `gap` is the minimum renewal interval, `ridge` is the regularization parameter and `N` is the number of time steps. On the square, `train` and `test` give the number of midpoint nodes per axis. In the cube they give total counts of scrambled Sobol points. The curved domains use `n` fitting points and `test` evaluation points. The two members of each pair are evaluated on the same test grid.

## Numerical reruns

Install NumPy, SciPy and threadpoolctl. The original environment used Python 3.10.15, NumPy 2.1.2 and SciPy 1.15.2. Curved-domain runs use one CPU thread. The two curved-domain repeats and directional pilots additionally import PyTorch. The periodic test runs and main periodic pilots require CUDA. The original device was an RTX 4060 Ti with PyTorch 2.4.1+cu121. All inputs are generated from the archived tasks.

Choose an unused output directory for each command. The first two examples check the implementation or stage a plan without running a time integration. The last two solve one complete trajectory on the CPU and GPU respectively.

```sh
python -IB rerun.py confirmdisk --case Fixed_983201 --preflight --out ../../../transport-check
python -IB rerun.py confirm2w --all --prepare-only --out ../../../transport-plan
python -IB rerun.py confirmstar --case SFR_983301 --out ../../../transport-single
python -IB rerun.py equal3test --case SFR_998601 --out ../../../transport-cube
```

For the full comparison use `--all` in place of `--case <id>`. To list the IDs, inspect the file names in `records/<batch>/` or filter `by_seed.csv` by batch. The replay stages the original sources, checks the equation and implementation, runs the selected jobs, audits the full predictions and prints the archived and new errors and times side by side. Numerical libraries and hardware can change feature choices and elapsed times.

New files are written under the output directory in `solver/results/<batch>/`, `solver/raw/<batch>/`, `solver/checks/` and `solver/logs/`. Keep this workspace outside the repository. Runtime manifests can contain local machine names and library paths.
