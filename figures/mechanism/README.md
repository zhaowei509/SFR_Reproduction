# Feature renewal and error propagation

From the distribution root, install `requirements-plots.txt` and run

```sh
python -IB figures/mechanism/plot.py --out generated/mechanism
```

The eight PDFs use archived numerical data. This step runs offline on a CPU. Matplotlib 3.8.0 was used to check the rendered figures against the submission.

| Figure | Input under `experiments/results` unless noted | Quantity |
|---|---|---|
| 7 | `rev20/{burg_equal,phase_equal}` | Time histories of the relative errors for four selection and sampling rules |
| 8 | `jcp21/retain` | Paired objective ratios from 64 draws at each of 27 frozen states |
| 9 | `sdtm/analyses/retained_*.z`, `rev20/gain` | Change in objective over 865 updates and the distribution of the new-to-old objective ratio in repeated draws |
| 10 | `sdtm/analyses/focus_*.npz`, reference fields in `experiments/solver`, moving-layer formula in `experiments/cross/extra_truth.py` | Normalized reference and feature slopes in 512 spatial bins. The archived basis profiles average normalized squared slopes over three runs before taking square roots. |
| 11 | `sdtm/analyses/profile_*.z` | After-to-before residual ratio at 21 time offsets. Medians over updates are computed per trajectory before the median and interquartile range over ten seeds. |
| 12 | `rev20/{accept_transport,accept_front}` | Five paired trajectories per problem, with and without the rejection rule |
| 13 | `modules/advection_runs.csv` at the distribution root | Error contributions for the base runs. See also `modules/section5.py`. |
| C.1 | `sdtm/analyses/retained_main500.z` | Retained fraction and objective gaps along three orderings for 450 updates |

## Optional new SDTM measurements

The original untimed probes in `probes/` record the diagnostics behind Figures 9(a), 10, 11 and C.1. They require the SDTM environment described at the distribution root. Give `prepare.py` a new work directory outside this distribution and the [public SDTM checkout](../../dependencies/README.md). The launcher checks the assembled runtime, the archived manifest and the probe hashes before taking measurements.

```sh
python -IB prepare.py ../probe-work --upstream ../SDTM
python -IB figures/mechanism/diagnostics.py ../probe-work check main500
python -IB figures/mechanism/diagnostics.py ../probe-work check grad500
```

These short CPU checks compare trajectories with and without instrumentation. The following commands each run a **full** trajectory. Pass `--case list` in place of a run ID to see the eligible cases for the chosen study.

```sh
python -IB figures/mechanism/diagnostics.py ../probe-work focus main500 --case Bt500_987745_omp --device cuda
python -IB figures/mechanism/diagnostics.py ../probe-work profile grad500 --case Ft500_987745_omp --device cuda
```

Under the workspace's `experiments/cross`, `<study>_retained` contains update records and slope arrays, and `<study>_profile/<case>/profile.json` contains the before/after projections. The launcher runs the original projection hook one case at a time and reports exact agreement separately for the trajectory and for the projections. Floating-point results can vary across devices. Fresh measurements are kept separate from the inputs to `plot.py`.
