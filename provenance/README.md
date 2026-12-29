# Data provenance

## What the checks cover

[SHA256.json](../SHA256.json) lists the distributed files, excluding the manifest itself, Git metadata and generated reports. From the repository root, `python -IB verify.py --files-only` checks their bytes. This detects altered or missing inputs. The table, reference and saved-model checks in [verify.py](../verify.py) then test the numerical content.

[original_files.csv](original_files.csv) is a separate inventory of 605 files from the original experiment archive for the multidimensional comparisons. Each path is relative to the workstation's `order24` data directory. The inventory records byte counts and SHA-256 hashes computed on the original files. The release check matched these hashes to the run records, including the digests recorded for large prediction arrays.

| Original artifacts | Files | Material in this distribution |
| --- | ---: | --- |
| [Allen–Cahn](../studies/allen_cahn/README.md) solver results | 140 | 70 JSON records with the digests of 70 full prediction arrays. Selected cube sections and independent reference comparisons are included separately. |
| [Transport](../studies/transport/README.md) solver results | 360 | 180 JSON records and their 180 prediction digests from nine paired batches. The saved networks for selected batches appear under `snapshots/`. |
| [Deep transport PINNs](../studies/pinn/README.md) | 105 | 15 scores, 15 prediction digests and 75 weight digests. The 15 final weight files are included. Learning logs identify the four earlier checkpoints per run. |

This inventory covers a subset of the full release. Pilot runs, two shallow PINN configurations, the similar-time cube batch, regenerated plots and older studies have their own records and are covered by the distribution manifest. The 25 trained transport PINNs are distinct from the two public Allen–Cahn checkpoints.

## Experiment records

For Tables 15, 17 and 20 and Figs. 16 and E.1, see the [multidimensional studies](../README.md#find-a-result). The other batches are listed below relative to [experiments/results/](../experiments/results/).

| Manuscript | Records and diagnostics |
| --- | --- |
| Tables 1–4, Figs. 3–6 | `sdtm/main500.z`, `grad500.z`, `ranking.z` and `sdtm/analyses/` for errors, derivative accuracy, retention and renewal histories |
| Tables 5, 7 and C.1, Figs. 7–12 and C.1 | `rev20/` selection, acceptance and gain studies, `followup19/parent19`, `jcp21/retain` and `jcp21/copy_*` |
| Tables 8–11 and B.1, Fig. 13 | `sdtm/` time-step studies, `rev20/independent`, `rev20/initial`, `rev20/confirmation` and `rev20/ready` for advection and initial renewals |
| Tables 12–14, Figs. 14–15 | `sdtm/` width, architecture and threshold sweeps, `jcp21/sigma_*` and `followup19/reg19qr` |
| Tables 6 and 16, Figs. 17–20 | `followup19/` curved-domain studies, including `phase19abl`, saved networks and reference fields. Fig. 18 uses width 180. The separate comparison in Table 17 uses width 450. |
| Tables 18 and D.1, Figs. 21–23, D.1 and D.2 | `jcp21/junction_*`, `jcp21/helix_*`, `jcp21/vortex_*` and `followup19/e19` for evolving interfaces, shear and reversible transport |
| Tables 19, E.1 and E.2, Fig. 24 | `jcp21/compare1`, `rev20/timing`, `rev20/phase_budget`, `rev20/scale` and `followup19/cost19*` for runtime and accuracy |

Files ending in `.z` are zlib-compressed JSON. Read them with `json.loads(zlib.decompress(path.read_bytes()))`. The corresponding plans in [experiments/cross/](../experiments/cross/) list case IDs and seeds. Other batches use per-run JSON or tabular records. The reference values in [modules/](../modules/) provide checks on the results calculated from observations.

For each run, Eq. (25) integrates the squared error and squared reference norms separately over time, with half weight at the two endpoints. The space–time error is the square root of the ratio. Most runs use 101 output times. The three-dimensional Allen–Cahn comparison uses 51.

Some comparisons share control runs. The 64 draws at each of 27 frozen states in the renewal study repeat the refit at that state. They do not represent 64 independent solution trajectories.

## Checking the full archive

The ordinary offline workflow reads the packaged evidence. It does not require the large original archive. If the full archive is available, compare all 605 original files with the inventory by running

```sh
python -IB modules/originals.py --archive /path/to/order24
```

That command hashes the full prediction and checkpoint files directly. The online release of third-party inputs is identified separately in the [Allen–Cahn guide](../studies/allen_cahn/README.md). The pinned revision, upstream file hashes, notebook timing lines and license accompany that study.

## What can be recomputed

- Per-run error sums and elapsed times feed the table checks. Ratios and means are calculated before rounding. Timing verification checks the recorded intervals and aggregations. New timings depend on hardware and workload.
- Numerical reruns regenerate full prediction histories in new directories. The saved-network check instead evaluates the final output and gradient directly from each supplied transport network. For PINNs the independent calculation uses double precision and compares with the recorded double-precision evaluation.
- A hash identifies a particular archived file. A new solve on a different system may follow different feature selections. Compare the new error measures and solver settings as well as the recorded digests.
- Experiment plans and manifests may also list exploratory branches. Each study guide identifies the runs used for the paper. Retaining the original IDs and clocks allows a reviewer to trace every comparison back to its source.
