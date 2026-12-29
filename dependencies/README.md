# Running SFR with public SDTM

Download [SDTM by Wang et al.](https://github.com/Theodore-wgh/SDTM) separately. The setup script combines that checkout with the SFR extensions in this repository. You do not need the original SDTM test datasets.

## Prepare a workspace

From the SFR repository root, use Python 3.10 or newer. The preparation step needs only the standard library. Choose a new workspace outside both repositories.

```sh
git clone https://github.com/Theodore-wgh/SDTM.git ../SDTM
git -C ../SDTM checkout --detach 469ac8f61eac433e65ea7c8d47307fd096637680
python -IB prepare.py --check-sdtm --upstream ../SDTM
python -IB prepare.py ../sfr-sdtm --upstream ../SDTM
```

Alternatively, download the [source ZIP at the same revision](https://github.com/Theodore-wgh/SDTM/archive/469ac8f61eac433e65ea7c8d47307fd096637680.zip). Pass the ZIP file itself or the extracted directory containing `scripts` and `src` to `--upstream`. No private SDTM archive, HDF5 download or prior run is needed for these commands.

The check verifies the 38 upstream inputs listed in [inputs.json](inputs.json) after normalizing line endings. [assemble.py](assemble.py) adds the [SFR modules](sfr/), applies the trainer changes and fixes nested string delimiters for Python 3.10. For the two trainer files, each edit lists the start and end of a zero-based, half-open interval in the upstream file and its replacement lines. Integers refer to existing lines. Strings supply the additions. Assembly happens only in the new workspace. It leaves both repositories untouched.

A successful check reports **51 runtime files**. Install the [numerical dependencies](../README.md#numerical-environment) before running the following commands from the prepared workspace.

```sh
cd ../sfr-sdtm
python -IB experiments/cross/replay_native.py --check --device cpu
python -IB experiments/cross/replay_batch.py --run --study sizes --case At250_987745_fixed --case At250_987745_fft --case At250_987745_omp --device cuda --out replay
```

The batch command solves the one-dimensional Allen–Cahn problem for 1,000 steps from the same seed with Fixed, FFT-R and SFR. Inspect `replay/sizes/comparison.csv`. A different device can change the initial random features even at the same seed. Refer to the [batch guide](../LATER_RUNS.md) for other experiments and the [diagnostic guide](../figures/mechanism/README.md) for measurements of the renewed basis.

Use `replay_native.py` and `replay_batch.py` as the entry points. The published plans in `experiments/cross/` specify the settings for each case. The internal modules `paired.py` and `exp_cases.py` also contain earlier research settings.

## Which data enter the computation?

The original SDTM test loader also computed labels for its own diagnostics. These SFR runs only need the test coordinates from that loader. The assembled trainer builds the same grid with an empty label array. The time integrator constructs its targets from the initial condition and the computed solution. The paper's Burgers and Allen–Cahn errors use the separate reference fields `experiments/solver/reference.h5` and `experiments/solver/ac_reference.h5` included here. Other cases have their own scoring routines.

## Interpreting the checksums

[solver_hashes.json](../experiments/solver_hashes.json) identifies the original workstation inputs, including development scripts and the two SDTM label datasets. It is retained for provenance. In the new workspace, `experiments/solver_runtime.json` identifies the public revision and the exact files assembled for replay. A new case's `comparison.json` records both fingerprints. The launcher validates the runtime files and checks the original manifest against the experiment record separately.

If setup fails, check the revision and the path supplied to `--upstream`, then run `python -IB verify.py --files-only` from the SFR repository root. Use a fresh workspace for another attempt. The separate `--sdtm` option accepts only the original 139-file workstation snapshot for archival comparison.
