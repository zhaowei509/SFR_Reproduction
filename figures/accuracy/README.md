# Accuracy and update histories (Figures 3–6)

From the repository root, use a Python environment with NumPy, h5py and Matplotlib.

```sh
python -IB figures/accuracy/plot.py --out generated/accuracy
```

The script draws four vector PDFs from the archived measurements and exact formulas. Existing PDFs of the same names in the chosen output directory will be replaced. Neither LaTeX nor SDTM is needed.

| Output | Inputs and calculation |
|---|---|
| Figure_3.pdf | Read the Burgers and Allen–Cahn reference profiles from `experiments/solver/*.h5`. Compute compressive transport analytically. The archived spatial RMS maps in `experiments/results/sdtm/analyses/maps_layers.npz` are indexed by `experiments/cross/maps_layers.json`. Each squared spatial RMS norm is checked against the mean squared error norm of the ten paired runs. |
| Figure_4.pdf | Use all 90 records in `experiments/results/sdtm/main500.z`. Plot geometric means and interquartile ranges of the relative error, mean cumulative update counts and the range of the last FFT-R reset times. |
| Figure_5.pdf | Compute the exact reaction fronts in Example 4. Check the tracked zero and its slope at all three times. |
| Figure_6.pdf | Compute solution and derivative errors from all 60 records in `experiments/results/sdtm/grad500.z`. Validate the space–time norms and identify the marked SFR trajectory from its seed. |

The `fixed`, `fft` and `omp` archive identifiers denote Fixed, FFT-R and SFR, respectively. The panel and curve geometry were checked with Matplotlib 3.8. Font metrics may vary across installations.
