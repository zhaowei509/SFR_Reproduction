# Solution and error fields

Run from the repository root with Python 3.10+, NumPy and Matplotlib.

```sh
python -IB figures/fields/plot.py --out generated/fields
python -IB figures/fields/plot.py --out generated/fields --only 17 20 D.1
```

The first command generates nine PDFs. The second shows how to select individual figures. A rerun replaces the selected output files. Plotting reconstructs fields from the archived numerical data without training or time integration. Run the repository checksum check before plotting. No external solver or manuscript files are needed.

| Figure | Input under `experiments/results/` | Reconstruction |
|---|---|---|
| 17 | `followup19/shared19/export/flower_765013_tanh_*`, `followup19/fem19/` | Evaluate the four saved SFR fits on each physical domain and overlay the exact zero contours. |
| 18 | `followup19/geo19/export/compression_{disk,star}_tanh_715301.*` | Evaluate four saved fits at width 180. Check the errors on the diagnostic grid and use a finer grid for plotting. Table 17 uses a separate width-450 run. |
| 19 | `followup19/shared19/export/phase_765013_tanh_*`, `followup19/fem19/` | Use the same domain coordinates as Fig. 17. The zero contours use the finite-element reference at the plotted times. |
| 20 | `followup19/shared19/export/{flower,phase}_*_tanh_55.*`, `followup19/fem19/` | Compute pointwise final RMS errors on the five-lobed domain from all five seeds. The time histories use per-time error energies, geometric means and quartiles. |
| 21 | `jcp21/junction_initial/`, `jcp21/junction_confirm/truth.npz` | Use the two velocity components at scale 0.3. Seed 872421 supplies the arrows. Each error panel averages all five seeds. |
| 22 | `jcp21/helix_initial/sfr_872321_1_300_snap.npz` | Reevaluate the SFR solution and its gradient on three slices and the interior zero surface. Bracket each surface root and check the residual. |
| 23 | `followup19/e19/export/tanh_755101_600.npz`, `followup19/refe19/reference.npz` | Compare the first SFR trajectory and the Fourier reference on the 192 × 192 display grid. |
| D.1 | `followup19/e19/export/tanh_*_600.npz`, `followup19/refe19/reference.npz` | Differentiate the reference spectrally and the fits by the chain rule. Show the pointwise RMS norm of the gradient error over five seeds. |
| D.2 | `jcp21/vortex_confirm/` | Evaluate the exact field and the five pairs of stored fits at four times. Reconstruct the zero curves analytically. |

The script uses the noninteractive Agg backend. It expands each cell by exact repetition in Figs. 21, 23, D.1 and D.2. This preserves each sample's color without interpolation. Font metrics, PDF encoding and rounding may vary across software versions.
