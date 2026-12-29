# Figure sources

Run `python -IB verify.py --plots` from the repository root. The driver recomputes the tables first and writes one PDF per figure under `generated/figures/`. The underscore in `Figure_E_1.pdf` denotes Fig. E.1. The scripts use the archived measurements and mathematical formulas. No manuscript figures are needed as inputs.

| Figures | Source | What is drawn |
| --- | --- | --- |
| 1–2 | [intro.py](overview/intro.py) | Analytic Gaussian pulse and an illustration of feature renewal. Coordinates in the schematic are illustrative. |
| 3–6 | [Accuracy](accuracy/README.md) | Reference solutions, RMS errors, derivative errors and renewal histories |
| 7–13, C.1 | [Mechanism and propagation](mechanism/README.md) | Selection and sampling, repeated refits, resolution, later targets and advection error components |
| 14–15 | [parameters.py](overview/parameters.py) | Retained fractions, renewal counts and errors over 75 tolerance runs and 30 perturbation runs |
| 16 | [Periodic Allen–Cahn](../studies/allen_cahn/README.md) | A section of the 3D field, pointwise RMS errors and error histories over the full grid |
| 17–23, D.1–D.2 | [Solution fields](fields/README.md) | Curved domains, moving interfaces, alternating shears and additional diagnostic fields |
| 24 | [costs.py](overview/costs.py) | Time and error for the paired `followup19/cost19test` runs |
| E.1 | [periodic.py](../modules/periodic.py) and [costs.py](overview/costs.py) | All 19 points in `generated/periodic_comparison.csv`, with one curve per deep PINN architecture |

The plots were checked using the [tested package versions](../requirements-tested.txt). Other Matplotlib or font versions can change labels and spacing. Compare the underlying numerical series before comparing rendered PDFs. File timestamps and embedded PDF metadata can differ.
