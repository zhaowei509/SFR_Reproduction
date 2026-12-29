"""Reconstruct nine field figures from fitted parameters, snapshots and references."""
from pathlib import Path
import os
import argparse
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
FIGURES = ("17", "18", "19", "20", "21", "22", "23", "D.1", "D.2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=FIGURES)
    args = parser.parse_args()
    out = args.out.resolve()
    if any(out.is_relative_to(b) for b in (ROOT / "experiments", HERE, ROOT / "studies")):
        parser.error("Use a separate output directory.")
    out.mkdir(parents=True, exist_ok=True)
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import curved, dynamic, shear

        # The submission enlarged super- and subscripts on the two densest panels.
        # This optional typography setting depends on the Matplotlib version.
        typesetter = getattr(matplotlib, "_mathtext", None)
        normal = getattr(typesetter, "SHRINK_FACTOR", None)
        for n in args.only or FIGURES:
            print(f"Drawing Figure {n}...", flush=True)
            plt.rcdefaults()
            if normal is not None:
                typesetter.SHRINK_FACTOR = 0.85 if n in ("20", "22") else normal
            if n in ("17", "18", "19", "20"):
                fig = curved.figure(n)
            elif n in ("21", "22", "D.2"):
                fig = dynamic.figure(n)
            else:
                fig = shear.figure(n)
            # Preserve the discrete color in every sample of the coarser grids.
            factor = {"21": 8, "23": 5, "D.1": 4, "D.2": 3}.get(n)
            if factor:
                for ax in fig.axes:
                    for im in ax.images:
                        im.set_data(im.get_array().repeat(factor, 0).repeat(factor, 1))
                        im.set_interpolation("none")
                        im.set_rasterized(False)
                        im.set_resample(False)
            kw = {}
            if n in ("17", "18", "20", "23"):
                kw.update(bbox_inches="tight", pad_inches=0.055 if n == "23" else 0.035)
            path = out / ("Figure_" + n.replace(".", "_") + ".pdf")
            fig.savefig(
                path,
                dpi=720 if factor else 600,
                facecolor="white",
                **kw,
                metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
            )
            plt.close(fig)
            print(path.name, flush=True)
        if normal is not None:
            typesetter.SHRINK_FACTOR = normal


if __name__ == "__main__":
    main()
