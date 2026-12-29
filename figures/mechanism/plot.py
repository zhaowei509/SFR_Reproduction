"""Recompute and plot Figures 7–13 and C.1 from archived diagnostic data."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean
import sys
import zlib

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import _mathtext


def scripts(scale):
    """Match the printed subscript sizes on Matplotlib versions with this setting."""
    if hasattr(_mathtext, "SHRINK_FACTOR"):
        _mathtext.SHRINK_FACTOR = scale


from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/cross"))
ARCH = ROOT / "experiments/results"
DATA = ARCH / "sdtm/analyses"
META = {"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}
NUMBERS = {
    "equal_curves": 7,
    "retention_test": 8,
    "recovery_stages": 9,
    "focus": 10,
    "profile_ratio": 11,
    "acceptance_history": 12,
    "retained": "C_1",
}


def save(fig, name):
    output = DEST / f"Figure_{NUMBERS[name]}.pdf"
    fig.savefig(output, dpi=720, metadata=META)
    plt.close(fig)
    print(output.name, flush=True)


def readruns(name):
    folder = ARCH / name if "/" in name else ARCH / "rev20" / name
    desc = json.loads((folder / "manifest.json").read_bytes())
    assert desc["status"] == "complete" and len(desc["plan"]) == len(desc["runs"])
    rows = []
    for task, meta in zip(desc["plan"], desc["runs"]):
        raw = (folder / (task["id"] + ".json")).read_bytes()
        assert sha256(raw).hexdigest() == meta["sha"]
        record = json.loads(raw)
        assert (
            task == record["task"] and meta["id"] == task["id"] and meta["status"] == record["status"]
        )
        rows.append(record)
    return rows


def archived(name):
    return json.loads(zlib.decompress((DATA / (name + ".z")).read_bytes()))


INK = "#232937"
BLUE = "#0072B2"
AMBER = "#C34909"
GREEN = "#00856C"
PURPLE = "#80549C"
GREY = "#566476"

EXPERIMENT_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.1,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#758092",
    "axes.linewidth": 0.48,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelpad": 2.2,
    "legend.frameon": False,
    "legend.fontsize": 8.35,
}


def sty(ax, title):
    ax.grid(axis="y", color="#D9DEE5", lw=0.42)
    ax.set_title(title, loc="left", pad=5.3)
    ax.tick_params(pad=2)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())


def fmt(x, p=None):
    return f"{x:g}"


def key(fig, handles, labs, ncol, y=0.999):
    fig.legend(
        handles,
        labs,
        ncol=ncol,
        loc="upper center",
        bbox_to_anchor=(0.51, y),
        handlelength=2.4,
        columnspacing=1.26,
        handletextpad=0.42,
        borderaxespad=0.08,
    )


def selection():
    """Figure 7. Temporal error at the common relative tolerance."""
    names = ["Random", "Coefficient", "OMP + fresh", "SFR"]
    choices = ["random", "coef", "fresh", "sfr"]
    colors = [GREEN, INK, AMBER, BLUE]
    styles = [(0, (1.35, 1.55)), (0, (4, 1.6)), (0, (5, 1.5, 1.2, 1.5)), "-"]
    fig, aa = plt.subplots(1, 2, figsize=(4.79, 2.22))
    fig.subplots_adjust(left=0.090, right=0.982, bottom=0.197, top=0.766, wspace=0.25)
    for j, (a, study, T) in enumerate(zip(aa, ["burg_equal", "phase_equal"], [1, 8])):
        rows = readruns(study)
        t = np.linspace(0, T, 101)
        h = []
        for i, m in enumerate(choices):
            block = [r for r in rows if r["task"]["rule"] == m]
            e = np.array([np.sqrt(np.array(r["error2"]) / r["den2"]) for r in block])
            y = np.exp(np.mean(np.log(e), axis=0))
            (line,) = a.plot(
                t,
                (np.log10(y) if not j else 100 * y),
                lw=1.16 if i < 3 else 1.38,
                ls=styles[i],
                color=colors[i],
                solid_capstyle="round",
                dash_capstyle="round",
            )
            h.append(line)
        a.set_xticks(np.linspace(0, T, 6 if not j else 5))
        a.set_xlim(0, T)
        a.set_xlabel("$t$", labelpad=0)
        a.xaxis.set_major_formatter(FuncFormatter(fmt))
        if not j:
            a.set_ylim(-14.4, 0.3)
            a.set_yticks([-14, -12, -10, -8, -6, -4, -2, 0])
            a.set_ylabel(r"$\log_{10} E_i$", labelpad=1)
        else:
            a.set_ylim(0, 6.35)
            a.set_yticks([0, 1, 2, 3, 4, 5, 6])
            a.set_ylabel(r"$100\,E_i$", labelpad=1.8)
        sty(a, ["(a)  Burgers", "(b)  Phase separation"][j])
    key(fig, h, names, 4)
    save(fig, "equal_curves")


RETENTION_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.55,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#1c273c",
    "axes.labelcolor": "#1c273c",
    "axes.edgecolor": "#788696",
    "xtick.color": "#283245",
    "ytick.color": "#283245",
    "legend.frameon": False,
}
col = ["#284e8a", "#c65217", "#0c8177"]
syms = ["o", "s", "^"]


def retention():
    """Compare paired refits with SFR on a ratio scale, preserving each state."""
    states = {}
    for r in readruns("jcp21/retain"):
        key = (r["problem"], r["phase"], r["seed"])
        assert key not in states and len(r["samples"]) == 64
        obj = np.array([[t[arm]["J"] for arm in "ABC"] for t in r["samples"]])
        ratios = np.log10(obj[:, 1:] / obj[:, :1])
        states[key] = np.stack(
            [10**v for v in (ratios.mean(0), *np.quantile(ratios, [0.05, 0.95], axis=0))]
        )
    assert len(states) == 27
    f, axes = plt.subplots(1, 2, figsize=(6.30, 2.27))
    f.subplots_adjust(left=0.090, right=0.989, bottom=0.246, top=0.837, wspace=0.235)
    titles = ["(a)  Perturb each selected feature once", "(b)  Resample, then perturb"]
    ticks = [[0.3, 1, 3, 10, 30, 100], [1, 1e4, 1e8, 1e12, 1e16]]
    labels = [["0.3", "1", "3", "10", "30", "100"], ["1"] + [r"$10^{%d}$" % j for j in (4, 8, 12, 16)]]
    parity = dict(color="#435267", lw=0.85, ls=(0, (4, 2.3)))
    for n, ax in enumerate(axes):
        ax.set_title(titles[n], pad=5.7, fontsize=9.55)
        ax.set_yscale("log")
        ax.set_ylim([(0.211, 134), (0.17, 1.3e17)][n])
        ax.set_yticks(ticks[n], labels[n])
        ax.yaxis.set_minor_locator(NullLocator())
        if n == 0:
            ax.set_ylabel(r"Objective ratio  $J/J_{\mathrm{SFR}}$", labelpad=3)
        ax.set_xlim(-0.50, 2.50)
        ax.set_xticks([0, 1, 2], ["First update", "Middle update", "Last update"])
        ax.tick_params(axis="x", pad=3, length=0, labelsize=8.4)
        ax.tick_params(axis="y", pad=2, length=2.1)
        for y in ticks[n]:
            if y != 1:
                ax.axhline(y, color="#dce2e9", lw=0.45, zorder=0)
        for x in (0.5, 1.5):
            ax.axvline(x, color="#c9d2de", lw=0.5, zorder=0)
        ax.axhline(1, **parity, zorder=1)
        for i, phase in enumerate(["first", "middle", "last"]):
            for j, case in enumerate(["burgers", "ac", "transport"]):
                t = np.stack([states[k][:, n] for k in sorted(states) if k[:2] == (case, phase)])
                assert t.shape == (3, 3)
                center, lo, hi = t.T
                x = i + (j - 1) * 0.300 + np.arange(-1, 2) * 0.088
                assert ax.get_ylim()[0] < min(lo) and max(hi) < ax.get_ylim()[1]
                ax.vlines(x, lo, hi, color=col[j], lw=0.9, alpha=0.72, zorder=2)
                ax.scatter(
                    x, center, s=13.2, marker=syms[j], c=col[j], edgecolors="white", lw=0.42, zorder=3
                )
    handles = [
        Line2D([], [], marker=m, ms=4.7, color=c, linestyle="", label=l)
        for m, c, l in zip(syms, col, ["Burgers", "Allen–Cahn", "Transport"])
    ]
    handles.append(Line2D([], [], label="Equal to SFR", **parity))
    f.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=1.5,
        borderaxespad=0.05,
        fontsize=8.65,
    )
    save(f, "retention_test")


def ratios_by_stage():
    # Assign the midpoint of each event's rank interval to an early, middle or late third.
    events = [r for study in ("main500", "grad500") for r in archived("retained_" + study)["rows"]]
    stages = []
    for r in events:
        updates = r["measurements"]
        ix = 3 * (2 * np.arange(len(updates)) + 1) // (2 * len(updates))
        ratios = np.array([u["J_post"] / u["J_pre"] for u in updates])
        stages.append([np.median(ratios[ix == j]) for j in range(3)])
    assert len(events) == 15 and sum(len(r["measurements"]) for r in events) == 865
    test = []
    for r in readruns("gain"):
        values = [x["jp"] / r["j0"] for x in r["samples"]]
        assert len(values) == 64
        lo, med, hi = np.quantile(values, [0.05, 0.5, 0.95])
        test.append(
            dict(case=r["case"], problem=r["problem"], phase=r["phase"], q05=lo, median=med, q95=hi)
        )
    assert len(test) == 27
    return np.array(stages), test


def recovery():
    Y, test = ratios_by_stage()
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(4.79, 2.32), sharey=True, gridspec_kw=dict(width_ratios=[0.9, 1.1])
    )
    fig.subplots_adjust(left=0.138, right=0.987, top=0.779, bottom=0.14, wspace=0.14)
    for ax, title in zip((a, b), ["(a)  Full trajectories", "(b)  Repeated refits"]):
        sty(ax, title)
        ax.set_xlim(-0.45, 2.45)
        ax.set_ylim(-2.56, 1.78)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([-2, -1, 0, 1])
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: r"$1$" if v == 0 else f"$10^{{{int(v)}}}$")
        )
        ax.axhline(0, color="#455466", lw=0.78, ls=(0, (3.5, 2)), zorder=2)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", length=2.2, pad=2)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    a.set_xticks(range(3), ["First", "Middle", "Last"])
    b.set_xticks(range(3), ["First", "Middle", "Last"])
    a.set_ylabel(r"$J(\mathcal{D}^+)/J(\mathcal{D}^-)$", labelpad=2.2)
    X = np.arange(3)
    for u in Y:
        a.plot(
            X,
            np.log10(u),
            lw=0.67,
            alpha=0.84,
            color="#8B9EB2",
            marker="o",
            ms=2.6,
            mew=0.27,
            mec="white",
        )
    a.plot(X, np.log10(np.median(Y, 0)), lw=1.35, color=INK, marker="D", mfc="white", mew=0.9, ms=3.85)
    handles = []
    for z, (key, name, c, m) in enumerate(
        [
            ("burgers", "Burgers", BLUE, "o"),
            ("ac", "Allen–Cahn", GREEN, "s"),
            ("transport", "Transport", AMBER, "^"),
        ]
    ):
        handles.append(Line2D([], [], color=c, ls="None", marker=m, label=name, ms=4))
        for x, phase in enumerate(["first", "middle", "last"]):
            pts = sorted(
                [q for q in test if q["problem"] == key and q["phase"] == phase],
                key=lambda q: q["case"],
            )
            assert len(pts) == 3
            for j, r in enumerate(pts):
                y = np.log10(r["median"])
                lo, hi = np.log10([r["q05"], r["q95"]])
                u = x + (z - 1) * 0.248 + (j - 1) * 0.071
                b.plot([u, u], [lo, hi], color=c, lw=0.82, zorder=3)
                b.plot(
                    u,
                    y,
                    marker=m,
                    color=c,
                    ms=3.35,
                    markeredgecolor="white",
                    markeredgewidth=0.35,
                    zorder=4,
                )
    handles.insert(
        0,
        Line2D(
            [],
            [],
            color=INK,
            marker="D",
            mfc="white",
            lw=1.16,
            mew=0.86,
            ms=3.6,
            label="Median of runs",
        ),
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.003),
        ncol=4,
        columnspacing=1.14,
        handlelength=1.24,
        handletextpad=0.31,
        borderaxespad=0.14,
        fontsize=8.2,
    )
    save(fig, "recovery_stages")


def rejection():
    """Figure 12. Paired trajectories after rejecting updates."""
    t = np.arange(101) / 100
    fig, axes = plt.subplots(1, 2, figsize=(4.79, 1.97), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.202, top=0.735, wspace=0.152)
    shade = "#F9E6C9"
    for j, (a, eq) in enumerate(zip(axes, ["transport", "front"])):
        d = readruns("accept_" + eq)
        pairs = {
            k: {r["task"]["rule"]: r for r in d if r["task"]["seed"] == k}
            for k in sorted({r["task"]["seed"] for r in d})
        }
        assert len(pairs) == 5
        y = []
        where = []
        for seed, (ab) in pairs.items():
            x, b = ab["sfr"], ab["gate"]
            pos = next(v["step"] for v in b["proposals"] if v["rejected"]) / b["step"]
            where.append(pos)
            assert x["den2"] == b["den2"] and x["initial"] == b["initial"]
            vals = np.sqrt(np.asarray(b["error2"]) / x["error2"])
            assert np.all(vals[t < pos] == 1.0) and np.isfinite(vals).all() and min(vals) > 0
            np.testing.assert_allclose(vals[-1], b["final"] / x["final"], rtol=1e-10)
            y.append(vals)
        y = np.stack(y)
        u = t >= 0.78
        sty(a, ["(a)  Transport", "(b)  Moving fronts"][j])
        a.axvspan(min(where), max(where), lw=0, facecolor=shade, zorder=0.2)
        a.axhline(0, lw=0.68, ls=(0, (3.8, 2)), color="#545E70")
        for s in y:
            a.plot(t[u], np.log10(s[u]), lw=0.83, color="#93A1B1", zorder=2, solid_capstyle="round")
        a.plot(
            t[u],
            np.log10(np.median(y[:, u], 0)),
            lw=1.42,
            color=BLUE,
            solid_capstyle="round",
            zorder=3,
        )
        a.set_xlim(0.78, 1.003)
        a.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0], ["0.80", "0.85", "0.90", "0.95", "1.00"])
        a.set_xlabel(r"$t$", labelpad=0)
        a.set_ylim(-0.17, 3.1)
        a.set_yticks([0, 1, 2, 3])
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: str(10 ** int(v))))
    axes[0].set_ylabel(r"$E_i$ ratio", labelpad=1.5)
    h = [
        Line2D([], [], color="#93A1B1", lw=1),
        Line2D([], [], color=BLUE, lw=1.5),
        Patch(facecolor=shade, edgecolor="none"),
    ]
    fig.legend(
        h,
        ["Paired runs", "Median", "First rejections"],
        loc="upper center",
        bbox_to_anchor=(0.54, 1.018),
        ncol=3,
        columnspacing=1.35,
        handletextpad=0.5,
        handlelength=1.9,
    )
    save(fig, "acceptance_history")


NATIVE_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.4,
    "axes.titleweight": "normal",
    "legend.fontsize": 8.3,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.edgecolor": "#303030",
    "axes.labelcolor": "#191919",
    "text.color": "#191919",
    "legend.frameon": False,
    "legend.handlelength": 2.3,
    "legend.handletextpad": 0.45,
    "grid.color": "#d6d7da",
    "grid.linewidth": 0.4,
    "lines.solid_capstyle": "round",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "path.simplify": True,
    "path.simplify_threshold": 0.01,
}
width = 4.78
ink = "#232937"
blue = "#0072B2"
red = "#C34909"
teal = "#007A60"
plum = "#905188"
# Keep the archived arm keys separate from the method names in the paper.
ARM = {
    "omp": ("SFR", blue, "-"),
    "fft": ("FFT-R", red, (0, (5, 1.8))),
    "fixed": ("Fixed", ink, (0, (2.2, 1.6))),
    "coef": ("Coefficient", teal, (0, (4, 1.2, 1, 1.2))),
    "random": ("Random", plum, (0, (1, 1.1))),
}


def grid(ax):
    ax.grid(which="major", axis="y")
    ax.tick_params(pad=2.5)


def logaxis(ax, k=5, axis="y"):
    if axis == "x":
        ax.set_xscale("log")
        axis = ax.xaxis
    else:
        ax.set_yscale("log")
        axis = ax.yaxis
    axis.set_major_locator(LogLocator(base=10, numticks=k))
    axis.set_minor_locator(NullLocator())


def armlegend(fig, keys, pos=(0.53, 1.0), cols=None, *, labels=None):
    labels = labels or {}
    handles = [
        Line2D([], [], color=ARM[key][1], ls=ARM[key][2], lw=1.25, label=labels.get(key, ARM[key][0]))
        for key in keys
    ]
    fig.legend(
        handles=handles,
        bbox_to_anchor=pos,
        ncols=cols or len(keys),
        loc="upper center",
        columnspacing=1.5,
        borderpad=0.15,
        handletextpad=0.45,
        fontsize=8.8,
    )


def ordinate(x, unused=None):
    return ("%g" % float(x)).replace("-", "−")


def ref_grad(eq):
    """Spectral derivative from the midpoint grid, shifted to the fitting grid."""
    from reference import truth
    from extra_truth import flow, speed

    n = 4096
    x = -1 + np.arange(n) * 2 / n
    t = np.arange(101)[:, None] / 100
    if eq == "hj":
        w = truth("burgers", n)
        deriv = False
    elif eq in speed:
        return flow(x, t, speed[eq])[1]
    elif eq == "transport":
        h = np.exp(-1.5 * np.pi * t)
        u, v = 0.5 * (1 + h * h), 0.5 * (1 - h * h)
        return h * np.pi * (u * np.cos(np.pi * x) + v) / (u + v * np.cos(np.pi * x)) ** 2
    else:
        w = truth(eq, n)
        deriv = True
    omega = 2 * np.pi * np.fft.rfftfreq(n, d=2 / n)
    coeff = np.fft.rfft(w, axis=1)
    transform = np.exp(-1j * omega / n)
    if deriv:
        transform *= 1j * omega
    transform[-1] = 0
    return np.fft.irfft(coeff * transform, n=n, axis=1)


def resolution():
    """Figure 10. Normalized RMS slopes of the reference and of the basis."""
    from extra_truth import speed

    entries = [
        ("Bt500", "Burgers", "burgers"),
        ("At500", "Allen–Cahn", "ac"),
        ("Ft500", "Moving layers", "front"),
    ]
    n = len(entries)
    fig, axes = plt.subplots(2, n, figsize=(width, 3.25), squeeze=False)
    fig.subplots_adjust(left=0.138, right=0.866, top=0.88, bottom=0.132, hspace=0.166, wspace=0.205)
    low, high = [0.125, 16]
    norm = LogNorm(low, high)
    x = -1 + (np.arange(512) * 8 + 3.5) / 2048
    t = np.arange(101) / 100
    for j, (k, title, eq) in enumerate(entries):
        with np.load(DATA / ("focus_" + k + ".npz"), allow_pickle=False) as inputs:
            assert len(inputs["cases"]) == 3
            B = np.sqrt(inputs["profile"].astype(float))
        assert B.shape == (101, 512)
        np.testing.assert_allclose((B * B).mean(1), 1, rtol=6e-8)
        G = np.square(ref_grad(eq))
        G /= G.mean(1)[:, None]
        V = np.sqrt(G.reshape(101, 512, 8).mean(2))
        assert B.shape == V.shape
        for i, (a, z) in enumerate(zip(axes[:, j], (V, B))):
            y = np.roll(z, 256, axis=1) if eq == "transport" else z
            im = a.pcolormesh(x, t, y, shading="nearest", norm=norm, cmap="inferno", rasterized=True)
            if i == 1 and eq == "front":
                for origin in (-1, 0):
                    a.plot(
                        origin + speed[eq] * t, t, color="white", lw=0.65, ls=(0, (2.5, 2.1)), zorder=3
                    )
            a.set(xlim=(-1, 1), ylim=(0, 1), xticks=[-1, 0, 1], yticks=[0, 0.5, 1])
            a.yaxis.set_major_formatter(FuncFormatter(ordinate))
            a.tick_params(labelbottom=i == 1, labelleft=j == 0, pad=1.5, length=1.8)
            if j == 0:
                a.set_ylabel((r"Solution" if i == 0 else "Basis") + "   " + r"$t$", labelpad=2)
            if i == 0:
                a.set_title("(" + chr(97 + j) + ") " + title, pad=4)
            if i == 1:
                a.set_xlabel(r"$x-1$" if eq == "transport" else r"$x$", labelpad=1.2)
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.3)
    p = axes[0, -1].get_position()
    q = axes[1, -1].get_position()
    cax = fig.add_axes([p.x1 + 0.034, q.y0, 0.023, p.y1 - q.y0])
    cb = fig.colorbar(im, cax=cax, extend="both")
    tick = 2.0 ** np.arange(np.ceil(np.log2(low)), np.floor(np.log2(high)) + 1)
    cb.set_ticks(tick, labels=["%g" % a for a in tick])
    cb.ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    cb.ax.tick_params(labelsize=7.6, pad=2)
    save(fig, "focus")


def profile_ratio():
    """Effect on a fixed set of analytic profiles in each replay."""
    items = [("main500", "Transport"), ("grad500", "Moving layers")]
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.06))
    fig.subplots_adjust(left=0.132, right=0.961, bottom=0.23, top=0.868, wspace=0.37)
    assert len(items) == 2
    for j, (ax, (study, title)) in enumerate(zip(axes, items)):
        profiles = archived("profile_" + study)
        t = np.asarray(profiles["offset"])
        series = []
        for run in profiles["items"]:
            ratios = [np.asarray(row["after"]) / row["before"] for row in run["rows"]]
            series.append(np.median(ratios, axis=0))
        assert len(series) == 10
        q25, med, q75 = np.percentile(series, [25, 50, 75], axis=0)
        assert len(t) == 21 and np.all((q25 <= med) & (med <= q75)) and np.min(q25) > 0
        ax.fill_between(t, q25, q75, facecolor=blue, alpha=0.17, lw=0)
        ax.axhline(1, lw=0.8, color=ink, ls=(0, (3, 2)), zorder=2)
        ax.axvline(0, lw=0.5, color="#aaa")
        ax.plot(t, med, color=blue, lw=1.15)
        ax.plot(0, med[10], "o", mfc="white", mec=blue, ms=3.8, mew=0.85)
        ax.set(xticks=[-0.1, -0.05, 0, 0.05, 0.1], xlim=(-0.1, 0.1))
        ax.xaxis.set_major_formatter(FuncFormatter(ordinate))
        ax.set_xlabel(r"Offset $\delta$", labelpad=1.3)
        ax.set_title("(" + chr(97 + j) + ") " + title, loc="left", pad=4)
        ax.set(ylim=(0.23, 1.04), yticks=[0.25, 0.50, 0.75, 1.0])
        ax.yaxis.set_major_formatter(FuncFormatter(ordinate))
        assert q25.min() > 0.23 and q75.max() < 1.04
        if j == 0:
            ax.set_ylabel("Residual ratio", labelpad=2)
        grid(ax)
    save(fig, "profile_ratio")


def retained():
    """Figure C.1. Retained fraction and normalized gap by selection rule."""
    tracks = archived("retained_main500")["rows"]
    assert len(tracks) == 9 and sum(len(t["measurements"]) for t in tracks) == 450
    spec = [("Bt500", "Burgers"), ("At500", "Allen–Cahn"), ("Tt500", "Transport")]
    arms = ["omp", "coef", "random"]
    fig, axarr = plt.subplots(2, 3, figsize=(width, 3.56), squeeze=False)
    fig.subplots_adjust(left=0.118, right=0.977, bottom=0.124, top=0.922, wspace=0.39, hspace=0.81)
    for j, (label, title) in enumerate(spec):
        cases = [r for r in tracks if r["case"].startswith(label + "_")]
        assert len(cases) == 3
        ax = axarr[-1, j]
        curves = []
        for run in cases:
            vals = []
            ts = []
            shares = []
            for event in run["measurements"]:
                p = event["kept"]
                assert event["counts"] == [
                    0,
                    round(p / 8),
                    round(p / 4),
                    round(p / 2),
                    round(3 * p / 4),
                    p,
                ]
                ts.append(event["step"] / run["config"]["steps"])
                shares.append(p / run["config"]["width"])
                a = np.array([event["gains"][arm] for arm in arms])
                vals.append(a / a[:, 0, None])
            axarr[0, j].scatter(ts, shares, s=2.6, alpha=0.63, linewidths=0, c=ink)
            curves.append(np.median(vals, axis=0))
        top = axarr[0, j]
        top.set_title("(" + chr(97 + j) + ") " + title, loc="left", pad=4)
        top.set(xlim=(-0.03, 1.04), ylim=(-0.01, 1.035), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        top.set_xlabel(r"$t$", labelpad=1)
        for axis in (top.xaxis, top.yaxis):
            axis.set_major_formatter(FuncFormatter(ordinate))
        if j == 0:
            top.set_ylabel(r"$p/M$", labelpad=2)
        grid(top)
        x = np.array([0, 0.125, 0.25, 0.5, 0.75, 1])
        curves = np.array(curves)
        for arm, mark, a in zip(arms, ["o", "s", "^"], curves.transpose(1, 0, 2)):
            val = np.median(a, axis=0)
            name, col, ls = ARM[arm]
            ax.plot(x, val, color=col, ls=ls, lw=1, marker=mark, ms=2.85, mfc="white", mew=0.7)
        logaxis(ax)
        grid(ax)
        ax.set(xlim=(-0.03, 1.045), xticks=[0, 0.5, 1])
        ax.xaxis.set_major_formatter(FuncFormatter(ordinate))
        if j == 0:
            ax.set_ylabel(r"$G_k^-/G_0^-$", labelpad=2)
        ax.set_xlabel(r"$k/p$", labelpad=1)
    armlegend(fig, arms, (0.534, 0.526), labels={"omp": "OMP"})
    lower, upper = np.array([ax.get_ylim() for ax in axarr[-1]]).T
    for ax in axarr[-1]:
        ax.set_ylim(min(lower), max(upper))
    save(fig, "retained")


BAND_STYLE = {
    "axes.titlesize": 9.2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.edgecolor": "#677486",
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.color": ink,
    "ytick.color": ink,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9,
    "axes.unicode_minus": False,
}
BAND_INK, MUTED, GRID, RULE = "#172c39", "#435868", "#dce5eb", "#bdcbd4"
BAND_BLUE, RUST = "#076d9a", "#b54710"


def mean_range(ax, values, center, y, color, *, compact=False):
    """Use a single point and the observed range for the narrow summary panels."""
    lo, hi = min(values), max(values)
    assert ax.get_xlim()[0] < lo <= center <= hi < ax.get_xlim()[1]
    ax.plot(
        [lo, hi],
        [y, y],
        color=color,
        lw=0.93,
        solid_capstyle="butt",
        marker="|",
        mew=0.72,
        ms=3.8 if compact else 5.1,
        zorder=2,
    )
    ax.plot(
        center, y, marker="D", ms=3.45 if compact else 4.35, mfc=color, mec="white", mew=0.45, zorder=3
    )


def advection():
    """The shares are signed. Plot the full range, including negative values."""
    source = ROOT / "modules/advection_runs.csv"
    with source.open(encoding="utf-8-sig", newline="") as f:
        runs = [r for r in csv.DictReader(f) if r["arm"] == "base"]
    steps = (1000, 2000, 4000, 8000)
    groups = [[r for r in runs if int(r["N"]) == n] for n in steps]
    seeds = {r["seed"] for r in runs}
    assert len(seeds) == 5 and all(len(g) == 5 and {r["seed"] for r in g} == seeds for g in groups)
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.21, 2.39), gridspec_kw={"width_ratios": [1.04, 0.96]})
    fig.subplots_adjust(left=0.09, right=0.99, top=0.875, bottom=0.20, wspace=0.57)
    for ax, title in zip((a, b), ("(a)  Space–time error", r"(b)  Final error at $N=8000$")):
        ax.set_title(title, loc="left", pad=6, color=BAND_INK, fontsize=9.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=2.4, width=0.5, pad=2.5, labelsize=8.6, colors=BAND_INK)
        for spine in ax.spines.values():
            spine.set_color(MUTED)
            spine.set_linewidth(0.5)
    for key, label, ls, color, symbol in [
        ("time", "Time stepping", (0, (3.5, 2)), RUST, "s"),
        ("fit", "Fitting", (0, (1.2, 1.4)), "#00856C", "^"),
        ("est", "Total", "-", BAND_BLUE, "o"),
    ]:
        errors = [geometric_mean(float(r[key]) for r in g) for g in groups]
        a.plot(
            range(4),
            errors,
            ls=ls,
            marker=symbol,
            markersize=4.3,
            markeredgewidth=0.8,
            mfc="white" if key == "est" else color,
            color=color,
            lw=1.1,
            label=label,
        )
    a.set_yscale("log")
    a.set(xticks=range(4), xticklabels=steps, xlim=(-0.16, 3.25), ylim=(1.3e-8, 3.1e-4))
    a.set_yticks([1e-7, 1e-6, 1e-5, 1e-4])
    a.yaxis.set_minor_locator(NullLocator())
    a.grid(axis="y", lw=0.53, color=GRID)
    a.set_xlabel(r"Number of steps $N$", labelpad=2)
    a.legend(
        loc="lower left",
        bbox_to_anchor=(0.03, 0.045),
        borderaxespad=0,
        handlelength=1.9,
        labelspacing=0.18,
        handletextpad=0.5,
        fontsize=8.6,
        frameon=True,
        framealpha=1,
        edgecolor="none",
        borderpad=0.23,
    )
    fields = ["initial", "blocked", "renewal", "below", "time", "grid"]
    labels = ["Initial fit", "Blocked", "Refits", r"Below $\tau$", "Time", "Grid"]
    shares = np.array([[100 * float(r[k + "_dot"]) for r in groups[-1]] for k in fields])
    assert np.max(np.abs(shares.sum(0) - 100)) < 0.005
    assert -5 < shares.min() and shares.max() < 79
    rows = np.arange(6)[::-1]
    b.set(
        yticks=rows, yticklabels=labels, ylim=(-0.55, 5.55), xlim=(-5, 99), xticks=[0, 20, 40, 60, 80]
    )
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    for x in b.get_xticks():
        b.axvline(x, color=RULE if x == 0 else GRID, lw=0.78 if x == 0 else 0.5, zorder=0)
    for y, values in zip(rows, shares):
        center = values.mean()
        mean_range(b, values, center, y, BAND_BLUE)
        b.text(
            98.5,
            y,
            f"{center:.1f}" if abs(center) >= 0.05 else r"$<0.1$",
            ha="right",
            va="center",
            fontsize=8.7,
            color=BAND_INK,
        )
    b.set_xlabel("Signed share (%)", labelpad=2)
    fig.savefig(DEST / "Figure_13.pdf", metadata=META)

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    DEST = parser.parse_args().out.resolve()
    if not __debug__:
        parser.error("Enable assertions.")
    if any(DEST.is_relative_to(ROOT / k) for k in ("modules", "experiments", "figures", "studies")):
        parser.error("Choose a separate report directory.")
    DEST.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(EXPERIMENT_STYLE):
        selection()
        rejection()
        scripts(0.82)
        recovery()
    with mpl.rc_context(RETENTION_STYLE):
        retention()
    with mpl.rc_context(NATIVE_STYLE):
        scripts(0.70)
        resolution()
        profile_ratio()
        scripts(0.80)
        retained()
    with mpl.rc_context(BAND_STYLE):
        scripts(0.82)
        advection()
        print("Figure_13.pdf", flush=True)
