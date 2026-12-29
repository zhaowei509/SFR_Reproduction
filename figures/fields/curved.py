"""Curved-domain fits and errors for Figs. 17–20."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as C, ticker as tick
from types import SimpleNamespace
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[2] / "experiments/results/followup19"


def style_settings():
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.labelcolor": "#182c40",
            "axes.edgecolor": "#657482",
            "text.color": "#1d3044",
            "xtick.color": "#364960",
            "ytick.color": "#364960",
        }
    )


field = C.LinearSegmentedColormap.from_list(
    "phase",
    [
        "#153967",
        "#286397",
        "#69a9c2",
        "#b7d8de",
        "#f8f7ef",
        "#f3d3b1",
        "#e99362",
        "#bb413d",
        "#771d35",
    ],
    N=512,
)
error = C.LinearSegmentedColormap.from_list(
    "err", ["#faf8ef", "#efc876", "#ed8359", "#b84970", "#602f69", "#1c1d43"], N=256
)
ink = "#162e43"
teal = "#007c77"
orange = "#bc5624"
blue = "#4057a1"


def radius(a, alpha):
    return (1 - alpha * np.cos(5 * a)) ** (-0.2)


def boundary(alpha, n=721):
    a = np.linspace(0.0, 2 * np.pi, n)
    return radius(a, alpha) * np.exp(1j * a)


def grid(alpha, n=241):
    r = radius(0, alpha)
    ax = np.linspace(-1.02 * r, 1.02 * r, n)
    z = ax[None, :] + 1j * ax[:, None]
    return ax, z, abs(z) < radius(np.angle(z), alpha)


def style(ax, z, alpha):
    axis = abs(z).max()
    edge = boundary(alpha)
    ax.plot(edge.real, edge.imag, color="#394754", lw=0.43, zorder=8)
    ax.set(xlim=(-axis, axis), ylim=(-axis, axis), aspect="equal")
    ax.set_axis_off()


def show(ax, axis, mask, val, alpha, cmap=field, norm=None):
    inc = (axis[1] - axis[0]) * 0.5
    ext = [axis[0] - inc, axis[-1] + inc] * 2
    img = np.full(mask.shape, np.nan)
    img[mask] = val
    im = ax.imshow(
        img,
        origin="lower",
        extent=ext,
        cmap=cmap,
        norm=norm or C.Normalize(-1, 1),
        interpolation="nearest",
        rasterized=True,
    )
    style(ax, axis, alpha)
    return im


def colorbar(fig, ax, im, ticks, lab):
    bar = fig.colorbar(im, cax=ax, ticks=ticks)
    bar.ax.tick_params(labelsize=9, width=0.4, length=2.5, pad=3)
    bar.outline.set_visible(False)
    bar.ax.set_title(lab, pad=5, fontsize=11)


def reference(z, t, p):
    """Independent polar form. The physical radius is rescaled before rotation."""
    r = np.abs(z)
    theta = np.angle(z)
    rho = r * (1 + p["alpha"] * r**5 * np.cos(5 * theta)) ** (-1.0 / 5)
    u0 = 2 * rho * (1 - rho**2) * np.cos(theta - p["omega"] * t)
    scale = np.exp(p["rate"] * t)
    return scale * u0 / np.sqrt(1 + u0**2 * (scale * scale - 1))


def compression_reference(z, t, p):
    # independent inverse angular map, without a hyperbolic denominator
    r = np.abs(z)
    a = np.angle(z)
    rho = r * (1 + p["alpha"] * r**5 * np.cos(5 * a)) ** (-1.0 / 5)
    t0 = 2 * np.arctan2(np.exp(-p["omega"] * t * rho) * np.sin(a / 2), np.cos(a / 2))
    return 2 * (1 - rho * rho) * rho * np.sin(t0)


def read(path):
    return json.loads(path.read_bytes())


def fields(saved, z, alpha):
    """Evaluate the stored tanh weights on physical coordinates."""

    def block(chunk, p, c):
        x = chunk.real[:, None] * p[:, 0] + chunk.imag[:, None] * p[:, 1] + p[:, 2]
        d = 1 - abs(chunk) ** 2 * (1 + alpha * (chunk**5).real) ** (-0.4)
        return np.column_stack((d[:, None] * np.tanh(x), d)) @ c

    chunks = np.array_split(z, max(1, math.ceil(len(z) / 1024)))
    return np.stack([np.concatenate([block(chunk, p, c) for chunk in chunks]) for p, c in saved])


def solutions(problem, alpha):
    seed = 765013
    key = f"{problem}_{seed}_tanh_{alpha}"
    stem = "shared19/export/" + key
    rec = read(ROOT / (stem + ".json"))
    o = SimpleNamespace(**rec["args"])
    assert o.seed == seed == 765013 and o.width == 180 and o.alpha == alpha / 100
    assert (
        o.net == "tanh"
        and o.r == (3.0 if problem == "flower" else 4.0)
        and rec["sfr"]["status"] == "ok"
    )
    assert o.steps == (300 if problem == "flower" else 1200)
    with np.load(ROOT / (stem + ".npz")) as f:
        saved = [(f[f"sfr_p{j}"], f[f"sfr_c{j}"]) for j in range(4)]
        for k in ["p0", "c0"]:
            np.testing.assert_array_equal(f["fixed_" + k], f["sfr_" + k])
    with np.load(ROOT / f"fem19/a{alpha}_k64_n1200.npz") as ref:
        axis, mask, test = ref["axis"], ref["mask"], ref["test"]
        z = (axis[None, :] + 1j * axis[:, None])[mask]
        if problem == "flower":
            truth = np.stack([reference(z, j / 3, vars(o)) for j in range(4)])
            terminal = reference(test, 1.0, vars(o))
        else:
            truth, terminal = ref["snaps"], ref["reference"][-1]
    # Verify the saved network against the table on the original test points.
    last = fields(saved[-1:], test, o.alpha)[0]
    e = np.linalg.norm(last - terminal) / np.linalg.norm(terminal)
    np.testing.assert_allclose(e, rec["sfr"]["final"], rtol=0, atol=1e-8)
    pred = fields(saved, z, o.alpha)
    assert pred.shape == truth.shape and np.isfinite(pred).all()
    print(key, "terminal error", f"{e:.8g}", "maxima", abs(pred).max(axis=1))
    return axis, mask, pred, truth


def snapshots(alpha):
    domain = {0: "disk", 55: "star"}[alpha]
    stem = f"geo19/export/compression_{domain}_tanh_715301"
    record = read(ROOT / (stem + ".json"))["summary"]
    o = SimpleNamespace(**record["args"])
    assert (o.seed, o.alpha, o.net, o.width, o.r, o.steps) == (
        715301,
        alpha / 100,
        "tanh",
        180,
        1,
        300,
    )
    with np.load(ROOT / (stem + ".npz")) as data:
        saved = [(data[f"sfr_p{j}"], data[f"sfr_c{j}"]) for j in range(4)]
    axis, mesh, mask = grid(o.alpha, 483)
    z = mesh[mask]
    pred = fields(saved, z, o.alpha)
    truth = np.stack([compression_reference(z, j / 3, vars(o)) for j in range(4)])

    # Check each snapshot on the original diagnostic grid before plotting.
    _, check, inside = grid(o.alpha, o.grid)
    values = fields(saved, check[inside], o.alpha)
    ref = np.stack([compression_reference(check[inside], j / 3, vars(o)) for j in range(4)])
    errors = np.linalg.norm(values - ref, axis=1) / np.linalg.norm(ref, axis=1)
    np.testing.assert_allclose(errors, record["sfr"]["snapshot_errors"], atol=1e-10, rtol=0)
    print(domain, "relative snapshot errors", errors)
    return axis, mask, pred, truth


def evolution_figure(load_fields, *, phase=False):
    """Draw the same physical domain scales for the two rows of snapshots."""
    limits = [0.06, 0.4, 1, 1.02] if phase else [1.02] * 4
    times = ["0", "8/3", "16/3", "8"] if phase else ["0", "1/3", "2/3", "1"]
    fig, axes = plt.subplots(2, 4, figsize=(6.25, 3.58 if phase else 3.25))
    fig.subplots_adjust(
        left=0.060,
        right=0.992 if phase else 0.92,
        top=0.91,
        bottom=0.143 if phase else 0.016,
        wspace=0.025,
        hspace=0.018,
    )
    for i, a in enumerate([0, 55]):
        x, mask, fields, truth = load_fields(a)
        for j, ax in enumerate(axes[i]):
            v = limits[j]
            assert np.max(abs(fields[j])) <= v
            im = show(ax, x, mask, fields[j], a / 100, field, C.Normalize(-v, v))
            # Keep a common physical scale so the same initial condition has
            # the same size on both domains. Do not contour the flat zero annulus.
            ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
            if not phase or j:
                u = np.full(mask.shape, np.nan)
                u[mask] = truth[j]
                ax.contour(
                    x,
                    x,
                    u,
                    levels=[0.0],
                    colors=[ink],
                    linestyles=[(0, (3.3, 2.4))],
                    linewidths=0.58,
                )
            if not i:
                ax.set_title("$t=" + times[j] + "$", fontsize=11.5, pad=2.5)
            if not j:
                ax.text(
                    -0.07,
                    0.5,
                    ["Disk", "Five lobes"][i],
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=11,
                )
            if phase and i:
                box = ax.get_position()
                cax = fig.add_axes([box.x0 + 0.113 * box.width, 0.092, 0.774 * box.width, 0.018])
                bar = fig.colorbar(
                    im, cax=cax, orientation="horizontal", ticks=[-v, 0, v], format="%g"
                )
                bar.ax.tick_params(labelsize=9.6, width=0.45, length=2, pad=2)
                bar.outline.set_visible(False)
    if not phase:
        colorbar(
            fig, fig.add_axes([0.934, 0.146, 0.0125, 0.615]), im, [-1, -0.5, 0, 0.5, 1], "$u_h$"
        )
    return fig


def star_errors():
    with np.load(ROOT / "fem19/a55_k64_n1200.npz") as ref:
        x, mask, phase_final = ref["axis"], ref["mask"], ref["snaps"][-1]
    z = (x[None, :] + 1j * x[:, None])[mask]
    fig = plt.figure(figsize=(6.55, 3.47))
    grid = fig.add_gridspec(
        2,
        4,
        left=0.064,
        right=0.986,
        top=0.889,
        bottom=0.166,
        width_ratios=[1, 1, 1, 1.55],
        wspace=0.05,
        hspace=0.06,
    )
    norm = C.PowerNorm(0.5, vmin=0, vmax=0.09)
    for i, problem in enumerate(["flower", "phase"]):
        paths = sorted((ROOT / "shared19/export").glob(problem + "_*_tanh_55.json"))
        rows = [read(path) for path in paths]
        assert len(set(v["args"]["seed"] for v in rows)) == 5
        ode = rows[0]["args"]
        target = phase_final if i else reference(z, 1.0, ode)
        ax = fig.add_subplot(grid[i, 0])
        val = show(ax, x, mask, target, 0.55)
        values = np.full(mask.shape, np.nan)
        values[mask] = target
        ax.contour(x, x, values, levels=[0], colors=[ink], linewidths=0.51)
        ax.text(
            -0.085,
            0.5,
            ["Rotation", "Allen–Cahn"][i],
            ha="center",
            va="center",
            rotation=90,
            transform=ax.transAxes,
            fontsize=11,
        )
        if not i:
            ax.set_title("Reference", fontsize=11.5, pad=5)
        chart = fig.add_subplot(grid[i, 3])
        box = chart.get_position()
        chart.set_position([box.x0 + 0.062, box.y0 + 0.041, box.width - 0.069, box.height - 0.062])
        for j, (arm, name, col, ls) in enumerate(
            [("fixed", "Fixed", "#232937", (0, (3.6, 2))), ("sfr", "SFR", "#0072B2", "-")]
        ):
            errors = []
            for row in rows:
                with np.load(ROOT / "shared19/export" / (row["id"] + ".npz")) as data:
                    saved = [(data[arm + "_p3"], data[arm + "_c3"])]
                errors.append(fields(saved, z, row["args"]["alpha"])[0] - target)
            rms = np.sqrt(np.mean(np.square(errors), axis=0))
            assert rms.max() <= 0.09
            ax = fig.add_subplot(grid[i, 1 + j])
            im = show(ax, x, mask, rms, 0.55, error, norm)
            if not i:
                ax.set_title(name + " error", fontsize=11.5, pad=5)

            t = np.arange(101) * (8 if i else 1) / 100
            rel = np.sqrt(
                np.stack(
                    [np.array(row[arm]["error_energy"]) / row["reference_energy"] for row in rows]
                )
            )
            gm = np.array([geometric_mean(v) for v in rel.T])
            lower, upper = np.quantile(rel, [0.25, 0.75], axis=0)
            np.testing.assert_allclose(gm[-1], geometric_mean(v[arm]["final"] for v in rows))
            chart.fill_between(t, lower, upper, color=col, alpha=0.13, lw=0)
            chart.semilogy(t, gm, color=col, ls=ls, lw=1.32, label=name)
        chart.spines[["right", "top"]].set_visible(False)
        chart.tick_params(labelsize=9.95, pad=1.8, length=2.5)
        chart.set(xticks=np.linspace(0, t[-1], 5), xlim=(0, t[-1]))
        chart.set_ylim(*((0.0009, 0.022) if i else (2.5e-5, 0.035)))
        chart.xaxis.set_major_formatter(tick.FormatStrFormatter("%g"))
        chart.yaxis.set_minor_locator(tick.NullLocator())
        chart.grid(axis="y", lw=0.44, alpha=0.27)
        if not i:
            chart.set_title(r"Relative error $E_i$", fontsize=11.5, pad=10)
        else:
            chart.set_xlabel("$t$", fontsize=10.5, labelpad=0.75)
    for image, left, width, ticks in [
        (val, 0.074, 0.16, [-1, 0, 1]),
        (im, 0.298, 0.345, [0, 0.005, 0.02, 0.05, 0.09]),
    ]:
        bar = fig.colorbar(
            image,
            cax=fig.add_axes([left, 0.079, width, 0.023]),
            orientation="horizontal",
            ticks=ticks,
            format="%g",
        )
        bar.ax.tick_params(labelsize=9.7, pad=2, width=0.45, length=2.1)
        bar.ax.xaxis.set_minor_locator(tick.NullLocator())
        bar.outline.set_visible(False)
    chart.legend(
        loc="center",
        bbox_to_anchor=(0.46, -0.405),
        ncol=2,
        frameon=False,
        fontsize=10.4,
        handlelength=1.48,
        columnspacing=1.0,
        handletextpad=0.45,
    )
    return fig


def figure(n):
    style_settings()
    if n == "17":
        return evolution_figure(lambda a: solutions("flower", a))
    if n == "18":
        return evolution_figure(snapshots)
    if n == "20":
        return star_errors()
    # Matched canvas from the distribution's Figure 17, dimensions in points.
    width, height = 438.48785, 215.89969
    fig = evolution_figure(lambda a: solutions("phase", a), phase=True)
    fig.set_size_inches(width / 72, height / 72)
    # Use the rotation panel's x scale. Shorten the unused margins above and
    # below the disk to leave space for four separate scales below the plots.
    side = 6.25 * 72 * (0.92 - 0.060) / (4 + 3 * 0.025)
    for j in range(4):
        center = 64 + j * (width - 124) / 3
        for i, y in enumerate((57, 148)):
            ax = fig.axes[4 * i + j]
            if i == 0:
                ax.set_ylim(-1.03, 1.03)
            ax.set_position(
                [
                    (center - side / 2) / width,
                    1 - (y + side / 2) / height,
                    side / width,
                    side / height,
                ]
            )
        fig.axes[8 + j].set_position([(center - 36) / width, 15 / height, 72 / width, 4 / height])
    return fig
