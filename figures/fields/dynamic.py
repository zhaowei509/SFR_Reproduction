"""Snapshot reconstruction for Figs. 21, 22 and D.2."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.patches import Circle
from matplotlib.collections import PolyCollection

ROOT = Path(__file__).resolve().parents[2] / "experiments/results/jcp21"


def figure(n):
    plt.rcParams.update(
        {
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
    )

    if n == "21":
        return junction()
    if n == "22":
        return helix()
    return vortex()


def junction():
    with np.load(ROOT / "junction_confirm/truth.npz") as z:
        ref = z["ref"]
    assert ref.shape == (5, 3, 9216)
    rms = []
    for method in ["fixed", "sfr"]:
        values = []
        for seed in range(872421, 872426):
            path = ROOT / "junction_initial" / f"{method}_{seed}_0.3_2000_snap.npz"
            with np.load(path) as z:
                values.append(z["u"])
        difference = np.stack(values) - ref
        rms.append(np.sqrt(np.mean(np.sum(difference[:, :, 1:] ** 2, axis=2), axis=0)))
    rms = np.stack(rms)
    sfr = values[0]
    top = (
        np.ceil(
            rms[
                :,
                :,
            ].max()
            / 0.005
        )
        * 0.005
    )
    extent = (-1, 1, -1, 1)
    # Leave enough room for the 1 and −1 labels on adjacent panels.
    fig, axes = plt.subplots(3, 4, figsize=(6.17, 4.35))
    fig.subplots_adjust(left=0.091, right=0.896, top=0.93, bottom=0.085, wspace=0.162, hspace=0.16)
    pick = [1, 2, 3, 4]
    txt = [r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"]
    # Same scale for both methods at all times.
    images = []
    for j, k in enumerate(pick):
        for i in range(3):
            a = axes[i, j]
            if not i:
                q = sfr[k, 1:]
                vec = q.reshape(2, 96, 96).transpose(0, 2, 1)
                field = np.linalg.norm(vec, axis=0)
                im = a.imshow(
                    field,
                    vmin=0.0,
                    vmax=0.85,
                    cmap="magma",
                    extent=extent,
                    origin="lower",
                    interpolation="none",
                )
                a.set_title(r"$t={}$".format(txt[j].strip("$")), pad=4)
                pts = np.arange(6, 96, 12)
                x = -1 + (pts + 0.5) / 48.0
                vs = vec[:, pts][:, :, pts]
                a.quiver(
                    x,
                    x,
                    *vs,
                    color="white",
                    scale=6.5,
                    scale_units="width",
                    pivot="middle",
                    alpha=0.93,
                    width=0.0073,
                    headwidth=3.5,
                    headlength=4.4,
                    headaxislength=3.8,
                    minlength=0,
                )
            else:
                field = rms[i - 1, k].reshape(96, 96).T
                im = a.imshow(
                    field,
                    cmap="viridis",
                    norm=PowerNorm(0.5, 0, top),
                    extent=extent,
                    origin="lower",
                    interpolation="none",
                )
            a.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
            a.tick_params(
                pad=2.1,
                length=2.1,
                labelleft=j == 0,
                labelbottom=i == 2,
                top=False,
                bottom=i == 2,
                left=j == 0,
            )
            if j == 0:
                a.set_ylabel(
                    ["SFR velocity", "Fixed error", "SFR error"][i], labelpad=3.0, fontsize=9.5
                )
            if i == 2:
                a.set_xlabel(r"$x$", labelpad=0.85)
            for side in a.spines.values():
                side.set_visible(True)
                side.set_linewidth(0.34)
            if j == 3:
                images.append(im)
    for i in [0, 1]:
        p = axes[i, -1].get_position()
        b = axes[i * 2, -1].get_position()
        cb = fig.colorbar(
            images[i], cax=fig.add_axes([p.x1 + 0.021, b.y0, 0.015, p.y1 - b.y0]), extend="neither"
        )
        if i == 0:
            cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8], labels=["0", "0.2", "0.4", "0.6", "0.8"])
        else:
            ticks = (
                [0, 0.001, 0.004, 0.01, 0.02, 0.03, top]
                if top < 0.06
                else [0, 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, top]
            )
            cb.set_ticks(ticks, labels=["%g" % t for t in ticks])
            cb.ax.yaxis.set_minor_locator(NullLocator())
        cb.ax.tick_params(pad=2, length=2, labelsize=8.3)
    return fig


def evaluate(X, p, c, gradient=False):
    # Use independent factor ordering to check the archived predictions.
    H = X @ p[:, :3].T + p[:, 3]
    W = np.tanh(H) @ c[:-1] + c[-1]
    d = 1.0 - np.sum(X**2, 1)
    if gradient:
        return d[:, None] * (((1 / np.cosh(H) ** 2) * c[:-1]) @ p[:, :3]) - 2 * W[:, None] * X
    return W * d


def unit_sheet(n=77, r=0.90):
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    return r * u * np.sqrt(1 - 0.5 * v * v), r * v * np.sqrt(1 - 0.5 * u * u)


def surface(p, c, t):
    # Exact horizontal normal to the theoretical surface, on s^2 + z^2 <= .90^2.
    S, Z = unit_sheet()
    s = S.ravel()
    z = Z.ravel()
    a = (1 + z) * np.pi * t / 2
    centers = np.column_stack((-s * np.sin(a), s * np.cos(a), z))
    normals = np.column_stack((np.cos(a), np.sin(a), np.zeros_like(s)))

    def fn(offset, slope=False):
        X = centers + normals * offset[:, None]
        H = np.tanh(X @ p[:, :3].T + p[:, 3])
        U = H @ c[:-1] + c[-1]
        if not slope:
            return U
        G = ((1.0 - H**2) * c[:-1]) @ p[:, :3]
        return U, G

    lo = np.full_like(s, -0.30)
    hi = -lo
    assert np.all(fn(lo) < 0) and np.all(fn(hi) > 0)
    w = np.zeros_like(lo)
    for it in range(28):
        u, g = fn(w, True)
        du = (normals * g).sum(1)
        if abs(u).max() < 2e-8:
            break
        lo = np.where(u < 0, w, lo)
        hi = np.where(u >= 0, w, hi)
        wn = w - u / du
        w = np.where(
            abs(u) < 1e-9, w, np.where((du > 0) & (wn > lo) & (wn < hi), wn, (lo + hi) / 2)
        )
    X = centers + w[:, None] * normals
    assert max((X**2).sum(1)) < 1
    err = max(abs(evaluate(X, p, c)))
    assert err < 2.0e-8, err
    g = np.linalg.norm(evaluate(X, p, c, True), axis=1)
    print(
        "t",
        t,
        "max root residual",
        err,
        "max transverse offset",
        abs(w).max(),
        "gradient range",
        g.min(),
        g.max(),
        flush=True,
    )
    return np.column_stack([X, g]).reshape(*S.shape, 4)


def slice_stack(p, c):
    fields = []
    a = np.linspace(-1, 1, 125)
    x, y = np.meshgrid(a, a)
    u = x * np.sqrt(1 - 0.5 * y * y)
    v = y * np.sqrt(1 - 0.5 * x * x)
    for z in [-0.58, 0.0, 0.58]:
        r = np.sqrt(1.0 - z * z)
        X = np.column_stack([u.ravel() * r, v.ravel() * r, np.full(u.size, z)])
        g = np.concatenate([evaluate(X[k : k + 2500], p, c) for k in range(0, len(X), 2500)])
        fields.append(np.column_stack([X, g]).reshape(*u.shape, 4))
    return np.stack(fields)


def project(P, a=141, e=14):
    a, e = np.deg2rad([a, e])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    r = x * np.cos(a) + y * np.sin(a)
    return np.stack(
        [
            y * np.cos(a) - x * np.sin(a),
            z * np.cos(e) - r * np.sin(e),
            r * np.cos(e) + z * np.sin(e),
        ],
        axis=-1,
    )


def draw_patch(ax, S, mapc, rings=False):
    v = project(S)
    color = S[..., 3]
    c = 0.25 * (color[:-1, :-1] + color[1:, :-1] + color[1:, 1:] + color[:-1, 1:])
    coords = np.stack([v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]], axis=-2).reshape(-1, 4, 3)
    order = np.argsort(coords[:, :, 2].mean(1))
    poly = PolyCollection(
        coords[order, :, :2],
        facecolors=mapc.to_rgba(c.ravel()[order]),
        linewidths=0.0,
        edgecolors="none",
        antialiased=False,
        rasterized=True,
        zorder=2,
    )
    ax.add_collection(poly)
    if rings:
        for i in range(0, len(v), 8):
            ax.plot(*v[i, :, :2].T, lw=0.31, alpha=0.43, color="#243040", zorder=3)
            ax.plot(*v[:, i, :2].T, lw=0.31, alpha=0.43, color="#243040", zorder=3)
    for edge in [v[0], v[-1], v[:, 0], v[:, -1]]:
        ax.plot(*edge[:, :2].T, lw=0.42, color="#222e43", zorder=3)


def helix():
    path = ROOT / "helix_initial/sfr_872321_1_300_snap.npz"
    surfaces = []
    slices = []
    with np.load(path) as z:
        params, coeffs = z["par"], z["c"]
    for j, t in zip([0, 3, 6], [0.0, 0.5, 1.0]):
        surfaces.append(surface(params[j], coeffs[j], t))
        slices.append(slice_stack(params[j], coeffs[j]))
    surfaces, slices = np.stack(surfaces), np.stack(slices)
    print("range", np.abs(slices[..., 3]).max(), surfaces[..., 3].max())
    assert np.abs(slices[..., 3]).max() < 1.1 and surfaces[..., 3].max() < 9
    maps = [
        plt.cm.ScalarMappable(Normalize(-1.1, 1.1), "RdBu_r"),
        plt.cm.ScalarMappable(Normalize(0, 9), "viridis"),
    ]
    f, ax = plt.subplots(2, 3, figsize=(5.98, 3.86))
    f.subplots_adjust(left=0.069, right=0.886, bottom=0.015, top=0.91, wspace=0.06, hspace=0.025)
    ang = np.linspace(0, 2 * np.pi, 301)
    for j in range(3):
        top, bottom = ax[:, j]
        top.set_title(r"$t=" + ["0", "1/2", "1"][j] + "$", pad=3)
        for Z in slices[j]:
            draw_patch(top, Z, maps[0])
        bottom.add_patch(Circle((0, 0), 1.0, fc="#f8fafc", ec="#bdc8d3", lw=0.5, zorder=-1))
        for phase in np.arange(0, np.pi, np.pi / 4):
            X = np.column_stack(
                [np.cos(ang) * np.cos(phase), np.cos(ang) * np.sin(phase), np.sin(ang)]
            )
            bottom.plot(*project(X)[:, :2].T, lw=0.33, color="#cdd6df", zorder=0)
        X = np.column_stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)])
        bottom.plot(*project(X)[:, :2].T, lw=0.38, color="#aebec9", ls=(0, (2.0, 1.65)), zorder=0)
        draw_patch(bottom, surfaces[j], maps[1], True)
        for i, b in enumerate([top, bottom]):
            b.set(
                aspect="equal",
                xticks=[],
                yticks=[],
                xlim=(-1.02, 1.02),
                ylim=[(-0.85, 0.85), (-1.02, 1.02)][i],
            )
            for sp in b.spines.values():
                sp.set_visible(False)
            if j == 0:
                b.set_ylabel(["SFR solution", "Interior zero surface"][i], labelpad=4, fontsize=9.5)
    for i in range(2):
        b = ax[i, -1].get_position()
        cb = f.colorbar(
            maps[i], cax=f.add_axes([b.x1 + 0.023, b.y0 + 0.019, 0.0155, b.height - 0.038])
        )
        cb.set_ticks([[-1.1, -0.55, 0, 0.55, 1.1], [0, 3, 6, 9]][i])
        if i == 0:
            cb.ax.set_yticklabels(["−1.1", "−0.55", "0", "0.55", "1.1"])
        cb.ax.tick_params(length=2, pad=2, labelsize=8.4)
        cb.ax.set_title([r"$u_h$", r"$|\nabla u_h|$"][i], fontsize=8.9, pad=5)
    return f


def exact(z, t):
    d = 1 - np.abs(z) ** 2
    a = 4 * np.pi * np.sin(t * np.pi)
    return 2 * d * (z * np.exp(-1j * d * a)).real


def basis(z, par):
    H = z.real[:, None] * par[:, 0] + z.imag[:, None] * par[:, 1] + par[:, 2]
    return (1 - abs(z) ** 2)[:, None] * np.column_stack((np.tanh(H), np.ones(len(z))))


def predict(z, par, c):
    return np.concatenate([basis(z[i : i + 2000], par) @ c for i in range(0, len(z), 2000)])


def vortex():
    rows = []
    for m in ["fixed", "sfr"]:
        for seed in range(671111, 671116):
            with np.load(ROOT / "vortex_confirm" / f"{m}_{seed}_3_2400_snap.npz") as z:
                rows.append((m, z["par"], z["c"]))
    axis = np.linspace(-1, 1, 241)
    z = axis[None, :] + 1j * axis[:, None]
    mask = abs(z) < 1
    zz = z[mask]
    frames = [0.25, 0.5, 0.75, 1.0]
    out = np.empty([3, len(frames), len(zz)])
    for k, t in enumerate(frames):
        out[0, k] = exact(zz, t)
        for i, m in enumerate(["fixed", "sfr"]):
            values = [predict(zz, p[k + 1], c[k + 1]) for arm, p, c in rows if arm == m]
            assert len(values) == 5
            out[i + 1, k] = np.sqrt(np.square(np.array(values) - out[0, k]).mean(axis=0))
    assert np.max(abs(out[0])) < 0.78
    img = np.full((3, len(frames), *z.shape), np.nan)
    img[:, :, mask] = out
    print("plotted max. RMS", out[1:].max(axis=2))
    f, ax = plt.subplots(3, 4, figsize=(5.43, 3.62))
    f.subplots_adjust(left=0.079, right=0.88, bottom=0.018, top=0.918, hspace=0.078, wspace=0.045)
    maximum = np.ceil(np.nanmax(img[1:]) * 20) / 20
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=maximum)
    angle = np.linspace(0, 2 * np.pi, 721)
    for i in range(3):
        for j, t in enumerate([0.25, 0.5, 0.75, 1]):
            a = ax[i, j]
            kw = (
                dict(cmap="RdBu_r", vmin=-0.8, vmax=0.8)
                if i == 0
                else dict(cmap="viridis", norm=norm)
            )
            d = 1 / 240
            im = a.imshow(
                np.nan_to_num(img[i, j]),
                origin="lower",
                extent=[-1 - d, 1 + d, -1 - d, 1 + d],
                interpolation="none",
                rasterized=True,
                **kw,
            )
            im.set_clip_path(Circle((0.0, 0.0), 1, transform=a.transData))
            if i == 0:
                ref = im
                a.set_title(r"$t=" + ["1/4", "1/2", "3/4", "1"][j] + "$", pad=3.0)
                # Analytical interior zero, parameterized by the signed radius.
                r = np.linspace(-1, 1, 901)
                phase = 4 * np.pi * np.sin(t * np.pi) * (1 - r * r)
                a.plot(-r * np.sin(phase), r * np.cos(phase), color="#1b283b", lw=0.54)
            a.plot(np.cos(angle), np.sin(angle), color="#566171", lw=0.5)
            a.set(xticks=[], yticks=[], aspect="equal", xlim=(-1.02, 1.02), ylim=(-1.02, 1.02))
            for sp in a.spines.values():
                sp.set_visible(False)
            if j == 0:
                a.set_ylabel(["Exact", "Fixed", "SFR"][i], labelpad=2, fontsize=9.7)

    def bar(im, start, end, ticks):
        a, b = ax[start, -1].get_position(), ax[end, -1].get_position()
        cb = f.colorbar(
            im, cax=f.add_axes([a.x1 + 0.026, b.y0 + 0.012, 0.018, a.y1 - b.y0 - 0.024])
        )
        cb.set_ticks(ticks, labels=[("%g" % v).replace("-", "−") for v in ticks])
        cb.ax.tick_params(pad=2, labelsize=8.7, length=2)

    bar(ref, 0, 0, [-0.8, 0, 0.8])
    bar(im, 1, 2, [0, 0.01, 0.04, 0.09, 0.16] + ([0.25] if maximum > 0.33 else []) + [maximum])
    return f
