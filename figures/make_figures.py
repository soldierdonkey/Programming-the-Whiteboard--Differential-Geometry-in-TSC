"""Figures for "Programming the Blackboard: Differential Geometry in TSC".

Recomputes, in NumPy, what snippets/tsc_main/src/main.tsc computes, using the same formulas
and the same step sizes, and draws:

  figures/hills.pdf   Figure 1: the chart plane U and the surface M, with
                      a vector carried around the square by parallel
                      transport (sections 2 and 4)
  figures/fields.pdf  Figure 2: df as level sets with grad f, and the
                      contour field (section 3)

Before drawing, it checks its numbers against the ones main.tsc prints
(main.tsc:690-759). If main.tsc changes, rerun `tsym run snippets/tsc_main` and update
EXPECTED below.

Run from the project root:

  python3 figures/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).resolve().parent

# The numbers main.tsc prints (main.tsc:719-759).
EXPECTED = {
    "finish": (-1.07734, 0.61882),
    "length": 1.28664,
    "total_curvature": 2.52245,
    "turn": (-0.81434, 0.58038),
    "grad": (0.33584, 0.36049),
}

# ---------------------------------------------------------------------------
# The surface: f = 3 e^(-0.3 |p - (2, 1)|^2) + 2 e^(-0.2 |p - (-2, -2)|^2)
# (main.tsc:3-7, 255-257). jet() returns f and its derivatives, like Jet.
# ---------------------------------------------------------------------------

BUMPS = [(3.0, 0.3, (2.0, 1.0)), (2.0, 0.2, (-2.0, -2.0))]


def jet(x, y):
    """f, f_x, f_y, f_xx, f_xy, f_yy at (x, y); works on arrays too."""
    total = [0.0] * 6
    for amplitude, rate, (cx, cy) in BUMPS:
        u, w = x - cx, y - cy
        e = amplitude * np.exp(-rate * (u * u + w * w))
        k2 = 2.0 * rate
        parts = [
            e,
            -k2 * u * e,
            -k2 * w * e,
            e * (k2 * k2 * u * u - k2),
            e * k2 * k2 * u * w,
            e * (k2 * k2 * w * w - k2),
        ]
        total = [a + b for a, b in zip(total, parts)]
    return total


def metric(x, y):
    """g_ij = delta_ij + f_i f_j (main.tsc:308-313)."""
    _, fx, fy, *_ = jet(x, y)
    return np.array([[1 + fx * fx, fx * fy], [fx * fy, 1 + fy * fy]])


def christoffel(x, y):
    """Gamma[k][i][j] = f_k f_ij / W, W = 1 + |grad f|^2 (main.tsc:443-455)."""
    _, fx, fy, fxx, fxy, fyy = jet(x, y)
    w = 1 + fx * fx + fy * fy
    hess = np.array([[fxx, fxy], [fxy, fyy]])
    return np.array([fx * hess / w, fy * hess / w])


def gaussian_curvature(x, y):
    _, fx, fy, fxx, fxy, fyy = jet(x, y)
    w = 1 + fx * fx + fy * fy
    return (fxx * fyy - fxy * fxy) / (w * w)


# ---------------------------------------------------------------------------
# Parallel transport: dV^k/dt = -Gamma^k_ij c'^i V^j, by RK4 with step
# 0.0025 on each side of the square (main.tsc:566-628).
# ---------------------------------------------------------------------------

CORNERS = [(1.0, 0.0), (3.0, 0.0), (3.0, 2.0), (1.0, 2.0)]
STEP = 0.0025


def rate(point, velocity, v):
    return -np.einsum("kij,i,j->k", christoffel(*point), velocity, v)


def transport_square(start):
    """The vector at every step around the square, with the points."""
    points, vectors = [np.array(CORNERS[0])], [np.array(start, float)]
    v = np.array(start, float)
    n = round(1 / STEP)
    for a, b in zip(CORNERS, CORNERS[1:] + CORNERS[:1]):
        a, b = np.array(a), np.array(b)
        velocity = b - a
        at = lambda t: a + t * velocity
        for i in range(n):
            t, h = i * STEP, STEP
            k1 = rate(at(t), velocity, v)
            k2 = rate(at(t + h / 2), velocity, v + h / 2 * k1)
            k3 = rate(at(t + h / 2), velocity, v + h / 2 * k2)
            k4 = rate(at(t + h), velocity, v + h * k3)
            v = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            points.append(at(t + h))
            vectors.append(v)
    return np.array(points), np.array(vectors)


def total_curvature(cells=100):
    """Midpoint rule for the integral of K dA over the square (main.tsc:476-534)."""
    (x0, y0), (x1, y1) = CORNERS[0], CORNERS[2]
    xs = x0 + (np.arange(cells) + 0.5) * (x1 - x0) / cells
    ys = y0 + (np.arange(cells) + 0.5) * (y1 - y0) / cells
    X, Y = np.meshgrid(xs, ys)
    g = metric(X, Y)
    det = g[0, 0] * g[1, 1] - g[0, 1] ** 2
    cell = (x1 - x0) * (y1 - y0) / cells**2
    return float(np.sum(gaussian_curvature(X, Y) * np.sqrt(det)) * cell)


def turn(g, a, b):
    """cos and sin of the angle from a to b, measured by g (main.tsc:650-656)."""
    norm = lambda v: np.sqrt(v @ g @ v)
    lengths = norm(a) * norm(b)
    cross = a[0] * b[1] - a[1] * b[0]
    return (a @ g @ b) / lengths, np.sqrt(np.linalg.det(g)) * cross / lengths


def gradient(x, y):
    """grad f = g^-1 df (main.tsc:401-403)."""
    _, fx, fy, *_ = jet(x, y)
    return np.linalg.solve(metric(x, y), [fx, fy])


def check():
    east = np.array([1.0, 0.0])
    points, vectors = transport_square(east)
    finish = vectors[-1]
    g = metric(*CORNERS[0])
    got = {
        "finish": tuple(finish),
        "length": float(np.sqrt(finish @ g @ finish)),
        "total_curvature": total_curvature(),
        "turn": turn(g, east, finish),
        "grad": tuple(gradient(1.0, 0.0)),
    }
    for key, want in EXPECTED.items():
        assert np.allclose(got[key], want, atol=2e-5), (key, got[key], want)
    print("matches main.tsc:", {k: np.round(v, 5) for k, v in got.items()})
    return points, vectors


# ---------------------------------------------------------------------------
# Style: grayscale, Computer Modern labels, sized for an 11pt article
# column (about 4.8in wide).
# ---------------------------------------------------------------------------

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    }
)
WIDTH = 4.8
INK = "black"
MID = "0.45"
LIGHT = "0.72"
LO, HI = -5.0, 5.0


def chart_axes(ax):
    ax.set_xlim(LO, HI)
    ax.set_ylim(LO, HI)
    ax.set_aspect("equal")
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.tick_params(labelsize=7, length=2)
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_ylabel("$y$", labelpad=1, rotation=0)


def contours(ax, levels=np.arange(0.25, 3.0, 0.25), **kw):
    xs = np.linspace(LO, HI, 300)
    X, Y = np.meshgrid(xs, xs)
    ax.contour(X, Y, jet(X, Y)[0], levels=levels, colors=LIGHT, linewidths=0.5, **kw)


def arrow2d(ax, base, v, scale=1.0, color=INK, lw=1.1, **kw):
    ax.annotate(
        "",
        xy=(base[0] + scale * v[0], base[1] + scale * v[1]),
        xytext=tuple(base),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=8),
        **kw,
    )


# ---------------------------------------------------------------------------
# Figure 1: the chart and the surface, with the transported vector
# ---------------------------------------------------------------------------


def lift(x, y):
    return np.array([x, y, jet(x, y)[0]])


def push(x, y, v):
    """dphi_p(v) = (v^x, v^y, f_x v^x + f_y v^y), Chart.push (main.tsc:285-290)."""
    _, fx, fy, *_ = jet(x, y)
    return np.array([v[0], v[1], fx * v[0] + fy * v[1]])


def figure_hills(points, vectors):
    fig = plt.figure(figsize=(WIDTH, 2.45))
    left = fig.add_axes([0.06, 0.13, 0.36, 0.80])
    right = fig.add_axes([0.42, -0.02, 0.60, 1.08], projection="3d")

    # Samples along the loop: every eighth of a side, in gray.
    n = round(1 / STEP)
    samples = list(range(0, 4 * n, n // 4))
    scale = 0.55  # draw vectors at 0.55 of their chart length

    # -- left: the chart plane U ------------------------------------------
    chart_axes(left)
    left.set_xlim(-1.0, 5.0)
    left.set_ylim(-1.8, 4.2)
    left.set_xticks([0, 1, 2, 3, 4])
    left.set_yticks([-1, 0, 1, 2, 3, 4])
    contours(left)
    square = np.array(CORNERS + CORNERS[:1])
    left.plot(square[:, 0], square[:, 1], color=INK, lw=1.0)
    for i in samples[1:]:
        arrow2d(left, points[i], vectors[i], scale, color=MID, lw=0.7)
    arrow2d(left, points[0], vectors[0], scale, lw=1.3)
    arrow2d(left, points[-1], vectors[-1], scale, lw=1.3)
    left.plot(*CORNERS[0], "o", color=INK, ms=2.5)
    left.text(1.0, -0.25, "$p$", ha="center", va="top")
    left.text(1.62, -0.22, r"$\partial_x$", ha="left", va="top")
    left.text(0.36, 0.42, r"$P_\gamma\,\partial_x$", ha="right", va="bottom")
    left.text(2.0, 2.15, r"$\gamma$", ha="center", va="bottom")
    left.text(4.85, 4.05, "$U$", ha="right", va="top", fontsize=11)

    # -- right: the surface M in R^3 --------------------------------------
    xs = np.linspace(-4.5, 5.0, 120)
    X, Y = np.meshgrid(xs, xs)
    Z = jet(X, Y)[0]
    light = LightSource(azdeg=315, altdeg=50)
    shade = light.shade(Z, cmap=plt.cm.gray, vert_exag=1.0, blend_mode="soft", vmin=-5.0, vmax=4.0)
    right.plot_surface(X, Y, Z, facecolors=shade, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, alpha=1.0)
    grid = np.arange(-4.5, 5.01, 0.5)
    for c in grid:
        right.plot(np.full_like(xs, c), xs, jet(c, xs)[0], color="0.5", lw=0.12)
        right.plot(xs, np.full_like(xs, c), jet(xs, c)[0], color="0.5", lw=0.12)

    elev, azim = 40, -58
    span, zspan, zbox = 9.5, 3.2, 0.45
    right.view_init(elev=elev, azim=azim)
    right.set_proj_type("ortho")
    right.set_xlim(-4.5, 5.0)
    right.set_ylim(-4.5, 5.0)
    right.set_zlim(0, zspan)
    right.set_box_aspect((1, 1, zbox), zoom=1.25)
    right.set_axis_off()

    # Hidden-line test: a point of M is hidden when the surface rises above
    # the straight line from it toward the viewer. Heights are stretched by
    # the box aspect, so the line climbs at that rate.
    e, a = np.radians(elev), np.radians(azim)
    stretch = (zbox / zspan) / (1 / span)
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e) / stretch])

    def hidden(x, y):
        z = jet(x, y)[0]
        ts = np.linspace(0.05, 8.0, 200)
        rx, ry, rz = x + ts * toward[0], y + ts * toward[1], z + ts * toward[2]
        return bool(np.any(jet(rx, ry)[0] > rz + 0.01))

    right.computed_zorder = False
    lift_eps = 0.04
    loop = np.array([lift(*q) for q in points])
    loop[:, 2] += lift_eps
    covered = np.array([hidden(*q) for q in points])
    # Runs of visible and hidden points: solid where seen, dashed where not.
    edges = np.flatnonzero(np.diff(covered.astype(int))) + 1
    for run in np.split(np.arange(len(points)), edges):
        run = np.append(run, min(run[-1] + 1, len(points) - 1))
        if covered[run[0]]:
            right.plot(*loop[run].T, color=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=10)
        else:
            right.plot(*loop[run].T, color=INK, lw=1.2, zorder=10)

    def arrow3d(i, color, lw, size):
        base = loop[i]
        tip = size * push(*points[i], vectors[i])
        right.quiver(*base, *tip, color=color, lw=lw, arrow_length_ratio=0.22, zorder=11)

    for i in samples[1:]:
        if not covered[i]:
            arrow3d(i, MID, 0.7, 0.8)
    arrow3d(0, INK, 1.4, 1.1)
    arrow3d(len(points) - 1, INK, 1.4, 1.1)
    right.scatter(*loop[0], color=INK, s=6, zorder=12, depthshade=False)
    right.text(*(loop[0] + [0.1, -0.3, -0.45]), r"$\varphi(p)$", zorder=13, ha="left", va="top")
    right.text2D(0.08, 0.82, "$M$", transform=right.transAxes, fontsize=11)

    # phi: from the chart to the surface
    fig.add_artist(FancyArrowPatch(
        (0.43, 0.62), (0.52, 0.62), transform=fig.transFigure,
        arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=9,
    ))
    fig.text(0.475, 0.645, r"$\varphi$", ha="center", va="bottom")

    fig.savefig(OUT / "hills.pdf", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: df, grad f and the contour field in the chart
# ---------------------------------------------------------------------------


def figure_fields():
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), constrained_layout=True)
    q = np.linspace(-4.5, 4.5, 11)
    QX, QY = np.meshgrid(q, q)
    _, fx, fy, *_ = jet(QX, QY)
    w = 1 + fx * fx + fy * fy
    gx, gy = fx / w, fy / w  # grad f = g^-1 df = (f_x, f_y) / W for a graph
    p = (1.0, 0.0)

    for ax in (a, b):
        chart_axes(ax)
        contours(ax)
        ax.plot(*p, "o", color=INK, ms=3, zorder=5)
        ax.text(p[0] + 0.15, p[1] - 0.2, "$p$", ha="left", va="top")

    # (a) df as its level sets; grad f across them
    small = np.hypot(fx, fy) < 0.08
    gx, gy = np.ma.masked_where(small, gx), np.ma.masked_where(small, gy)
    a.quiver(QX, QY, gx, gy, color=INK, angles="xy", scale_units="xy", scale=0.6, width=0.006, headwidth=3.2, headlength=3.6, headaxislength=3.2)
    a.set_title(r"(a) $df$ and $\operatorname{grad} f$", fontsize=9)

    # (b) the contour field -f_y d/dx + f_x d/dy, along the level sets
    b.quiver(QX, QY, np.ma.masked_where(small, -fy), np.ma.masked_where(small, fx), color=INK, angles="xy", scale_units="xy", scale=1.75, width=0.006, headwidth=3.2, headlength=3.6, headaxislength=3.2)
    b.set_title(r"(b) $-f_y\,\partial_x + f_x\,\partial_y$", fontsize=9)
    b.set_ylabel("")

    fig.savefig(OUT / "fields.pdf")
    plt.close(fig)


if __name__ == "__main__":
    points, vectors = check()
    figure_hills(points, vectors)
    figure_fields()
    print("wrote", OUT / "hills.pdf", "and", OUT / "fields.pdf")
