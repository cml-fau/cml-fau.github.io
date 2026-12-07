"""Figures for the lecture slides neural_ode_pde_solvers.tex.

Run from the repository root:

    .venv/bin/python lectures/06_neural_ode_pde_solvers/make_figures.py [preview_dir]

The figures reuse the house style of the notebooks (notebooks/plotting.py), so the slides
and the notebooks look alike.  PDFs go to images/ next to this script; if a preview
directory is given, PNG copies are written there as well.

The experiments are the code cells of notebook 13b, executed here as they are: same code,
same seeds, so every number on the slides is the number the notebook prints.  The figures
are then redrawn at their size on the slide.  Every number quoted on the slides is printed
by this script.  The whole run takes about ten minutes on a laptop CPU (the PINN trainings).

Three figures are animations (save_animation): their frames are the pages of images/<name>.pdf,
which the slides play with \\animategraphics, and the same animation is written as
videos/<name>.gif for the course website.
"""
import json
import base64
import pathlib
import sys
import time
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))

import numpy as np
import torch
import matplotlib
import plotting as P                       # the course palette and figure helpers

matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*non-interactive.*")

OUT = pathlib.Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)
VIDEOS = pathlib.Path(__file__).resolve().parent / "videos"
VIDEOS.mkdir(exist_ok=True)
PREVIEW = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
if PREVIEW:
    PREVIEW.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    """Write the figure with a transparent background, so the slide's own colour shows through."""
    fig.savefig(OUT / f"{name}.pdf", transparent=True)
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=170, transparent=True)
    plt.close(fig)
    print("wrote", name)


def save_animation(fig, name, draw, frames, fps, poster):
    """Write an animation: images/name.pdf with one frame per page, for the slides, and videos/name.gif.

    draw(k) turns the figure into frame k, for k = 0, ..., frames - 1.  Frame `poster` is the still
    that viewers which do not play animations show (and that prints); the layout is computed for it
    and then frozen, so that nothing moves from frame to frame.
    """
    draw(poster)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    with PdfPages(OUT / f"{name}.pdf") as pdf:
        for k in range(frames):
            draw(k)
            pdf.savefig(fig, transparent=True)
    dpi = min(300, 640 / fig.get_figwidth())               # GIFs about 640 pixels wide
    FuncAnimation(fig, draw, frames=frames, cache_frame_data=False).save(
        VIDEOS / f"{name}.gif", writer=PillowWriter(fps=fps), dpi=dpi)
    if PREVIEW:
        draw(poster)
        fig.savefig(PREVIEW / f"{name}.png", dpi=170, transparent=True)
    plt.close(fig)
    print(f"wrote animation {name}: {frames} frames, still = frame {poster}")


def slope_marks(ax, t, u, slope, length=0.085, **kw):
    """Short segments with the given slopes, centred at the points (t, u), all `length` inches long.

    The limits of ax must be set: the segments are drawn in data coordinates for the current layout.
    """
    ax.figure.canvas.draw()
    box = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    sx, sy = box.width / (x1 - x0), box.height / (y1 - y0)              # inches per unit
    half = length / 2 / np.sqrt(sx ** 2 + (np.asarray(slope) * sy) ** 2)
    segments = [[(a - d, b - d * s), (a + d, b + d * s)] for a, b, s, d in zip(t, u, slope, half)]
    return ax.add_collection(LineCollection(segments, **kw))


def sci(value):
    """A number as the slides write it: 0.31, or 4.0 x 10^-7 in mathtext."""
    if value >= 0.01:
        return f"{value:.2f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\cdot10^{{{int(exponent)}}}$"


# ---------------------------------------------------------------------------------------
# 0. Run the experiments: the code cells of notebook 13b
# ---------------------------------------------------------------------------------------
notebook = json.loads((ROOT / "notebooks" / "13b_neural_ode_pde_solvers.ipynb").read_text())
cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
code = "\n\n".join("\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%"))
                   for cell in cells)
plt.show = lambda *args, **kwargs: plt.close("all")      # the notebook's own figures are not needed here
nb = {"__name__": "notebook13b"}
start = time.time()
exec(compile(code, "notebook 13b", "exec"), nb)
print(f"\nnotebook 13b ran in {time.time() - start:.0f} s\n")

# Slides: figures drawn at their size on the slide (\textwidth = 4.25 in), so fonts stay as set here.
P.style(**{"axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
           "legend.fontsize": 6.5, "lines.linewidth": 1.3, "axes.titlepad": 4})
ev, rel_l2 = nb["evaluate"], nb["rel_l2"]
seed, mlp, D, train = nb["seed"], nb["mlp"], nb["D"], nb["train"]
results = nb["results"]
W = 4.25                                   # \textwidth of the slides, in inches


def field(ax, x, y, Z, title, cmap="RdBu_r", signed=True, ylabel="$t$", cbar=True):
    vmax = np.abs(Z).max()
    im = ax.pcolormesh(x, y, Z, cmap=cmap, shading="gouraud", vmin=-vmax if signed else 0, vmax=vmax,
                       rasterized=True)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_visible(False)
    P.label(ax, "$x$", ylabel, title=title)


# ---------------------------------------------------------------------------------------
# 1. Neural networks are nonlinear approximators
# ---------------------------------------------------------------------------------------
target, sigmoid = nb["target"], nb["sigmoid"]

# The approximation problem, animated: g, the tube |g - f| < eps around it, and the least-squares
# polynomials f of degree 0 to 8; they enter the tube at degree 4, the still of the slides.
x = np.linspace(0, 1, 600)
eps = 0.15
fits = [np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyfit(x, target(x), d)) for d in range(9)]
errors = [np.abs(f - target(x)).max() for f in fits]
fig, ax = P.panels(figsize=(2.25, 1.65))
ax.plot(x, target(x), "--", color=P.INK, lw=1, label="$g$")
ax.fill_between(x, target(x) - eps, target(x) + eps, color=P.GREY, alpha=0.3, lw=0, label=r"$|g-f|<\varepsilon$")
line_f, = ax.plot(x, fits[4], color=P.BLUE, lw=1.2, label="$f$")
P.label(ax, "$x$", xticks=[0, 0.5, 1], ylim=(-0.4, 1.45), legend=dict(fontsize=6, loc="upper right"))


def draw_approximation(d):
    line_f.set_ydata(fits[d])
    inside = errors[d] < eps
    ax.set_title(f"degree {d}: error {errors[d]:.2f}" + (r" $<\varepsilon$" if inside else ""),
                 color=P.INK if inside else P.NOTE)


save_animation(fig, "approximation", draw_approximation, len(fits), fps=1.5, poster=4)
print(f"approximation: max errors of the polynomials of degree 0 to 8 {[round(float(e), 3) for e in errors]}, eps = {eps}")

x = np.linspace(-1, 1, 600)
nodes = np.linspace(-1, 1, 9)
fig, ax = P.panels(figsize=(2.05, 1.15))
for j, node in enumerate(nodes):
    ax.plot(x, np.maximum(0, 1 - np.abs(x - node) / (nodes[1] - nodes[0])), color=P.GREY if j % 2 else P.INK, lw=1)
P.label(ax, "$x$", yticks=[0, 1], xticks=[-1, 0, 1])
save(fig, "basis_linear")

net10 = nb["nets"][10]
w, b = net10[0].weight.detach().numpy().ravel(), net10[0].bias.detach().numpy().ravel()
fig, ax = P.panels(figsize=(2.05, 1.15))
for i in range(len(w)):
    ax.plot(x, np.tanh(w[i] * x + b[i]), color=P.CYCLE[i % 5], lw=1)
P.label(ax, "$x$", yticks=[-1, 0, 1], xticks=[-1, 0, 1])
save(fig, "basis_nonlinear")

z = np.linspace(-3, 3, 400)
fig, (ax1, ax2) = P.panels(1, 2, figsize=(2.45, 2.45))
for wv, alpha in zip((0.5, 1, 3, 10), (0.35, 0.55, 0.75, 1.0)):
    ax1.plot(z, sigmoid(wv * z), color=P.BLUE, alpha=alpha, label=f"$w={wv}$")
P.label(ax1, title=r"sigmoid $\sigma(wx)$, $w=0.5,1,3,10$", legend=False, xticks=[-3, 0, 3], yticks=[0, 1])
for (name, values), color in zip({"tanh": np.tanh(z), "sigmoid": sigmoid(z), "ReLU": np.maximum(z, 0),
                                  "sin": np.sin(z)}.items(), (P.BLUE, P.AQUA, P.ORANGE, P.MAGENTA)):
    ax2.plot(z, values, color=color, label=name)
P.label(ax2, "$x$", title="activation functions", ylim=(-1.3, 3.3), legend=dict(fontsize=6, ncol=2, loc="upper left"),
        xticks=[-3, 0, 3], yticks=[-1, 0, 1, 2])
save(fig, "neuron")

xs = np.linspace(-1, 1, 600)
fig, ax = P.panels(figsize=(2.3, 1.75))
total = np.zeros_like(xs)
for k, (c, wv, bv, color) in enumerate(((0.8, 6, 0.5, P.AQUA), (-0.8, 6, -0.1, P.MAGENTA), (0.5, 9, -0.6, P.ORANGE))):
    part = c * np.tanh(wv * (xs + bv))
    total += part
    ax.plot(xs, part, "--", color=color, lw=1, label=f"neuron {k + 1}")
ax.plot(xs, total, color=P.BLUE, lw=2, label="their sum")
P.label(ax, "$x$", ylim=(-1.0, 1.65), xticks=[-1, 0, 1], legend=dict(fontsize=6, ncol=2, loc="upper center"))
save(fig, "shallow")

xb = np.linspace(0, 1, 1500)
bump_network = nb["bump_network"]
fig, axes = P.panels(3, figsize=(W, 1.45))
step_a, step_b = sigmoid(40 * (xb - 0.35)), sigmoid(40 * (xb - 0.65))
axes[0].plot(xb, step_a, color=P.GREY, lw=1)
axes[0].plot(xb, step_b, ":", color=P.GREY, lw=1.2)
axes[0].plot(xb, step_a - step_b)
P.label(axes[0], "$x$", title="2 neurons, 1 bump", xticks=[0, 0.5, 1])
for ax, m in zip(axes[1:], (6, 30)):
    ax.plot(xb, target(xb), "--", color=P.INK, lw=1)
    ax.plot(xb, bump_network(xb, m))
    P.label(ax, "$x$", title=f"{m} bumps: error {np.abs(bump_network(xb, m) - target(xb)).max():.2f}", xticks=[0, 0.5, 1])
save(fig, "bumps")
print("bumps: max error 6 ->", f"{np.abs(bump_network(xb, 6) - target(xb)).max():.3f}",
      " 30 ->", f"{np.abs(bump_network(xb, 30) - target(xb)).max():.3f}")

chirp, x_plot = nb["chirp"], nb["x_plot"]
fig, axes = P.panels(4, figsize=(W, 1.35), sharey=True)
for ax, (N, net) in zip(axes, nb["nets"].items()):
    ax.plot(x_plot, chirp(x_plot), "--", color=P.INK, lw=0.9)
    ax.plot(x_plot, ev(net, x_plot), lw=1.1)
    P.label(ax, "$x$", title=f"$N={N}$: {nb['max_errors'][N]:.3f}", xticks=[-1, 0, 1])
save(fig, "uat")
print("universal approximation, max errors:", {N: round(float(e), 4) for N, e in nb["max_errors"].items()})

# Training is optimization, animated: gradient descent (step 0.1, 30 steps) on a non-convex toy loss,
# from two nearby starting points; the still is the last step.
toy_loss = lambda th: th ** 4 / 4 - th ** 2 + 0.3 * th + 1.2
toy_grad = lambda th: th ** 3 - 2 * th + 0.3
theta = np.linspace(-2.1, 2.0, 400)
fig, ax = P.panels(figsize=(2.25, 1.65))
ax.plot(theta, toy_loss(theta), color=P.INK, lw=1.1)
descents = []
for th0, color, where, name in ((-0.15, P.BLUE, (-1.47, -0.45), "global minimum"),
                                (0.45, P.ORANGE, (1.32, 0.38), "local minimum")):
    th = [th0]
    for _ in range(30):
        th.append(th[-1] - 0.1 * toy_grad(th[-1]))
    th = np.array(th)
    ax.plot(th0, toy_loss(th0), "o", color=color, ms=5, mfc="white", mew=1.2)
    ax.text(*where, name, ha="center", va="top", fontsize=6.5, color=P.NOTE)
    trail, = ax.plot(th, toy_loss(th), "o-", color=color, ms=2.5, lw=0.8)
    ball, = ax.plot(th[-1], toy_loss(th[-1]), "o", color=color, ms=5)
    descents.append((th, trail, ball))
P.label(ax, r"parameter $\theta$", r"loss $\mathcal{L}(\theta)$", ticks=False, ylim=(-0.75, 2.0))


def draw_descent(k):
    for th, trail, ball in descents:
        trail.set_data(th[:k + 1], toy_loss(th[:k + 1]))
        ball.set_data([th[k]], [toy_loss(th[k])])


save_animation(fig, "landscape", draw_descent, 31, fps=6, poster=30)
print(f"toy loss: gradient descent from -0.15 ends at {descents[0][0][-1]:.2f}, "
      f"from 0.45 at {descents[1][0][-1]:.2f}")

fig, (ax_f, ax_df) = P.panels(2, figsize=(W, 1.5))
ax_f.plot(x_plot, chirp(x_plot), "--", color=P.INK, lw=0.9, label="target")
ax_f.plot(x_plot, nb["u_tanh"], label="tanh")
ax_f.plot(x_plot, nb["u_relu"], color=P.ORANGE, lw=1, label="ReLU")
P.label(ax_f, "$x$", title="the function", legend=dict(fontsize=6, ncol=3, loc="lower left"), ylim=(-1.6, 1.4))
ax_df.plot(x_plot, nb["chirp_derivative"](x_plot), "--", color=P.INK, lw=0.9)
ax_df.plot(x_plot, nb["du_tanh"])
ax_df.plot(x_plot, nb["du_relu"], color=P.ORANGE, lw=1)
P.label(ax_df, "$x$", title="its derivative (never trained on)")
save(fig, "derivatives")
print(f"derivative max errors: tanh {np.abs(nb['du_tanh'] - nb['chirp_derivative'](x_plot)).max():.2f}, "
      f"ReLU {np.abs(nb['du_relu'] - nb['chirp_derivative'](x_plot)).max():.2f}")

# ---------------------------------------------------------------------------------------
# 2. Approximating solutions to differential equations
# ---------------------------------------------------------------------------------------
from scipy.special import erf
xs = np.linspace(0, 2, 300)
fig, ax = P.panels(figsize=(2.15, 1.75))
ax.plot(xs, np.exp(-xs ** 2), color=P.GREY, lw=1, label="$e^{-x^2}$")
ax.plot(xs, np.sqrt(np.pi) / 2 * erf(xs), "--", color=P.INK, label="exact $F$")
ax.plot(xs, ev(nb["F"], xs), lw=1.1, label=r"network $F_\theta$")
ax.plot(2, nb["I_network"], "o", color=P.ORANGE, ms=4)
P.label(ax, "$x$", legend=dict(fontsize=6, loc="center right"))
save(fig, "integral")
I_rel = abs(nb["I_network"] - nb["I_exact"]) / nb["I_exact"]
print(f"integral: network {nb['I_network']:.8f}, exact {nb['I_exact']:.8f}, relative error {I_rel:.1e}")

fig, ax = P.panels(figsize=(2.15, 1.75))
ax.plot(nb["p"], nb["I_family_exact"], "--", color=P.INK, label="exact")
ax.plot(nb["p"], nb["I_family"], lw=1.1, label=r"$F_\theta(1,p)$")
P.label(ax, "$p$", "$I(p)$")
save(fig, "family")
print(f"family of integrals: max relative error {np.max(np.abs(nb['I_family'] - nb['I_family_exact']) / nb['I_family_exact']):.1e}")

# Learning from data, and learning from the equation, for u' = -k u, u(0) = 1 (a drug eliminated from
# the blood): the data are values of the solution at a few times; the equation prescribes the slope
# at every point.
k_dec, T_dec = 2.0, 2.0
t = np.linspace(0, T_dec, 400)
frame = dict(xlim=(0, 2), ylim=(-0.35, 1.3), xticks=[0, 1, 2], yticks=[0, 1])
fig, ax = P.panels(figsize=(2.2, 1.6))
t_j = np.linspace(0.15, 1.85, 7)
ax.plot(t_j, np.exp(-k_dec * t_j), "o", color=P.ORANGE, ms=3.5)
P.label(ax, "$t$", "$u$", title=r"data: samples $u_j$ at times $t_j$", **frame)
save(fig, "ode_data")

fig, ax = P.panels(figsize=(2.2, 1.6))
P.label(ax, "$t$", "$u$", title=r"equation: slopes $u'=-k\,u$", **frame)
tt, uu = np.meshgrid(np.linspace(0.15, 1.85, 7), np.linspace(-0.2, 1.15, 6))
slope_marks(ax, tt.ravel(), uu.ravel(), -k_dec * uu.ravel(), color=P.BLUE, lw=0.9)
ax.plot(0, 1, "o", color=P.ORANGE, ms=3.5, clip_on=False, zorder=5)
save(fig, "ode_slopes")

# A PINN that learns: the decay PINN of notebook 13b (soft initial condition), trained again with the
# same code and seed, with snapshots of the network and of its residual along the way.
tc_dec = torch.linspace(0, T_dec, 64).reshape(-1, 1).requires_grad_(True)
t0_dec = torch.zeros(1, 1)
seed(0)
u_dec = mlp(1, 1, width=32, depth=2)


def loss_decay():
    u = u_dec(tc_dec)
    return ((D(u, tc_dec) + k_dec * u) ** 2).mean() + ((u_dec(t0_dec) - 1) ** 2).mean()


def snapshot():
    u = u_dec(tc_dec)
    return dict(u=ev(u_dec, t), r=(D(u, tc_dec) + k_dec * u).detach().numpy().ravel(), loss=loss_decay().item())


SNAPSHOTS = (20, 50)                        # the iterations shown between the first and the last
snaps, updates = {0: snapshot()}, [0]


def watch(seconds):
    updates[0] += 1
    if updates[0] in SNAPSHOTS:
        snaps[updates[0]] = snapshot()


history_decay = train(u_dec.parameters(), loss_decay, adam_steps=2000, lbfgs_steps=300, callback=watch, every=1)
final = len(history_decay)
snaps[final] = snapshot()
t500 = np.linspace(0, T_dec, 500)
print(f"decay PINN trained again: relative error {rel_l2(ev(u_dec, t500), np.exp(-k_dec * t500)):.2e} "
      f"(notebook: {results['decay, soft'][0]:.2e})")
for it in (0, *SNAPSHOTS, final):
    print(f"  iteration {it:4d}: loss {snaps[it]['loss']:.1e}, max |residual| {np.abs(snaps[it]['r']).max():.1e}")
tc_np = tc_dec.detach().numpy().ravel()


def residual_panel(ax, r, ylim):
    ax.axhline(0, color=P.RULE, lw=0.8)
    ax.vlines(tc_np, 0, r, color=P.BLUE, lw=0.7)
    ax.plot(tc_np, r, ".", color=P.BLUE, ms=2)
    ax.set_ylim(*ylim)


fig, axes = P.panels(4, 2, figsize=(W, 2.05), sharex=True, sharey="row")
shown = (0, *SNAPSHOTS, final)
r_max = 1.1 * max(np.abs(snaps[it]["r"]).max() for it in shown)
for j, (it, snap) in enumerate((it, snaps[it]) for it in shown):
    ax_u, ax_r = axes[:, j]
    ax_u.plot(t, np.exp(-k_dec * t), "--", color=P.INK, lw=0.8)
    ax_u.plot(t, snap["u"], color=P.BLUE, lw=1.1)
    ax_u.plot(0, 1, "o", color=P.ORANGE, ms=3, clip_on=False, zorder=5)
    P.label(ax_u, title=f"iteration {it}" if j < 3 else "after training", ylim=(-0.1, 1.15), yticks=[0, 1],
            ylabel="$u$" if j == 0 else None)
    residual_panel(ax_r, snap["r"], (-r_max, r_max))
    P.label(ax_r, "$t$", title=f"loss {sci(snap['loss'])}", xticks=[0, 2], ylabel="residual" if j == 0 else None)
save(fig, "pinn_training")

# What does the network learn?  The decay PINN, t -> u_theta(t) (the network trained above), and the
# Lorenz trajectory on which the neural ODE of notebook 13, section 6, is trained: from (1, 1, 1), 2000
# RK4 steps of 0.01, as in the notebook, which adds observation noise 0.1 (left out here).
fig, ax = P.panels(figsize=(2.1, 1.6))
ax.plot(t, snaps[final]["u"], color=P.BLUE)
ax.plot(0, 1, "o", color=P.ORANGE, ms=4, clip_on=False, zorder=5)
P.label(ax, "$t$", "$u$", title=r"$t\mapsto u_\theta(t)$", xticks=[0, 1, 2], yticks=[0, 1], ylim=(-0.05, 1.1))
save(fig, "learned_trajectory")

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
lorenz = lambda x: np.array([SIGMA * (x[1] - x[0]), x[0] * (RHO - x[2]) - x[1], x[0] * x[1] - BETA * x[2]])
state, h, path_lorenz = np.array([1.0, 1.0, 1.0]), 0.01, []
for _ in range(2001):
    path_lorenz.append(state)
    k1 = lorenz(state)
    k2 = lorenz(state + h / 2 * k1)
    k3 = lorenz(state + h / 2 * k2)
    k4 = lorenz(state + h * k3)
    state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
path_lorenz = np.array(path_lorenz)
fig, ax = P.panels(figsize=(2.1, 1.6))
ax.plot(path_lorenz[:, 0], path_lorenz[:, 2], color=P.GREY, lw=0.6)
ax.plot(*path_lorenz[0, [0, 2]], "o", color=P.INK, ms=3)
P.label(ax, "$x_1$", "$x_3$", title="one trajectory: the data")
save(fig, "lorenz_data")

# Figure 4 of notebook 13: the neural ODE integrated from a new initial condition, copied from the
# notebook's saved output (it trains for a few minutes there).
notebook13 = json.loads((ROOT / "notebooks" / "13_neuralodes.ipynb").read_text())
cell = next(c for c in notebook13["cells"] if c["cell_type"] == "code" and "Neural ODE test" in "".join(c["source"]))
png = next(o["data"]["image/png"] for o in cell["outputs"] if "image/png" in o.get("data", {}))
(OUT / "lorenz_neural_ode.png").write_bytes(base64.b64decode(png))
print("wrote lorenz_neural_ode (Figure 4 of notebook 13)")

# ---------------------------------------------------------------------------------------
# 3. PINNs for ODEs
# ---------------------------------------------------------------------------------------
# The equation u' = -k u prescribes a slope at every point; the initial condition picks one solution.
fig, ax = P.panels(figsize=(2.2, 1.75))
P.label(ax, "$t$", "$u$", xlim=(0, 2), ylim=(-0.4, 1.35), xticks=[0, 1, 2], yticks=[0, 1])
tt, uu = np.meshgrid(np.linspace(0.1, 1.9, 10), np.linspace(-0.3, 1.25, 7))
slope_marks(ax, tt.ravel(), uu.ravel(), -k_dec * uu.ravel(), color=P.GREY, lw=0.8)
for u0 in (-0.35, 0.3, 0.6, 1.35):
    ax.plot(t, u0 * np.exp(-k_dec * t), color=P.BLUE, alpha=0.35, lw=0.9)
ax.plot(t, np.exp(-k_dec * t), color=P.INK, lw=1.4)
ax.plot(0, 1, "o", color=P.ORANGE, ms=4, clip_on=False, zorder=5)
save(fig, "slope_field")

t = np.linspace(0, 2, 500)
exact = np.exp(-2 * t)
fig, axes = P.panels(3, figsize=(W, 1.45))
axes[0].plot(t, exact, "--", color=P.INK, label="exact")
axes[0].plot(t, ev(nb["u_soft"], t), lw=1.1, label="soft")
axes[0].plot(t, ev(nb["u_hard"], t), ":", color=P.ORANGE, lw=1.6, label="hard")
P.label(axes[0], "$t$", title="solution", legend=dict(fontsize=6))
P.curves(axes[1], t, {"soft": np.abs(ev(nb["u_soft"], t) - exact),
                      "hard": (np.abs(ev(nb["u_hard"], t) - exact), P.ORANGE)}, log="y", xlabel="$t$",
         title="pointwise error", legend=False)
P.curves(axes[2], None, {"soft": nb["history_soft"], "hard": (nb["history_hard"], P.ORANGE)}, log="y",
         xlabel="iteration", title="loss", legend=False)
save(fig, "decay")

# Soft and hard constraints: six untrained networks of the architecture of the decay PINN (seeds 0 to 5).
t = np.linspace(0, 2, 300)
fig, (ax_s, ax_h) = P.panels(2, figsize=(W, 1.45), sharey=True)
for s in range(6):
    seed(s)
    n_t = ev(mlp(1, 1, width=32, depth=2), t)
    ax_s.plot(t, n_t, color=P.BLUE, lw=0.9, alpha=0.75)
    ax_h.plot(t, 1 + t * n_t, color=P.BLUE, lw=0.9, alpha=0.75)
for ax in (ax_s, ax_h):
    ax.plot(0, 1, "o", color=P.ORANGE, ms=4, clip_on=False, zorder=5)
P.label(ax_s, "$t$", "$u$", title=r"soft: $u_\theta=N_\theta(t)$", xticks=[0, 1, 2])
P.label(ax_h, "$t$", title=r"hard: $u_\theta=1+t\,N_\theta(t)$", xticks=[0, 1, 2])
save(fig, "soft_hard")

t = np.linspace(0, 3, 1000)
fig, (ax, ax_loss) = P.panels(2, figsize=(W, 1.35), ratios=(2.2, 1))
ax.plot(t, nb["oscillator"](t), "--", color=P.INK, label="exact")
ax.plot(t, ev(nb["u_osc"], t), lw=1.1, label="PINN")
P.label(ax, "$t$", title="damped oscillator", legend=dict(fontsize=6, ncol=2))
P.curves(ax_loss, None, nb["history_osc"], log="y", xlabel="iteration", title="loss")
save(fig, "oscillator")

fig, (ax, ax_z) = P.panels(2, figsize=(W, 1.4), ratios=(2.2, 1))
ax.plot(t, nb["oscillator"](t, 0.2), "--", color=P.INK, label="truth")
ax.plot(t, ev(nb["u_inv"], t), lw=1.1, label="PINN")
ax.plot(nb["t_obs"], nb["u_obs"], "o", color=P.ORANGE, ms=3, label="data")
P.label(ax, "$t$", title="physics + 20 noisy measurements", legend=dict(fontsize=6, ncol=3))
ax_z.plot(nb["zeta_history"], lw=1.1)
ax_z.axhline(0.2, ls="--", color=P.INK, lw=0.9)
P.label(ax_z, "iteration", title=r"estimate of $\zeta$")
save(fig, "inverse")
print(f"inverse oscillator: zeta = {nb['zeta_hat'].item():.4f}")

t_long, omega = nb["t_long"], nb["omega"]
fig, axes = P.panels(1, 2, figsize=(W, 1.75), sharex=True)
for ax, u, name in zip(axes, (nb["u_single"], nb["u_march"]), ("one network on $[0,10]$", "time marching: five windows")):
    ax.plot(t_long, np.cos(omega * t_long), "--", color=P.INK, lw=0.8)
    ax.plot(t_long, u, lw=1)
    P.label(ax, title=f"{name}: error {rel_l2(u, np.cos(omega * t_long)):.0e}", yticks=[-1, 0, 1])
for e in nb["edges"][1:-1]:
    axes[1].axvline(e, color=P.RULE, lw=0.8)
axes[1].set_xlabel("$t$")
save(fig, "long_horizon")
print(f"long horizon: one network {rel_l2(nb['u_single'], np.cos(omega * t_long)):.2e}, "
      f"time marching {rel_l2(nb['u_march'], np.cos(omega * t_long)):.2e}")

# ---------------------------------------------------------------------------------------
# 4. PINNs for PDEs: the three classical equations in 1D
# ---------------------------------------------------------------------------------------
xg, tg = nb["xg"], nb["tg"]
Xg, Tg = np.meshgrid(xg, tg)
heat_exact, wave_exact = nb["heat_exact"], nb["wave_exact"]

# Three equations, three characters, animated: the exact solutions for t from 0 to 1. The solutions at
# t = 0, 0.25 and 0.5 stay behind, lighter for earlier times; the still is t = 1.
xx = np.linspace(0, 1, 300)
clock_times = np.linspace(0, 1, 41)
fig, axes = P.panels(3, figsize=(W, 1.4), sharey=True)
axes[0].plot(xx, np.sin(np.pi * xx), color=P.BLUE)
P.label(axes[0], "$x$", "$u$", title="Poisson: equilibrium", xticks=[0, 1])
evolving = []
for ax, fn, title in ((axes[1], heat_exact, "heat: smoothing"), (axes[2], wave_exact, "wave: propagation")):
    trails = [ax.plot(xx, fn(xx, tj), color=P.BLUE, alpha=alpha)[0] for tj, alpha in zip((0, 0.25, 0.5), (0.25, 0.5, 0.75))]
    now, = ax.plot(xx, fn(xx, 1.0), color=P.BLUE)
    P.label(ax, "$x$", title=title, xticks=[0, 1], ylim=(-1.6, 1.6))
    evolving.append((fn, trails, now))
clock = axes[1].text(0.5, -0.75, "", ha="center", va="center", fontsize=7.5, color=P.INK)
axes[1].text(0.5, -1.3, "earlier $t$: lighter", ha="center", va="center", fontsize=6, color=P.NOTE)


def draw_pdes(k):
    tk = clock_times[k]
    clock.set_text(f"$t={tk:.2f}$")
    for fn, trails, now in evolving:
        now.set_ydata(fn(xx, tk))
        for trail, tj in zip(trails, (0, 0.25, 0.5)):
            trail.set_visible(tj < tk - 1e-9)          # a solution stays behind once its time has passed


save_animation(fig, "three_pdes", draw_pdes, len(clock_times), fps=10, poster=len(clock_times) - 1)

nb["seed"](0)                              # the collocation points of the heat equation, sampled again
x_r, t_r = torch.rand(1000, 1), torch.rand(1000, 1)
x_0, t_b = torch.rand(200, 1), torch.rand(200, 1)
x_b = torch.cat([torch.zeros(100, 1), torch.ones(100, 1)])
fig, ax = P.panels(figsize=(2.0, 1.95))
ax.plot(x_r, t_r, ".", ms=1.5, color=P.BLUE, label="interior: PDE")
ax.plot(x_0, 0 * x_0, ".", ms=4, color=P.ORANGE, clip_on=False, label="$t=0$: initial")
ax.plot(x_b, t_b, ".", ms=4, color=P.AQUA, clip_on=False, label="$x=0,1$: boundary")
P.label(ax, "$x$", "$t$", xlim=(0, 1), ylim=(0, 1), legend=False)
fig.legend(loc="upper center", ncol=1, fontsize=6, frameon=False, markerscale=2.5, bbox_to_anchor=(0.55, 1.02))
fig.set_layout_engine("none")
fig.subplots_adjust(left=0.2, right=0.95, bottom=0.18, top=0.68)
save(fig, "collocation")

x = np.linspace(0, 1, 1001)
exact = np.sin(np.pi * x)
fig, (ax_u, ax_err) = P.panels(1, 2, figsize=(2.2, 2.4), sharex=True)
ax_u.plot(x, exact, "--", color=P.INK, label="exact")
ax_u.plot(x, ev(nb["u_ps"], x), lw=1.1, label="PINN")
P.label(ax_u, title="solution", legend=dict(fontsize=6, loc="lower center"))
P.curves(ax_err, x, {"soft": np.abs(ev(nb["u_ps"], x) - exact) + 1e-16,
                     "hard": (np.abs(ev(nb["u_ph"], x) - exact) + 1e-16, P.ORANGE)},
         log="y", xlabel="$x$", title="pointwise error", ylim=(1e-10, 1e-4), legend=dict(fontsize=6, ncol=2, loc="upper center"))
save(fig, "poisson")

x = np.linspace(0, 1, 2001)
u2 = nb["u_two_scales"]
fig, axes = P.panels(3, figsize=(W, 1.45), ratios=(1.2, 1.2, 1))
for ax, u, name in ((axes[0], nb["u_plain"], "plain network"), (axes[1], nb["u_ff"], "Fourier features")):
    ax.plot(x, u2(x), "--", color=P.INK, lw=0.6)
    ax.plot(x, ev(u, x), lw=0.8)
    P.label(ax, "$x$", title=f"{name}: {rel_l2(ev(u, x), u2(x)):.0e}", ylim=(-1.6, 1.6))
P.curves(axes[2], None, {"plain": nb["history_plain"], "Fourier": (nb["history_ff"], P.ORANGE)}, log="y",
         xlabel="iteration", title="loss", legend=dict(fontsize=6))
save(fig, "spectral_bias")
print(f"spectral bias: plain {rel_l2(ev(nb['u_plain'], x), u2(x)):.2e}, Fourier {rel_l2(ev(nb['u_ff'], x), u2(x)):.2e}")

# Can a wrong solution get zero training loss?  The Poisson problem -u'' = pi^2 sin(pi x), u(0) = u(1) = 0,
# its solution u = sin(pi x), and the candidate u~ = u + 0.2 sin(8 pi x): it meets both boundary conditions,
# and its residual -u~'' - pi^2 sin(pi x) = 0.2 (8 pi)^2 sin(8 pi x) vanishes at the nine points x_j = j/8.
# Two formulas, no network.
xz = np.linspace(0, 1, 4001)
x_j, x_mid = np.arange(9) / 8, (np.arange(8) + 0.5) / 8
u_exact = lambda x: np.sin(np.pi * x)
u_wrong = lambda x: np.sin(np.pi * x) + 0.2 * np.sin(8 * np.pi * x)
r_wrong = lambda x: 0.2 * (8 * np.pi) ** 2 * np.sin(8 * np.pi * x)


def candidates(ax, legend):
    ax.plot(xz, u_exact(xz), "--", color=P.INK, lw=1, label="exact $u$")
    ax.plot(xz, u_wrong(xz), color=P.BLUE, lw=1.2, label=r"candidate $\tilde u$")
    ax.plot(x_j, u_wrong(x_j), "o", color=P.ORANGE, ms=4, zorder=5, label="training points $x_j=j/8$")
    P.label(ax, ylabel="$u$", ylim=(-0.3, 1.6), yticks=[0, 1], legend=legend)


fig, ax = P.panels(figsize=(W, 1.75))
candidates(ax, dict(fontsize=6.5, ncol=3, loc="upper center"))
ax.set_xlabel("$x$")
save(fig, "zero_loss")

fig, (ax_u, ax_r) = P.panels(1, 2, figsize=(W, 2.5), sharex=True)
candidates(ax_u, False)
ax_r.axhline(0, color=P.RULE, lw=0.8)
ax_r.plot(xz, r_wrong(xz), color=P.BLUE, lw=1.2)
ax_r.plot(x_j, r_wrong(x_j), "o", color=P.ORANGE, ms=4, zorder=5)
ax_r.plot(x_mid, r_wrong(x_mid), "o", color=P.INK, ms=3, zorder=5)
P.label(ax_r, "$x$", r"$\tilde r$", title=r"residual $\tilde r=-\tilde u''-\pi^2\sin(\pi x)=0.2\,(8\pi)^2\sin(8\pi x)$",
        yticks=[-100, 0, 100])
save(fig, "zero_loss_residual")
print(f"zero training loss: max |residual| at the nine points {np.abs(r_wrong(x_j)).max():.1e}, "
      f"halfway between {np.abs(r_wrong(x_mid)).min():.1f}; relative L2 error {rel_l2(u_wrong(xz), u_exact(xz)):.3f}")

for name, fn, times in (("heat_exact", heat_exact, (0, 0.1, 0.3, 1.0)), ("wave_exact", wave_exact, (0, 0.25, 0.5, 1.0))):
    fig, ax = P.panels(figsize=(2.1, 1.75))
    for j, tj in enumerate(times):
        ax.plot(xg, fn(xg, tj), color=P.CYCLE[j % 5], label=f"$t={tj}$")
    P.label(ax, "$x$", "$u$", legend=dict(fontsize=5.5, ncol=2, loc="upper right" if name == "heat_exact" else "upper center"),
            ylim=(-0.05, 1.5) if name == "heat_exact" else (-1.25, 2.3))
    save(fig, name)

fig, axes = P.panels(3, figsize=(W, 1.5))
field(axes[0], xg, tg, nb["heat_pinn"], "PINN $u(x,t)$")
field(axes[1], xg, tg, np.abs(nb["heat_pinn"] - heat_exact(Xg, Tg)), "error", cmap="Blues", signed=False)
for j, tj in enumerate((0, 0.1, 0.3, 1.0)):
    i = np.argmin(np.abs(tg - tj))
    axes[2].plot(xg, heat_exact(xg, tg[i]), "--", color=P.INK, lw=0.7)
    axes[2].plot(xg, nb["heat_pinn"][i], color=P.CYCLE[j], lw=1.1)
P.label(axes[2], "$x$", title="snapshots")
save(fig, "heat")

fig, axes = P.panels(3, figsize=(W, 1.5))
field(axes[0], xg, tg, wave_exact(Xg, Tg), "exact", cbar=False)
field(axes[1], xg, tg, nb["wave_soft"], f"soft: {results['wave, soft'][0]:.0e}", cbar=False)
field(axes[2], xg, tg, nb["wave_hard"], f"hard: {results['wave, hard'][0]:.0e}", cbar=False)
for ax in axes[1:]:
    ax.set_ylabel("")
save(fig, "wave")

fig, (ax, ax_a) = P.panels(2, figsize=(W, 1.6))
field(ax, xg, tg, ev(nb["u_inv_heat"], Xg.ravel(), Tg.ravel()).reshape(Xg.shape), "reconstruction, 50 sensors")
ax.plot(nb["x_d"], nb["t_d"], "o", color="white", mec=P.INK, ms=2.5, mew=0.6)
ax_a.semilogy(nb["alpha_history"], lw=1.1)
ax_a.axhline(0.1, ls="--", color=P.INK, lw=0.9)
P.label(ax_a, "iteration", title=r"estimate of $\alpha$")
save(fig, "inverse_heat")
print(f"inverse heat: alpha = {float(np.exp(nb['log_alpha'].item())):.4f}")

# Where would you put one temperature sensor?  A simplified experiment with a known initial profile:
# u = sin(pi x) exp(-alpha pi^2 t), alpha = 0.1, observed for t in [0, 2], and its sensitivity to alpha,
# |du/dalpha| = pi^2 t sin(pi x) exp(-alpha pi^2 t): zero at x = 0, 1 and at t = 0, largest at
# x = 1/2 and t = 1/(alpha pi^2).
alpha_s = 0.1
x_s, t_s = np.linspace(0, 1, 201), np.linspace(0, 2, 201)
X_s, T_s = np.meshgrid(x_s, t_s)
t_best = 1 / (alpha_s * np.pi ** 2)
for name, values, title, cmap in (
        ("sensor_field", np.sin(np.pi * X_s) * np.exp(-alpha_s * np.pi ** 2 * T_s), "$u(x,t)$", "Blues"),
        ("sensor_sensitivity", np.pi ** 2 * T_s * np.sin(np.pi * X_s) * np.exp(-alpha_s * np.pi ** 2 * T_s),
         r"$|\partial u/\partial\alpha|$", "Oranges")):
    fig, ax = P.panels(figsize=(2.3, 1.9))
    field(ax, x_s, t_s, values, title, cmap=cmap, signed=False)
    ax.set(xticks=[0, 0.5, 1], yticks=[0, 1, 2])
    if name == "sensor_sensitivity":
        ax.plot(0.5, t_best, "*", color=P.INK, ms=9)
    save(fig, name)
print(f"sensor: best x = 0.5, best t = 1/(alpha pi^2) = {t_best:.2f}, "
      f"largest |du/dalpha| = 1/(alpha e) = {1 / (alpha_s * np.e):.2f}")

# ---------------------------------------------------------------------------------------
# 5. More dimensions and finite elements
# ---------------------------------------------------------------------------------------
g = nb["g"]
fig, (ax_u, ax_err) = P.panels(2, figsize=(2.45, 1.25))
field(ax_u, g, g, nb["pinn_2d"], "PINN", ylabel="$y$")
field(ax_err, g, g, np.abs(nb["pinn_2d"] - nb["exact_2d"]), "error", cmap="Blues", signed=False, ylabel="")
for ax in (ax_u, ax_err):
    ax.set(aspect="equal", xticks=[0, 1], yticks=[0, 1])
save(fig, "poisson_2d")

pts, tri_L = nb["points_L"], nb["triangles_L"]
tri = mtri.Triangulation(pts[:, 0], pts[:, 1], tri_L)
fig, axes = P.panels(3, figsize=(W, 1.5))
axes[0].plot(nb["inside"][:, 0], nb["inside"][:, 1], ".", ms=0.6, color=P.BLUE)
axes[0].plot(nb["on_edges"][:, 0], nb["on_edges"][:, 1], ".", ms=1, color=P.ORANGE)
P.label(axes[0], title="PINN: points only", equal=True, xticks=[-1, 0, 1], yticks=[-1, 0, 1])
for ax, values, title in ((axes[1], nb["U_L"], "FEM reference"), (axes[2], np.abs(nb["pinn_L"] - nb["U_L"]), "|PINN $-$ FEM|")):
    im = ax.tripcolor(tri, values, cmap="Blues", shading="gouraud", rasterized=True)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    P.label(ax, title=title, equal=True, xticks=[-1, 0, 1], yticks=[-1, 0, 1])
save(fig, "lshape")

# The curse of dimensionality: a grid with 10 points per direction in d = 1, 2, 3.
s = np.linspace(0, 1, 10)
fig = plt.figure(figsize=(W, 1.45))
ax1, ax2 = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2)
ax3 = fig.add_subplot(1, 3, 3, projection="3d")
ax1.plot(s, 0 * s, "o", ms=2.5, color=P.BLUE)
ax1.axhline(0, color=P.RULE, lw=0.8, zorder=0)
P.label(ax1, title="$d=1$: $10$ points", xticks=[0, 1], yticks=[], ylim=(-1, 1), xlim=(-0.05, 1.05))
ax1.spines["left"].set_visible(False)
ax1.set_box_aspect(1)
X2, Y2 = np.meshgrid(s, s)
ax2.plot(X2.ravel(), Y2.ravel(), "o", ms=1.5, color=P.BLUE)
P.label(ax2, title="$d=2$: $10^2$ points", equal=True, xticks=[0, 1], yticks=[0, 1])
X3, Y3, Z3 = np.meshgrid(s, s, s)
ax3.scatter(X3.ravel(), Y3.ravel(), Z3.ravel(), s=0.8, color=P.BLUE, depthshade=True, lw=0)
ax3.set_title("$d=3$: $10^3$ points", y=0.98)
ax3.set_box_aspect((1, 1, 1))
ax3.set_axis_off()
ax3.view_init(elev=20, azim=-55)
save(fig, "curse")

x_fine = np.linspace(0, 1, 4001)
fig, (ax, ax_conv) = P.panels(2, figsize=(W, 1.55))
x6, U6 = nb["x6"], nb["U6"]
for j in range(1, 6):
    ax.plot(x6, U6[j] * (np.arange(7) == j), color=P.BLUE, alpha=0.35, lw=0.9)
ax.plot(x_fine, np.sin(np.pi * x_fine), "--", color=P.INK, lw=0.9, label="exact")
ax.plot(x6, U6, "o-", ms=3, label="FEM, 6 elements")
P.label(ax, "$x$", title="hats $\\times$ coefficients", legend=dict(fontsize=6, loc="lower center"), ylim=(-0.35, 1.15))
P.curves(ax_conv, nb["sizes"], {"FEM": nb["fem_errors"], "$h^2$": (np.array(nb["sizes"]) ** 2, {"color": P.GREY, "ls": "--"})},
         log="xy", xlabel="mesh size $h$", title="relative error", legend=dict(fontsize=6))
save(fig, "hats")

# One hat function on a triangle mesh: 1 at its node, 0 at all the others, linear on each triangle.
points, triangles = nb["mesh_square"](6)
node = np.argmin(np.hypot(points[:, 0] - 0.5, points[:, 1] - 0.5))
fig = plt.figure(figsize=(1.9, 1.65))
ax = fig.add_subplot(projection="3d")
for triangle in triangles:
    corners = points[np.r_[triangle, triangle[0]]]
    ax.plot(corners[:, 0], corners[:, 1], 0 * corners[:, 0], color=P.RULE, lw=0.4)
support = triangles[(triangles == node).any(axis=1)]
ax.plot_trisurf(points[:, 0], points[:, 1], (np.arange(len(points)) == node).astype(float), triangles=support,
                color=P.BLUE, alpha=0.8, edgecolor=P.BLUE, lw=0.3)
ax.set_box_aspect((1, 1, 0.55), zoom=1.45)
ax.set_axis_off()
ax.view_init(elev=28, azim=-60)
save(fig, "hat_2d")

points, triangles = nb["mesh_square"](12)
U = nb["fem_2d"](points, triangles, nb["f_2d"])
fig, (ax_mesh, ax_u) = P.panels(2, figsize=(2.6, 1.3))
ax_mesh.triplot(points[:, 0], points[:, 1], triangles, color=P.BLUE, lw=0.4)
P.label(ax_mesh, title=f"{len(triangles)} triangles", equal=True, xticks=[0, 1], yticks=[0, 1])
im = ax_u.tripcolor(points[:, 0], points[:, 1], triangles, U, cmap="RdBu_r", shading="gouraud", vmin=-1, vmax=1,
                    rasterized=True)
P.label(ax_u, title="FEM solution", equal=True, xticks=[0, 1], yticks=[0, 1])
save(fig, "fem_2d")

curve, runs = np.array(nb["pinn_curve"]), np.array(nb["fem_runs"])
fig, ax = P.panels(figsize=(2.45, 2.05))
ax.loglog(curve[:, 0], curve[:, 1])
ax.loglog(runs[:, 3], runs[:, 2], "o-", color=P.ORANGE, ms=3)
for m, n, error, seconds in nb["fem_runs"]:
    ax.annotate(f"{m}", (seconds, error), textcoords="offset points", xytext=(4, 2), fontsize=6, color=P.NOTE)
ax.text(0.97, 0.97, "PINN\ntraining", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=P.BLUE)
ax.text(0.03, 0.97, r"FEM, $m\times m$ mesh", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=P.ORANGE)
P.label(ax, "computing time [s]", "relative error", legend=False)
ax.set_ylim(top=0.5)                       # room for the two labels above the curves
save(fig, "tradeoff")

# ---------------------------------------------------------------------------------------
# The numbers on the slides
# ---------------------------------------------------------------------------------------
print("\nerrors and training times (notebook 13b, results):")
for name, (error, seconds) in results.items():
    print(f"  {name:22s} relative error {error:.2e}" + (f"   {seconds:.2f} s" if seconds is not None else ""))
pinn_error, pinn_time = results["Poisson 2D, PINN"]
fem_match = next(run for run in nb["fem_runs"] if run[2] <= pinn_error)
print(f"\nFEM runs (m, nodes, error, seconds): {[(m, n, f'{e:.1e}', f'{s:.4f}') for m, n, e, s in nb['fem_runs']]}")
print(f"FEM matches the PINN error {pinn_error:.1e} on the {fem_match[0]}x{fem_match[0]} mesh in {fem_match[3]:.3f} s: "
      f"{pinn_time / fem_match[3]:.0f} times faster than the PINN ({pinn_time:.0f} s)")
print(f"FEM 1D, 512 elements: relative error {nb['fem_errors'][-1]:.1e}")
