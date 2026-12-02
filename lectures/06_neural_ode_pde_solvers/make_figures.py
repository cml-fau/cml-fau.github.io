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
"""
import json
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

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*non-interactive.*")

OUT = pathlib.Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)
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
sigmoid = nb["sigmoid"]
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
target, bump_network = nb["target"], nb["bump_network"]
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
# 2. Approximating everything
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

# ---------------------------------------------------------------------------------------
# 3. PINNs for ODEs
# ---------------------------------------------------------------------------------------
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
# 4. The three classical PDEs in 1D
# ---------------------------------------------------------------------------------------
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

xg, tg = nb["xg"], nb["tg"]
Xg, Tg = np.meshgrid(xg, tg)
heat_exact, wave_exact = nb["heat_exact"], nb["wave_exact"]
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
