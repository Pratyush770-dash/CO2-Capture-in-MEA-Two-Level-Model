"""
film_study.py  -  the other calculations of the poster and the report
Pratyush Dash, Department of Chemical Engineering, KIIT, Bhubaneswar

The data, the film solver, the theory and the column are all taken from absorber.py.
  1. mesh check, graded cells against equal cells          fig5_mesh_check
  2. E for loadings from 0 to 0.45, film and theory        fig6_E_vs_loading
  3. local k_L along the film                              fig7_local_kL
  4. contours of CO2, reaction rate and free MEA           fig8_contours
  5. packed height against lean loading and L/G            fig9_lean_loading_LG

Run      python film_study.py        (takes one to two minutes)
Needs    numpy, scipy, matplotlib and absorber.py in the same folder
Output   results/   Figures 5 to 9, mesh_check.csv, loading_sweep.csv, height_sweeps.csv
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import absorber as ab

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#7a7a7a"
RUNS = ab.FLUENT_RUNS
C_STAR = ab.RHO_L * ab.Y_STAR / ab.M_CO2                       # kmol/m3
KL0 = ab.film_fv(0.0, RUNS["run0"]["mea_in"], RUNS["run0"]["prod_in"])
number = FuncFormatter(lambda x, pos: f"{x:g}")


# ------------------------------------------------------------------ 1. mesh check (Case A)
def mesh_check():
    a = RUNS["A"]
    film = lambda n_y, bias, n_x=750: ab.film_fv(ab.K2, a["mea_in"], a["prod_in"],
                                                 bias=bias, n_y=n_y, n_x=n_x)
    ref = film(400, 600.0, 3000)
    graded = [(n, (film(n, 600.0) / ref - 1) * 100) for n in (16, 20, 30, 40, 60, 80, 100, 140, 200)]
    equal = [(n, (film(n, 1.0) / ref - 1) * 100) for n in (50, 100, 200, 400, 800, 1600)]
    ab.write_csv("mesh_check.csv", "graded(1)_or_equal(0),cells_across_film,error_in_kLeff_pct",
                 [(1, *g) for g in graded] + [(0, *e) for e in equal])
    print("1. mesh check: 100 graded cells %.1f%%, 1600 equal cells %.1f%%"
          % (dict(graded)[100], dict(equal)[1600]))

    fig, (m, e) = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    faces = np.r_[0.0, np.cumsum(ab.symmetric_cells(100, 600.0, ab.FILM_DELTA))] * 1e6
    for y in faces:
        m.plot([0, 1], [y, y], color="k", lw=0.4)
    for x in np.arange(0, 1.001, 150 / 784):
        m.plot([x, x], [0, 200], color="k", lw=0.4)
    m.set_xlim(0, 1); m.set_ylim(0, 200)
    m.set_xlabel("Distance along the film (mm)"); m.set_ylabel("Height above the wall (\u00b5m)")
    ab.style(m, "(a) Cells in 1 mm of the film")
    m.grid(False)
    e.plot(*zip(*equal), "s--", color=ORANGE, lw=2, ms=6, label="equal cells")
    e.plot(*zip(*graded), "o-", color=BLUE, lw=2, ms=6, label="graded cells")
    e.set_xscale("log"); e.xaxis.set_major_formatter(number); e.set_ylim(-100, 8)
    e.set_xlabel("Cells across the film"); e.set_ylabel("Error in $k_{L,eff}$ (%)")
    e.legend(frameon=False, fontsize=9, loc="lower right")
    ab.style(e, "(b) Error, Case A")
    fig.tight_layout()
    ab.save(fig, "fig5_mesh_check")


# ------------------------------------------------------------------ 2. enhancement factor against loading
def loading_sweep():
    c_mea = ab.RHO_L * RUNS["A"]["mea_in"] / ab.M_MEA           # total MEA, kmol/m3
    rows = []
    for alpha in np.arange(0.0, 0.451, 0.05):
        mea = c_mea * (1 - 2 * alpha)
        k = ab.film_fv(ab.K2, RUNS["A"]["mea_in"] * (1 - 2 * alpha),
                       alpha * c_mea * ab.M_PROD / ab.RHO_L)
        Ha = np.sqrt(ab.D_CO2_L * ab.K2 * mea) / KL0
        rows.append((alpha, k / KL0, ab.decoursey_E(Ha, ab.e_infinity(mea, C_STAR)),
                     float(ab.danckwerts_E(Ha))))
    ab.write_csv("loading_sweep.csv", "alpha,E_film,E_DeCoursey,E_PFO", rows)
    al, E, dc, pfo = np.array(rows).T
    print("2. loading: PFO %.0f to %.0f%% high, DeCoursey %.0f to %.0f%%"
          % (min(pfo / E - 1) * 100, max(pfo / E - 1) * 100, max(dc / E - 1) * 100, min(dc / E - 1) * 100))

    fluent = ab.analyse_fluent()
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.axvspan(0.20, 0.35, color="#eeeeee", lw=0)
    ax.text(0.275, 292, "absorber", ha="center", fontsize=8.5, color=ab.TEXT2)
    ax.plot(al, pfo, "--", color=GREY, lw=1.8, label="PFO")
    ax.plot(al, dc, "-", color="k", lw=1.6, label="DeCoursey")
    ax.plot(al, E, "o", mfc="white", mec="k", ms=5.5, label="film, FV program")
    ax.plot([0.0], [fluent["A"]["E"]], "o", color=BLUE, ms=8, label="Fluent, Case A")
    ax.plot([0.2], [fluent["B"]["E"]], "o", color=ORANGE, ms=8, label="Fluent, Case B")
    ax.set_xlim(-0.015, 0.465); ax.set_ylim(0, 310)
    ax.set_xlabel(r"CO$_2$ loading of the liquid, $\alpha$"); ax.set_ylabel("Enhancement factor, E")
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelspacing=0.3)
    ab.style(ax, "(b) Effect of loading")
    fig.tight_layout()
    ab.save(fig, "fig6_E_vs_loading")


# ------------------------------------------------------------------ 3. and 4. local k_L and contours
def fields(key):
    """x at the end of each step, local k_L, and the CO2 and MEA fields of one run."""
    run, steps = RUNS[key], []
    ab.film_fv(ab.K2 if run["reacting"] else 0.0, run["mea_in"], run["prod_in"], history=steps)
    C, B, absorbed = (np.array(v) for v in zip(*steps))
    dx = ab.FILM_L / len(steps)
    k_local = np.diff(np.r_[0.0, absorbed]) / dx / C_STAR
    return dx * np.arange(1, len(steps) + 1), k_local, C, B


def local_kL(run):
    u_s, dx = ab.film_flow()["u_s"], ab.FILM_L / len(run["A"][0])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2))
    x, k = run["run0"][:2]
    xm = (x - dx / 2) * 1e3
    higbie = np.sqrt(ab.D_CO2_L * u_s / (np.pi * xm / 1e3))
    a.plot(xm, higbie * 1e5, "--", color=GREY, lw=2, label="Higbie")
    a.plot(xm, k * 1e5, "-", color=BLUE, lw=1.8, label="film, FV program")
    a.set_ylabel("Local $k_{L0}$ (10$^{-5}$ m/s)")
    ab.style(a, "(a) Without reaction")
    a.legend(frameon=False, fontsize=8.5)
    for key, col in (("A", BLUE), ("B", ORANGE)):
        k, mea = run[key][1], ab.RHO_L * RUNS[key]["mea_in"] / ab.M_MEA
        fast = np.sqrt(ab.D_CO2_L * ab.K2 * mea)
        b.plot(xm, k * 1e3, "-", color=col, lw=2)
        b.plot([0.5, 150], [fast * 1e3] * 2, "--", color=col, lw=1.3)
        b.plot(xm, ab.e_infinity(mea, C_STAR) * higbie * 1e3, ":", color=col, lw=1.6)
        b.text(0.6, fast * 1e3 * 0.89, f"Case {key}", fontsize=8.5, color=ab.TEXT, va="top")
        print("3. local k_L, Case %s: %.0f%% of the fast-reaction value at the end of the film"
              % (key, k[-1] / fast * 100))
    b.set_ylabel("Local $k_L$ (10$^{-3}$ m/s)")
    b.legend([Line2D([], [], color="k", ls=s) for s in ("-", "--", ":")],
             ["film, FV program", "fast-reaction limit", "instantaneous limit"],
             frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.0), labelspacing=0.25)
    ab.style(b, "(b) With reaction")
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.5, 150)
        ax.set_xlabel("Distance along the film (mm)")
        ax.xaxis.set_major_formatter(number); ax.yaxis.set_major_formatter(number)
        ax.yaxis.set_minor_formatter(NullFormatter())
    a.set_ylim(1.5, 30); a.set_yticks([2, 5, 10, 20])
    b.set_ylim(3.5, 25); b.set_yticks([4, 5, 7, 10, 20])
    fig.tight_layout()
    ab.save(fig, "fig7_local_kL")


def contours(run):
    """Colours run from blue (0) to red (1) as in the default map of Fluent."""
    colours = LinearSegmentedColormap.from_list("bcgyr", ["blue", "cyan", "lime", "yellow", "red"])
    h = ab.symmetric_cells(100, 600.0, ab.FILM_DELTA)
    depth = (ab.FILM_DELTA - np.r_[0.0, np.cumsum(h)]) * 1e6
    depth[-1] = 1e-3                                           # the surface itself, for the log axis
    B0 = {k: ab.RHO_L * RUNS[k]["mea_in"] / ab.M_MEA for k in ("A", "B")}
    panels = (("(a) CO$_2$, no reaction", run["run0"], lambda C, B: C / C_STAR),
              ("(b) Reaction rate, Case A", run["A"], lambda C, B: C * B / (C_STAR * B0["A"])),
              ("(c) CO$_2$, Case A", run["A"], lambda C, B: C / C_STAR),
              ("(d) CO$_2$, Case B", run["B"], lambda C, B: C / C_STAR),
              ("(e) Free MEA, Case A", run["A"], lambda C, B: B / B0["A"]),
              ("(f) Free MEA, Case B", run["B"], lambda C, B: B / B0["B"]))
    fig, axes = plt.subplots(3, 2, figsize=(8, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (title, (x, _, C, B), value) in zip(axes.flat, panels):
        im = ax.pcolormesh(np.r_[0.0, x[2::3]] * 1e3, depth, value(C, B)[2::3].T,
                           cmap=colours, vmin=0, vmax=1, rasterized=True)
        ax.set_yscale("log"); ax.set_ylim(150, 0.01); ax.set_yticks([0.01, 0.1, 1, 10, 100])
        ax.yaxis.set_major_formatter(number); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Distance along the film (mm)")
    fig.supylabel("Depth below the free surface (\u00b5m)", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02).set_label("Value / largest value")
    ab.save(fig, "fig8_contours")
    print("4. contours drawn; free MEA at the surface at the outlet: A %.0f%%, B %.0f%%"
          % tuple(run[k][3][-1, -1] / B0[k] * 100 for k in ("A", "B")))


# ------------------------------------------------------------------ 5. packed height, lean loading and L/G
def packed_height(case, r_cfd, alpha_lean=None, L=None):
    """Height for 90% capture and L/G with one input changed."""
    keep = ab.ALPHA_LEAN, ab.L_SOLUTION, ab.L_MEA
    try:
        ab.ALPHA_LEAN = keep[0] if alpha_lean is None else alpha_lean
        ab.L_SOLUTION = keep[1] if L is None else L
        ab.L_MEA = ab.X_MEA * ab.L_SOLUTION
        col = ab.Column().setup(case, r_cfd=r_cfd)
        return col.design_height_shooting(), col.on["L_over_G"]
    finally:
        ab.ALPHA_LEAN, ab.L_SOLUTION, ab.L_MEA = keep


def height_sweeps():
    r = ab.analyse_fluent()["r_cfd"]
    lean = [(a, packed_height("theory", r, alpha_lean=a)[0], packed_height("cfd", r, alpha_lean=a)[0])
            for a in (0.10, 0.15, 0.20, 0.25, 0.30)]
    ratio = []
    for L in (0.15, 0.18, 0.21, 0.24, 0.30):
        (zp, lg), (zc, _) = packed_height("theory", r, L=L), packed_height("cfd", r, L=L)
        ratio.append((lg, zp, zc))
    ab.write_csv("height_sweeps.csv", "lean_loading(0)_or_LG(1),value,Z90_PFO_m,Z90_verified_m",
                 [(0, *v) for v in lean] + [(1, *v) for v in ratio])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1))
    for ax, rows, xl, title in ((axes[0], lean, r"Lean loading, $\alpha_{lean}$", "(a) L/G = 5.3 kg/kg"),
                                (axes[1], ratio, "L/G (kg/kg)", r"(b) $\alpha_{lean}$ = 0.20")):
        x, zp, zc = np.array(rows).T
        ax.plot(x, zc, "o-", color=BLUE, lw=2, ms=6, label="CFD-verified")
        ax.plot(x, zp, "s--", color=ORANGE, lw=2, ms=5.5, label="PFO")
        for i in (0, -1):
            ax.annotate(f"\u2212{(1 - zp[i] / zc[i]) * 100:.0f}%", (x[i], zp[i]), xytext=(0, -14),
                        textcoords="offset points", ha="center", fontsize=8.5, color=ab.TEXT)
        ax.set_ylim(2.6, 6.1); ax.margins(x=0.09)
        ax.set_xlabel(xl); ax.set_ylabel("Height for 90% capture (m)")
        ax.legend(frameon=False, fontsize=9, loc="upper center")
        ab.style(ax, title)
        print("5. %s: PFO height short by %s %%" % (title, ", ".join(f"{(1 - p / c) * 100:.0f}" for p, c in zip(zp, zc))))
    fig.tight_layout()
    ab.save(fig, "fig9_lean_loading_LG")


def main():
    print("film_study.py started (takes one to two minutes) ...")
    os.makedirs(ab.OUTPUT_DIR, exist_ok=True)
    mesh_check()
    loading_sweep()
    run = {key: fields(key) for key in RUNS}
    local_kL(run)
    contours(run)
    height_sweeps()
    print("Figures 5 to 9 and three CSV files saved in", ab.OUTPUT_DIR)


if __name__ == "__main__":
    main()
