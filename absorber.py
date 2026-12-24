"""
absorber.py  -  CO2 absorption in 30 wt% aqueous MEA, two-level model
Pratyush Dash, Department of Chemical Engineering, KIIT, Bhubaneswar
Poster CHEMCON26-TPP-0159, CHEMCON 2026

Level 2  The results of the ANSYS Fluent runs (Section 2) are converted into k_L and E
         and compared with Higbie, Danckwerts (PFO) and DeCoursey. The same film is
         solved again by a finite-volume program (film_fv) as a check.
Level 1  Countercurrent packed absorber. The CO2 balance over the height is solved by
         the shooting method, with k_L, k_G and a_w from Onda (1968) and the CO2-MEA
         equilibrium from Xu (2011).

Run      python absorber.py          (takes about half a minute)
Needs    numpy, scipy, matplotlib
Input    fluent/fluent_outlet_profiles.csv   (only for Figure 2)
Output   results/
           results_summary.txt            every number in one place
           cfd_film_results.csv           k_L, E and Ha of the Fluent runs and theory
           column_profile_<case>.csv      gas CO2, loading, E and K_G*a over the height
           capture_vs_height.csv          capture against packed height
           column_summary.csv             K_G*a, height and capture for the three cases
           inlet_co2_sweep.csv            height for 12-15 % CO2
           fig1_column, fig2_cfd_profiles, fig3_E_vs_Ha, fig4_KGa_comparison (.png, .pdf)

The operating point is set in Section 1 and the Fluent results in Section 2. At the end the
results are compared with the reference run (Section 9). If an input has been changed, the
comparison is skipped and the changed inputs are listed.

Approximations: H, D and k2 are estimates for 30 wt% MEA at 40 C, the column is isothermal,
the reaction in the film is irreversible and pressure drop is neglected.
"""

import os
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.special import erf
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")                     # write files, never open windows
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "results")
PROFILE_FILE = "fluent_outlet_profiles.csv"

# =============================================================================
# 1. OPERATING POINT AND PROPERTIES  (Level 1)
# =============================================================================
R = 8.314                     # kJ/(kmol K) = kPa m3/(kmol K)
T = 313.15                    # K (40 C), isothermal
RT = R * T                    # 2603.5 kPa m3/kmol
G_ACC = 9.81                  # m/s2
M_CO2, M_N2, M_MEA, M_H2O = 44.01, 28.01, 61.08, 18.015
M_PROD = M_CO2 + 2 * M_MEA    # lumped product of CO2 + 2 MEA = 166.17 kg/kmol

# gas: flue gas (CO2 in N2) enters at the bottom
P_TOTAL = 101.325             # kPa
Y_CO2_IN = 0.13               # inlet CO2 mole fraction (abstract: 12-15 %)
G_IN = 0.03                   # total gas molar flux at the bottom, kmol/(m2 s)
CO2_SWEEP = (0.12, 0.13, 0.14, 0.15)

# liquid: 30 wt% MEA enters at the top
L_SOLUTION = 0.21             # solution molar flux, kmol/(m2 s)
W_MEA = 0.30                  # MEA mass fraction
C_MEA = 5.0                   # total MEA, kmol/m3 (30 wt%); same as the CFD
ALPHA_LEAN = 0.20             # lean loading, mol CO2/mol MEA (CFD Case B)

TARGET = 0.90                 # design capture fraction
Z_REF = 4.0                   # packed height for the fixed-height comparison, m
Z_SCAN = (0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)

# packing: 25 mm ceramic Raschig rings
A_T, D_P, SIGMA_C = 190.0, 0.025, 0.061      # m2/m3, m, N/m

# liquid properties (30 wt% MEA, 40 C, approximate)
RHO_L, MU_L, SIGMA_L = 1010.0, 2.0e-3, 0.060  # kg/m3, Pa s, N/m
D_CO2_L, D_MEA_L = 1.5e-9, 1.0e-9            # m2/s
H_CO2 = 4000.0                # physical Henry constant of CO2, kPa m3/kmol
K2 = 1.3e4                    # CO2 + MEA rate constant at 40 C, m3/(kmol s)

# gas properties
MU_G, D_CO2_G = 1.8e-5, 1.6e-5               # Pa s, m2/s

# CO2-MEA equilibrium, 40-160 C: Q. Xu, PhD dissertation, UT Austin (2011), Table 2-10
# ln P*[Pa] = a + b/T + c alpha + d alpha^2 + e alpha/T + f alpha^2/T
VLE_COEF = (38.6, -12379.0, 0.0, -16.0, 3556.0, 8702.0)

# =============================================================================
# 2. FLUENT RESULTS  (Level 2) - outlet mass-weighted averages, runs of 22 Dec 2026
# =============================================================================
FILM_L = 0.15                 # film length, m
FILM_DELTA = 0.2e-3           # film thickness, m
Y_STAR = 1.4e-4               # CO2 mass fraction fixed at the free surface
FLUENT_MDOT = 0.01334434      # outlet mass flow from Fluent, kg/s per m depth

FLUENT_RUNS = {
    "run0": dict(name="No reaction", reacting=False,
                 mea_in=0.181, prod_in=0.164,
                 y_co2_out=5.582452e-05, y_prod_out=0.164),
    "A":    dict(name="Case A, fresh MEA (alpha = 0)", reacting=True,
                 mea_in=0.302, prod_in=0.0,
                 y_co2_out=2.130348e-07, y_prod_out=0.0487702),
    "B":    dict(name="Case B, lean MEA (alpha = 0.20)", reacting=True,
                 mea_in=0.181, prod_in=0.164,
                 y_co2_out=3.010572e-07, y_prod_out=0.1997195),
}

# =============================================================================
# 3. MASS TRANSFER WITH REACTION: penetration theory
# =============================================================================
def higbie_kL(D, t):
    """Physical penetration coefficient for contact time t."""
    return 2.0 * np.sqrt(D / (np.pi * t))


def danckwerts_E(Ha):
    """Penetration theory, pseudo-first-order reaction (no MEA depletion)."""
    Ha = np.asarray(Ha, dtype=float)
    return ((Ha + np.pi / (8 * Ha)) * erf(2 * Ha / np.sqrt(np.pi))
            + 0.5 * np.exp(-4 * Ha ** 2 / np.pi))


def e_infinity(mea, c_i):
    """Instantaneous-reaction limit (penetration form), 2 MEA per CO2."""
    return (np.sqrt(D_CO2_L / D_MEA_L)
            + np.sqrt(D_MEA_L / D_CO2_L) * mea / (2.0 * c_i))


def decoursey_E(Ha, E_inf):
    """DeCoursey (1974): second-order irreversible reaction with MEA depletion."""
    a = E_inf - 1.0
    return -Ha ** 2 / (2 * a) + np.sqrt(Ha ** 4 / (4 * a ** 2) + E_inf * Ha ** 2 / a + 1.0)


# =============================================================================
# 4. LEVEL 2: FILM CFD POST-PROCESSING AND INDEPENDENT CHECK
# =============================================================================
def film_flow():
    """Nusselt film: surface velocity, mean velocity, Re, contact time."""
    u_s = RHO_L * G_ACC * FILM_DELTA ** 2 / (2 * MU_L)
    u_mean = 2.0 / 3.0 * u_s
    gamma = RHO_L * u_mean * FILM_DELTA
    return dict(u_s=u_s, u_mean=u_mean, gamma=gamma, Re=4 * gamma / MU_L,
                t=FILM_L / u_s)


def analyse_fluent():
    """k_L from the CO2 absorbed (free CO2 + CO2 bound in product) at the outlet."""
    flow = film_flow()
    c_star = RHO_L * Y_STAR / M_CO2                       # kmol/m3
    res = {"flow": flow, "c_star": c_star}
    for key, run in FLUENT_RUNS.items():
        dY = run["y_co2_out"] + (M_CO2 / M_PROD) * (run["y_prod_out"] - run["prod_in"])
        flux = FLUENT_MDOT * dY / M_CO2 / FILM_L           # kmol/(m2 s)
        res[key] = dict(run, flux=flux, kL=flux / c_star,
                        mea=RHO_L * run["mea_in"] / M_MEA)
    kL0 = res["run0"]["kL"]
    res["run0"]["kL_higbie"] = higbie_kL(D_CO2_L, flow["t"])
    for key in ("A", "B"):
        r = res[key]
        r["kL_fast"] = np.sqrt(D_CO2_L * K2 * r["mea"])    # sqrt(D k1)
        r["Ha"] = r["kL_fast"] / kL0
        r["E"] = r["kL"] / kL0
        r["E_inf"] = e_infinity(r["mea"], c_star)
        r["E_danckwerts"] = float(danckwerts_E(r["Ha"]))
        r["E_decoursey"] = decoursey_E(r["Ha"], r["E_inf"])
        r["ratio"] = r["E"] / r["E_decoursey"]
    res["r_cfd"] = 0.5 * (res["A"]["ratio"] + res["B"]["ratio"])
    return res


def symmetric_cells(n, bias, delta):
    """Two-sided geometric grading, as the Fluent mesh (bias = largest/smallest)."""
    half = n // 2
    w = (bias ** (1.0 / (half - 1))) ** np.arange(half)
    w = w / w.sum() * (delta / 2)
    return np.concatenate([w, w[::-1]])


def film_fv(k2, mea_in, prod_in, bias=600.0, n_y=100, n_x=750, history=None):
    """Independent finite-volume solution of the reacting film (marching in x).
    u dC/dx = D d2C/dy2 - k2 C B ;  u dB/dx = D_B d2B/dy2 - 2 k2 C B ;
    u dP/dx = D_P d2P/dy2 + k2 C B.  C = C* at the free surface, no flux elsewhere.
    If a list is given as history, (C, B, CO2 absorbed so far) is added to it at every step."""
    flow = film_flow()
    h = symmetric_cells(n_y, bias, FILM_DELTA)            # wall ... free surface
    yc = np.cumsum(h) - 0.5 * h
    eta = yc / FILM_DELTA
    u = flow["u_s"] * (2 * eta - eta ** 2)
    dx = FILM_L / n_x
    c_star = RHO_L * Y_STAR / M_CO2
    g_face = 1.0 / (0.5 * (h[:-1] + h[1:]))                # 1/distance between centres

    def banded(D, dirichlet_top):
        diag = np.zeros(n_y)
        diag[:-1] += D * g_face
        diag[1:] += D * g_face
        top = D / (0.5 * h[-1]) if dirichlet_top else 0.0
        diag[-1] += top
        off = -D * g_face
        return diag, off, top

    dC, oC, topC = banded(D_CO2_L, True)
    dB, oB, _ = banded(D_MEA_L, False)
    dP, oP, _ = banded(D_MEA_L, False)
    acc = u * h / dx

    def solve(diag, off, rhs):
        ab = np.zeros((3, n_y))
        ab[0, 1:], ab[1], ab[2, :-1] = off, diag, off
        return solve_banded((1, 1), ab, rhs)

    C = np.zeros(n_y)
    B = np.full(n_y, RHO_L * mea_in / M_MEA)
    P0 = RHO_L * prod_in / M_PROD
    P = np.full(n_y, P0)
    for _ in range(n_x):
        Cn, Bn, Pn = C.copy(), B.copy(), P.copy()
        for _ in range(6):                                 # Picard coupling C <-> B
            rhs = acc * Cn
            rhs[-1] += topC * c_star
            C = solve(acc + dC + k2 * B * h, oC, rhs)
            B = solve(acc + dB + 2 * k2 * C * h, oB, acc * Bn)
        P = solve(acc + dP, oP, acc * Pn + k2 * C * B * h)
        if history is not None:
            history.append((C.copy(), B.copy(), np.sum(u * h * (C + P - P0))))
    absorbed = np.sum(u * h * (C + P - P0))                 # kmol/s per m depth
    return absorbed / FILM_L / c_star


def check_fluent(cfd):
    """Same equations, own solver: Fluent check plus a mesh-halving check."""
    out = {}
    for key, run in FLUENT_RUNS.items():
        out[key] = film_fv(K2 if run["reacting"] else 0.0, run["mea_in"], run["prod_in"])
    out["A_fine"] = film_fv(K2, FLUENT_RUNS["A"]["mea_in"], FLUENT_RUNS["A"]["prod_in"],
                            bias=1200.0)
    out["mesh_change"] = out["A_fine"] / out["A"] - 1.0
    return out


# =============================================================================
# 5. LEVEL 1: ONDA, VLE AND THE COLUMN
# =============================================================================
X_MEA = (W_MEA / M_MEA) / (W_MEA / M_MEA + (1 - W_MEA) / M_H2O)   # 0.112
M_L = 1.0 / (W_MEA / M_MEA + (1 - W_MEA) / M_H2O)               # 22.85 kg/kmol
L_MEA = X_MEA * L_SOLUTION                                       # kmol MEA/(m2 s)


def onda(y_in):
    """Onda et al. (1968): wetted area a_w, liquid k_L and gas k_G (inlet flows)."""
    L_mass = L_SOLUTION * M_L
    M_G = y_in * M_CO2 + (1 - y_in) * M_N2
    rho_G = P_TOTAL * M_G / RT
    G_mass = G_IN * M_G
    term = (-1.45 * (SIGMA_C / SIGMA_L) ** 0.75
            * (L_mass / (A_T * MU_L)) ** 0.1
            * (L_mass ** 2 * A_T / (RHO_L ** 2 * G_ACC)) ** -0.05
            * (L_mass ** 2 / (RHO_L * SIGMA_L * A_T)) ** 0.2)
    a_w = A_T * (1 - np.exp(term))
    k_L = (0.0051 * (L_mass / (a_w * MU_L)) ** (2.0 / 3.0)
           * (MU_L / (RHO_L * D_CO2_L)) ** -0.5
           * (A_T * D_P) ** 0.4
           * (MU_L * G_ACC / RHO_L) ** (1.0 / 3.0))
    k_G_RT = (5.23 * (G_mass / (A_T * MU_G)) ** 0.7
              * (MU_G / (rho_G * D_CO2_G)) ** (1.0 / 3.0)
              * (A_T * D_P) ** -2.0 * D_CO2_G * A_T)       # m/s
    return dict(a_w=a_w, k_L=k_L, k_G=k_G_RT / RT, rho_G=rho_G,
                u_G=G_IN * RT / P_TOTAL, L_over_G=L_mass / G_mass)


def flooding_estimate(packing_factor=525.0):
    """Fraction of the flooding gas velocity (generalized pressure-drop correlation,
    curve fit; packing factor in 1/m for 25 mm ceramic Raschig rings). An estimate:
    to be confirmed on the GPDC chart of a mass-transfer textbook."""
    on = onda(Y_CO2_IN)
    x = np.log(on["L_over_G"] * np.sqrt(on["rho_G"] / RHO_L))
    y_flood = np.exp(-3.7121 - 1.0371 * x - 0.1501 * x ** 2 - 0.007544 * x ** 3)
    u_flood = np.sqrt(y_flood * G_ACC / (packing_factor * on["rho_G"] / 1000.0
                                         * 0.96 * (MU_L * 1e3) ** 0.19))
    return on["u_G"] / u_flood


def sensitivity(r_cfd):
    """Height with depletion and PFO error when one input is changed at a time."""
    global onda, K2, H_CO2, D_CO2_L
    keep = (onda, K2, H_CO2, D_CO2_L)

    def one(label):
        z_pfo = Column().setup("theory").design_height_integral()
        z_dep = Column().setup("cfd", r_cfd=r_cfd).design_height_integral()
        return label, z_dep, 1 - z_pfo / z_dep

    def scaled(**factors):
        def f(y_in):
            d = keep[0](y_in)
            for k, v in factors.items():
                d[k] = d[k] * v
            return d
        return f

    rows = [one("base")]
    try:
        for k in ("a_w", "k_L", "k_G"):
            for f in (0.8, 1.2):
                onda = scaled(**{k: f}); rows.append(one(f"{k} x {f}"))
        onda = keep[0]
        for f in (0.7, 1.3):
            K2 = keep[1] * f; rows.append(one(f"k2 x {f}"))
        K2 = keep[1]
        for f in (0.8, 1.2):
            H_CO2 = keep[2] * f; rows.append(one(f"H x {f}"))
        H_CO2 = keep[2]
        for f in (0.8, 1.2):
            D_CO2_L = keep[3] * f; rows.append(one(f"D_CO2 x {f}"))
    finally:
        onda, K2, H_CO2, D_CO2_L = keep
    return rows


# measured liquid-film coefficient k_g' for 7 m (30 wt%) MEA at 40 C, wetted-wall
# column: Dugas & Rochelle, Energy Procedia 1 (2009) 1163.  loading: mol/(s m2 Pa)
WWC_DATA = ((0.252, 3.34e-6), (0.351, 1.40e-6), (0.432, 7.66e-7))


def kg_prime_model(alpha):
    """Fast-reaction (PFO) k_g' = sqrt(D k2 [MEA]free) / H, mol/(s m2 Pa)."""
    return np.sqrt(D_CO2_L * K2 * C_MEA * (1 - 2 * alpha)) / H_CO2


def p_star(alpha):
    """Equilibrium CO2 partial pressure over the loaded solvent [kPa]."""
    alpha = np.clip(alpha, 1e-6, 0.499)
    a, b, c, d, e, f = VLE_COEF
    return np.exp(a + b / T + c * alpha + d * alpha ** 2 + e * alpha / T
                  + f * alpha ** 2 / T) / 1000.0            # Pa -> kPa


CASES = {
    "onda":   "Onda correlation, physical absorption (E = 1)",
    "theory": "Onda + fast-reaction theory (E = Ha, no MEA depletion)",
    "cfd":    "Onda + CFD-verified enhancement (with MEA depletion)",
}


class Column:
    """Countercurrent packed absorber; z = 0 at the bottom (gas inlet).
    Inert gas flux is constant, so the gas flow shrinks as CO2 is absorbed.
    Create one with  Column().setup(case, y_in, r_cfd)."""

    def setup(self, case, y_in=Y_CO2_IN, r_cfd=1.0):
        self.case, self.y_in, self.r_cfd = case, y_in, r_cfd
        self.on = onda(y_in)
        self.G_I = (1 - y_in) * G_IN
        self.G_CO2_in = y_in * G_IN
        self.L_CO2_top = ALPHA_LEAN * L_MEA
        return self

    def p_co2(self, G_CO2):
        return G_CO2 / (self.G_I + G_CO2) * P_TOTAL

    def loading(self, G_CO2, G_out):
        return np.clip((self.L_CO2_top + G_CO2 - G_out) / L_MEA, 1e-6, 0.499)

    def enhancement(self, alpha, P):
        """Local E for this case; P = gas CO2 partial pressure (kPa)."""
        if self.case == "onda":
            return 1.0
        kL, kG = self.on["k_L"], self.on["k_G"]
        mea = C_MEA * max(1 - 2 * alpha, 1e-6)
        Ha = np.sqrt(D_CO2_L * K2 * mea) / kL
        E_pfo = float(danckwerts_E(Ha))
        if self.case == "theory":
            return E_pfo
        c_eq = p_star(alpha) / H_CO2
        E = E_pfo
        for _ in range(50):                    # interface CO2 depends on E itself
            c_i = (kG * P + E * kL * c_eq) / (kG * H_CO2 + E * kL)
            E_new = min(self.r_cfd * decoursey_E(Ha, e_infinity(mea, max(c_i, 1e-12))), E_pfo)
            if abs(E_new - E) < 1e-9 * E:
                break
            E = E_new
        return E_new

    def KGa(self, alpha, P):
        E = self.enhancement(alpha, P)
        return self.on["a_w"] / (1 / self.on["k_G"] + H_CO2 / (E * self.on["k_L"]))

    def flux(self, G_CO2, G_out):
        alpha = self.loading(G_CO2, G_out)
        P = self.p_co2(G_CO2)
        return self.KGa(alpha, P) * (P - p_star(alpha))

    # --- rating problem (BVP by shooting): capture for a given height ---------
    def integrate(self, G_out, Z):
        rhs = lambda z, y: [-max(self.flux(y[0], G_out), 0.0)]
        return solve_ivp(rhs, [0, Z], [self.G_CO2_in], dense_output=True,
                         rtol=1e-8, atol=1e-12, max_step=Z / 200)

    def solve(self, Z):
        resid = lambda G_out: self.integrate(G_out, Z).y[0, -1] - G_out
        lo, hi = 1e-10, self.G_CO2_in * 0.99999
        G_out = brentq(resid, lo, hi, xtol=1e-14)
        return self.integrate(G_out, Z), G_out

    def capture(self, Z):
        return 1 - self.solve(Z)[1] / self.G_CO2_in

    def design_height_shooting(self, target=TARGET, z_max=60.0):
        if self.capture(z_max) < target:
            return None
        return brentq(lambda Z: self.capture(Z) - target, 0.1, z_max, xtol=1e-4)

    # --- design problem by direct integration (cross-check, any height) -------
    def design_height_integral(self, target=TARGET):
        G_out = (1 - target) * self.G_CO2_in
        f = lambda G: 1.0 / self.flux(G, G_out)
        Gs = np.linspace(G_out, self.G_CO2_in, 9)
        if min(self.flux(G, G_out) for G in Gs) <= 0:
            return None                        # equilibrium pinch
        return sum(quad(f, a, b, limit=200)[0] for a, b in zip(Gs[:-1], Gs[1:]))

    def profile(self, Z, n=200):
        sol, G_out = self.solve(Z)
        z = np.linspace(0, Z, n)
        G = sol.sol(z)[0]
        alpha = self.loading(G, G_out)
        P = self.p_co2(G)
        E = np.array([self.enhancement(a, p) for a, p in zip(alpha, P)])
        KGa = np.array([self.KGa(a, p) for a, p in zip(alpha, P)])
        return dict(z=z, y=G / (self.G_I + G), alpha=alpha, P=P, E=E, KGa=KGa,
                    capture=1 - G_out / self.G_CO2_in)


# =============================================================================
# 6. FIGURES
# =============================================================================
COL = {"cfd": "#257de0", "theory": "#f47230", "onda": "#00b894",
       "A": "#257de0", "B": "#f47230", "run0": "#00b894"}
LS = {"cfd": "-", "theory": "--", "onda": ":", "A": "-", "B": "--", "run0": ":"}
SHORT = {"cfd": "CFD-verified", "theory": "PFO", "onda": "No reaction"}
LEGEND = {"cfd": "CFD-verified, with MEA depletion",
          "theory": "PFO, no MEA depletion",
          "onda": "No reaction (E = 1)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelsize": 10})


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b5b5")
    ax.tick_params(colors=TEXT2, labelsize=9)


def save(fig, name):
    for ext in ("png", "pdf"):
        path = os.path.join(OUTPUT_DIR, f"{name}.{ext}")
        try:
            fig.savefig(path, dpi=400)
        except PermissionError:
            print(f"  ! could not write {path} (open in another program?)")
    plt.close(fig)


def sci(x, digits=1):
    m, e = f"{x:.{digits}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def fig_column(prof, cap, design):
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.1))
    (a, b), (c, d) = axes
    for case in ("cfd", "theory"):
        p = prof[case]
        kw = dict(color=COL[case], ls=LS[case], lw=2, label=LEGEND[case])
        a.plot(p["y"] * 100, p["z"], **kw)
        b.plot(p["alpha"], p["z"], **kw)
        c.plot(p["KGa"] * 1e4, p["z"], **kw)
    for ax, xl, t in ((a, "Gas-phase CO$_2$ mole fraction (%)", "(a) CO$_2$ in the gas"),
                      (b, r"Liquid loading, $\alpha$ (mol CO$_2$/mol MEA)", "(b) Loading of the solvent"),
                      (c, r"Local $K_Ga$ ($10^{-4}$ kmol m$^{-3}$ s$^{-1}$ kPa$^{-1}$)", "(c) Mass-transfer coefficient")):
        ax.set_xlabel(xl)
        ax.set_ylabel("Height above gas inlet, z (m)")
        style(ax, t)
    c.set_xlim(left=0)
    onda_kga = prof["onda_KGa"]
    c.text(0.03, 0.95, f"No reaction: ${sci(onda_kga)}$ (off scale)",
           transform=c.transAxes, fontsize=8.5, color=TEXT2, va="top")
    b.xaxis.set_major_locator(plt.MaxNLocator(4))
    for case in ("cfd", "theory", "onda"):
        d.plot(cap["Z"], cap[case] * 100, color=COL[case], ls=LS[case], lw=2, marker="o",
               ms=5, mec="white", mew=1.2, label=LEGEND[case])
    for case, above in (("theory", True), ("cfd", False)):
        Z = design[case]
        d.plot([Z], [TARGET * 100], "*", ms=12, color=COL[case], mec="white", mew=0.8, zorder=5)
        d.annotate(f"{SHORT[case]}: {Z:.2f} m", (Z, TARGET * 100),
                   xytext=(-8, 9) if above else (8, -15), textcoords="offset points",
                   ha="right" if above else "left", fontsize=8.5, color=TEXT)
    d.axhline(TARGET * 100, color="#9a9a9a", lw=1)
    d.text(0.15, TARGET * 100 - 2, f"{TARGET * 100:.0f}% target", ha="left", va="top",
           fontsize=8.5, color=TEXT2)
    d.set_xlim(0, 10); d.set_ylim(0, 105)
    d.set_xlabel("Packed height, Z (m)"); d.set_ylabel("CO$_2$ capture (%)")
    style(d, "(d) Capture vs column height")
    h, l = d.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, frameon=False,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save(fig, "fig1_column")


def find_profile_file():
    """fluent_outlet_profiles.csv: in the folder fluent/ or next to this script."""
    for folder in (os.path.join(HERE, "fluent"), HERE):
        path = os.path.join(folder, PROFILE_FILE)
        if os.path.exists(path):
            return path
    return None


def fig_cfd_profiles():
    path = find_profile_file()
    if path is None:
        print(f"  ! {PROFILE_FILE} not found in fluent/: Figure 2 skipped")
        return False
    d = np.genfromtxt(path, delimiter=",", names=True)
    depth = d["depth_below_surface_um"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    m = depth > 0
    for col, key, lab in (("co2_caseA", "A", "Case A, fresh MEA"),
                          ("co2_caseB", "B", r"Case B, lean ($\alpha$ = 0.20)")):
        a.plot(depth[m], d[col][m] / Y_STAR, color=COL[key], ls=LS[key], lw=2, label=lab)
    a.set_xscale("log"); a.set_xlim(0.02, 200); a.set_ylim(0, 1.05)
    a.axvspan(0.02, 0.3, color="#f2f2f2", zorder=0)
    a.text(0.025, 0.06, "reaction\nlayer", fontsize=8.5, color=TEXT2)
    a.set_xlabel("Depth below free surface (\u00b5m)"); a.set_ylabel("CO$_2$ / interface value")
    style(a, "(a) Dissolved CO$_2$ at the outlet")
    a.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="center left",
             bbox_to_anchor=(0.36, 0.45))
    for col, key, y0, lab, ty in (("mea_caseA", "A", FLUENT_RUNS["A"]["mea_in"], "Case A", 0.30),
                                  ("mea_caseB", "B", FLUENT_RUNS["B"]["mea_in"], "Case B", 0.22)):
        b.plot(depth, d[col] / y0, color=COL[key], ls=LS[key], lw=2)
        b.text(55, ty, f"{lab}: {d[col][0] / y0 * 100:.0f}% of inlet MEA left at the surface",
               fontsize=8.5, color=TEXT)
    b.set_xlim(0, 120); b.set_ylim(0, 1.05)
    b.set_xlabel("Depth below free surface (\u00b5m)"); b.set_ylabel("Free MEA / inlet value")
    style(b, "(b) MEA depletion at the outlet")
    fig.tight_layout()
    save(fig, "fig2_cfd_profiles")
    return True


def fig_E_vs_Ha(cfd):
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    Ha = np.logspace(0, 3, 300)
    ax.plot(Ha, danckwerts_E(Ha), color="#9a9a9a", lw=1.5, label="PFO limit, no MEA depletion")
    for key in ("A", "B"):
        r = cfd[key]
        ax.plot(Ha, decoursey_E(Ha, r["E_inf"]), color=COL[key], ls=LS[key], lw=2,
                label=f"DeCoursey, Case {key} (E$_\\infty$ = {r['E_inf']:.0f})")
        ax.plot([r["Ha"]], [r["E"]], "o", ms=10, color=COL[key], mec="white", mew=1.8)
        ax.annotate(f"Fluent {key}: E = {r['E']:.0f}\n(DeCoursey {r['E_decoursey']:.0f})",
                    (r["Ha"], r["E"]), xytext=(-14, 9) if key == "A" else (-21, -38),
                    textcoords="offset points", ha="right" if key == "A" else "left",
                    fontsize=8.5, color=TEXT)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(1, 1000)
    ax.set_xlabel("Hatta number, Ha"); ax.set_ylabel("Enhancement factor, E")
    style(ax, "(a) Fluent vs theory")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    save(fig, "fig3_E_vs_Ha")


def fig_kga(summary, sweep):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    order = ("onda", "theory", "cfd")
    vals = [summary[c]["KGa_mean"] * 1e4 for c in order]
    a.barh(range(3), vals, color=[COL[c] for c in order], height=0.55)
    a.set_yticks(range(3))
    a.set_yticklabels([SHORT[c] for c in order])
    ratio = summary["cfd"]["KGa_mean"] / summary["onda"]["KGa_mean"]
    for i, (c, v) in enumerate(zip(order, vals)):
        txt = f"${sci(summary[c]['KGa_mean'])}$"
        if c == "onda":
            txt += f"  ({ratio:.0f}x lower than CFD-verified)"
        a.text(v + 0.03, i, txt, va="center", fontsize=8.5, color=TEXT)
    a.set_xlim(0, max(vals) * 1.35)
    a.set_xlabel(r"Column-average $K_Ga$ ($10^{-4}$ kmol m$^{-3}$ s$^{-1}$ kPa$^{-1}$)")
    style(a, r"(a) $K_Ga$ in the absorber")
    a.grid(axis="y", visible=False)
    ys = np.array(sweep["y_in"]) * 100
    for case in ("cfd", "theory"):
        b.plot(ys, sweep[case], color=COL[case], ls=LS[case], lw=2, marker="o", ms=7,
               mec="white", mew=1.5, label=SHORT[case])
        for x, v, ha in ((ys[0], sweep[case][0], "left"), (ys[-1], sweep[case][-1], "right")):
            b.annotate(f"{v:.2f} m", (x, v), xytext=(0, 9 if case == "cfd" else -15),
                       textcoords="offset points", ha=ha, fontsize=8.5, color=TEXT)
    lo = min(sweep["onda"]); hi = max(sweep["onda"])
    b.text(0.02, 0.97, f"No reaction: {lo:.0f}-{hi:.0f} m (off scale)",
           transform=b.transAxes, fontsize=8.5, color=TEXT2, va="top")
    b.set_xticks(ys)
    b.set_ylim(0, max(sweep["cfd"]) * 1.3)
    b.set_xlim(ys[0] - 0.3, ys[-1] + 0.3)
    b.set_xlabel("Inlet CO$_2$ (mol %)"); b.set_ylabel(f"Packed height for {TARGET * 100:.0f}% capture (m)")
    style(b, "(b) Design height across flue-gas CO$_2$")
    b.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower center")
    fig.tight_layout()
    save(fig, "fig4_KGa_comparison")


# =============================================================================
# 7. RESULTS FILES
# =============================================================================
def write_csv(name, header, rows):
    path = os.path.join(OUTPUT_DIR, name)
    try:
        np.savetxt(path, np.array(rows, dtype=float), delimiter=",", header=header,
                   comments="", fmt="%.6e")
    except PermissionError:
        print(f"  ! could not write {path} (close it in Excel and run again)")


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    lines = []
    out = lambda s="": (print(s), lines.append(s))

    # ---------------- Level 2: film CFD ----------------
    cfd = analyse_fluent()
    fv = check_fluent(cfd)
    fl = cfd["flow"]
    out("LEVEL 2  REACTING FILM (ANSYS Fluent)")
    out(f"  film {FILM_L * 1e3:.0f} mm x {FILM_DELTA * 1e3:.1f} mm, Re = {fl['Re']:.1f}, "
        f"surface velocity {fl['u_s']:.4f} m/s, contact time {fl['t']:.2f} s")
    out(f"  interface CO2: mass fraction {Y_STAR:.1e} = {cfd['c_star']:.3e} kmol/m3")
    r0 = cfd["run0"]
    out(f"  no reaction: k_L0 = {r0['kL']:.3e} m/s   Higbie {r0['kL_higbie']:.3e} "
        f"({(r0['kL'] / r0['kL_higbie'] - 1) * 100:+.1f}%)   independent FV {fv['run0']:.3e} "
        f"({(r0['kL'] / fv['run0'] - 1) * 100:+.1f}%)")
    rows = [[0, r0["kL"], r0["kL_higbie"], fv["run0"], 1, 0, 1, 1, 1]]
    for i, key in enumerate(("A", "B"), start=1):
        r = cfd[key]
        out(f"  {r['name']}: k_L,eff = {r['kL']:.3e} m/s, E = {r['E']:.1f}, Ha = {r['Ha']:.1f}")
        out(f"      DeCoursey E = {r['E_decoursey']:.1f} (E_inf {r['E_inf']:.0f}), "
            f"CFD/DeCoursey = {r['ratio']:.3f};  Danckwerts (no depletion) E = {r['E_danckwerts']:.1f}")
        out(f"      sqrt(D k2 [MEA]) = {r['kL_fast']:.3e} m/s;  independent FV {fv[key]:.3e} "
            f"({(r['kL'] / fv[key] - 1) * 100:+.1f}%)")
        rows.append([i, r["kL"], r["kL_fast"], fv[key], r["E"], r["Ha"], r["E_decoursey"],
                     r["E_danckwerts"], r["E_inf"]])
    out(f"  mesh check (first cell halved, independent FV): {fv['mesh_change'] * 100:+.2f}% in k_L,eff")
    out(f"  CFD/DeCoursey ratio carried into the absorber: r_CFD = {cfd['r_cfd']:.3f}")
    write_csv("cfd_film_results.csv",
              "run(0=no_reaction;1=A;2=B),kL_CFD_m_s,kL_theory_m_s,kL_independent_FV_m_s,E_CFD,Ha,"
              "E_DeCoursey,E_Danckwerts,E_inf", rows)

    # ---------------- Level 1: absorber ----------------
    cols = {c: Column().setup(c, r_cfd=cfd["r_cfd"]) for c in CASES}
    on = cols["cfd"].on
    out()
    out("LEVEL 1  PACKED ABSORBER (Python, shooting BVP)")
    out(f"  gas {Y_CO2_IN * 100:.0f}% CO2, {G_IN} kmol/(m2 s) = {on['u_G']:.2f} m/s;  "
        f"30 wt% MEA, lean loading {ALPHA_LEAN};  L/G = {on['L_over_G']:.1f} kg/kg")
    out(f"  Onda: a_w = {on['a_w']:.1f} m2/m3, k_L = {on['k_L']:.3e} m/s, "
        f"k_G = {on['k_G']:.3e} kmol/(m2 s kPa)")
    out(f"  gas velocity is about {flooding_estimate() * 100:.0f}% of flooding (estimate)")
    summary, prof, cap = {}, {}, {"Z": np.array(Z_SCAN, float)}
    for case, col in cols.items():
        Z_int = col.design_height_integral()
        Z_sh = col.design_height_shooting()
        cap[case] = np.array([col.capture(Z) for Z in Z_SCAN])
        cap_ref = col.capture(Z_REF)
        if Z_sh is not None:
            p = col.profile(Z_sh)
            prof[case] = p
            KGa_mean = np.trapezoid(p["KGa"], p["z"]) / Z_sh if hasattr(np, "trapezoid") \
                else np.trapz(p["KGa"], p["z"]) / Z_sh
            rich = p["alpha"][0]
            write_csv(f"column_profile_{case}.csv",
                      "z_m,y_CO2_gas,alpha_liquid,P_CO2_kPa,E_local,KGa_kmol_m3_s_kPa",
                      np.column_stack([p["z"], p["y"], p["alpha"], p["P"], p["E"], p["KGa"]]))
        else:
            KGa_mean = col.KGa(ALPHA_LEAN, 1.0)        # constant: no enhancement
            rich = col.loading(col.G_CO2_in, (1 - TARGET) * col.G_CO2_in)
        summary[case] = dict(Z=Z_sh if Z_sh is not None else Z_int, Z_shoot=Z_sh, Z_int=Z_int,
                             KGa_mean=KGa_mean, cap_ref=cap_ref, rich=rich)
        out(f"  [{CASES[case]}]")
        if Z_sh is not None:
            out(f"      height for {TARGET * 100:.0f}% capture: {Z_sh:.2f} m "
                f"(direct integration {Z_int:.2f} m)")
            out(f"      K_G*a: lean end {p['KGa'][-1]:.3e}, rich end {p['KGa'][0]:.3e}, "
                f"column average {KGa_mean:.3e} kmol/(m3 s kPa);  rich loading {rich:.3f}")
        else:
            out(f"      {TARGET * 100:.0f}% capture would need {Z_int:.0f} m of packing "
                f"(capture at 60 m: {col.capture(60.0) * 100:.1f}%)")
            out(f"      K_G*a = {KGa_mean:.3e} kmol/(m3 s kPa)")
        out(f"      capture at Z = {Z_REF:g} m: {cap_ref * 100:.1f}%")
    prof["onda_KGa"] = summary["onda"]["KGa_mean"]
    out(f"  CFD-verified vs Onda (no reaction): K_G*a {summary['cfd']['KGa_mean'] / summary['onda']['KGa_mean']:.0f}x higher")
    out(f"  CFD-verified vs fast-reaction theory: K_G*a {(summary['cfd']['KGa_mean'] / summary['theory']['KGa_mean'] - 1) * 100:+.1f}%, "
        f"height {(summary['cfd']['Z'] / summary['theory']['Z'] - 1) * 100:+.1f}%")
    write_csv("capture_vs_height.csv", "Z_m,capture_onda_pct,capture_theory_pct,capture_cfd_pct",
              np.column_stack([cap["Z"], cap["onda"] * 100, cap["theory"] * 100, cap["cfd"] * 100]))
    write_csv("column_summary.csv",
              "case(0=onda;1=theory;2=cfd),Z_design_m,KGa_column_mean,capture_at_Zref_pct,rich_loading",
              [[i, summary[c]["Z"], summary[c]["KGa_mean"], summary[c]["cap_ref"] * 100, summary[c]["rich"]]
               for i, c in enumerate(("onda", "theory", "cfd"))])

    # ---------------- inlet CO2 sweep (12-15 %) ----------------
    sweep = {"y_in": list(CO2_SWEEP), "onda": [], "theory": [], "cfd": []}
    out()
    out(f"INLET CO2 SWEEP  (height for {TARGET * 100:.0f}% capture, direct integration)")
    for y in CO2_SWEEP:
        hs = {c: Column().setup(c, y_in=y, r_cfd=cfd["r_cfd"]).design_height_integral() for c in CASES}
        for c in CASES:
            sweep[c].append(hs[c])
        out(f"  {y * 100:.0f}% CO2: CFD-verified {hs['cfd']:.2f} m, theory {hs['theory']:.2f} m, "
            f"Onda no reaction {hs['onda']:.0f} m")
    write_csv("inlet_co2_sweep.csv", "y_CO2_in,Z_onda_m,Z_theory_m,Z_cfd_m",
              np.column_stack([sweep["y_in"], sweep["onda"], sweep["theory"], sweep["cfd"]]))

    # ---------------- robustness and experimental check ----------------
    out()
    out("SENSITIVITY  (one input changed at a time)")
    for label, z_dep, err in sensitivity(cfd["r_cfd"]):
        out(f"  {label:12s} height with depletion {z_dep:.2f} m,  PFO under-sizes by {err * 100:.1f}%")
    out()
    out("CHECK AGAINST WETTED-WALL DATA  (Dugas & Rochelle 2009, 30 wt% MEA, 40 C)")
    for al, kg in WWC_DATA:
        m = kg_prime_model(al)
        out(f"  loading {al:.3f}: measured k_g' {kg:.2e}, model {m:.2e} mol/(s m2 Pa)  ({(m / kg - 1) * 100:+.0f}%)")

    # ---------------- figures ----------------
    out()
    out("FIGURES")
    fig_column(prof, cap, {c: summary[c]["Z"] for c in ("theory", "cfd")})
    ok2 = fig_cfd_profiles()
    fig_E_vs_Ha(cfd)
    fig_kga(summary, sweep)
    out("  fig1_column, " + ("fig2_cfd_profiles, " if ok2 else "") + "fig3_E_vs_Ha, fig4_KGa_comparison (.png and .pdf)")

    # ---------------- self-check ----------------
    results = key_results(cfd, fv, on, summary, cap, sweep)
    out()
    out("SELF-CHECK  (this copy of absorber.py vs the reference run)")
    for s in self_check(results):
        out(s)

    try:
        with open(os.path.join(OUTPUT_DIR, "results_summary.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except PermissionError:
        print("  ! could not write results_summary.txt")
    print(f"\nAll results saved in {OUTPUT_DIR}")
    return results


# =============================================================================
# 9. SELF-CHECK AGAINST THE REFERENCE RUN
# =============================================================================
# Inputs and results of the reference run (22 Dec 2026). With the same inputs,
# every result must be reproduced to within 0.1 %. A larger difference means this
# copy of the code is not the same as the original file.
CHECK_TOL = 1e-3
PROFILE_ROWS = 101

INPUT_NAMES = ("R", "T", "G_ACC", "M_CO2", "M_N2", "M_MEA", "M_H2O", "P_TOTAL",
               "Y_CO2_IN", "G_IN", "CO2_SWEEP", "L_SOLUTION", "W_MEA", "C_MEA",
               "ALPHA_LEAN", "TARGET", "Z_REF", "Z_SCAN", "A_T", "D_P", "SIGMA_C",
               "RHO_L", "MU_L", "SIGMA_L", "D_CO2_L", "D_MEA_L", "H_CO2", "K2",
               "MU_G", "D_CO2_G", "VLE_COEF", "FILM_L", "FILM_DELTA",
               "Y_STAR", "FLUENT_MDOT")

REFERENCE_INPUTS = {
    'R': 8.314,
    'T': 313.15,
    'G_ACC': 9.81,
    'M_CO2': 44.01,
    'M_N2': 28.01,
    'M_MEA': 61.08,
    'M_H2O': 18.015,
    'P_TOTAL': 101.325,
    'Y_CO2_IN': 0.13,
    'G_IN': 0.03,
    'CO2_SWEEP': (0.12, 0.13, 0.14, 0.15),
    'L_SOLUTION': 0.21,
    'W_MEA': 0.3,
    'C_MEA': 5.0,
    'ALPHA_LEAN': 0.2,
    'TARGET': 0.9,
    'Z_REF': 4.0,
    'Z_SCAN': (0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20),
    'A_T': 190.0,
    'D_P': 0.025,
    'SIGMA_C': 0.061,
    'RHO_L': 1010.0,
    'MU_L': 0.002,
    'SIGMA_L': 0.06,
    'D_CO2_L': 1.5e-09,
    'D_MEA_L': 1e-09,
    'H_CO2': 4000.0,
    'K2': 13000.0,
    'MU_G': 1.8e-05,
    'D_CO2_G': 1.6e-05,
    'VLE_COEF': (38.6, -12379.0, 0.0, -16.0, 3556.0, 8702.0),
    'FILM_L': 0.15,
    'FILM_DELTA': 0.0002,
    'Y_STAR': 0.00014,
    'FLUENT_MDOT': 0.01334434,
    'FLUENT_RUNS run0 mea_in': 0.181,
    'FLUENT_RUNS run0 prod_in': 0.164,
    'FLUENT_RUNS run0 y_co2_out': 5.582452e-05,
    'FLUENT_RUNS run0 y_prod_out': 0.164,
    'FLUENT_RUNS A mea_in': 0.302,
    'FLUENT_RUNS A prod_in': 0.0,
    'FLUENT_RUNS A y_co2_out': 2.130348e-07,
    'FLUENT_RUNS A y_prod_out': 0.0487702,
    'FLUENT_RUNS B mea_in': 0.181,
    'FLUENT_RUNS B prod_in': 0.164,
    'FLUENT_RUNS B y_co2_out': 3.010572e-07,
    'FLUENT_RUNS B y_prod_out': 0.1997195,
}

REFERENCE_RESULTS = {
    'k_L0 no reaction': 3.512217705e-05,
    'k_L0 Higbie': 3.551814288e-05,
    'FV k_L0 no reaction': 3.511791786e-05,
    'k_L,eff Case A': 0.008126749595,
    'Ha Case A': 280.9638996,
    'E Case A': 231.3851326,
    'E DeCoursey Case A': 225.7986846,
    'E Danckwerts Case A': 280.9652973,
    'E_inf Case A': 635.7598035,
    'FV k_L,eff Case A': 0.008126465468,
    'k_L,eff Case B': 0.005952156896,
    'Ha Case B': 217.5135608,
    'E Case B': 169.4700442,
    'E DeCoursey Case B': 164.3330411,
    'E Danckwerts Case B': 217.5153662,
    'E_inf Case B': 381.5255582,
    'FV k_L,eff Case B': 0.005951841129,
    'FV k_L,eff Case A finer mesh': 0.008135146271,
    'r_CFD': 1.028000272,
    'Onda a_w': 104.9328618,
    'Onda k_L': 5.668631265e-05,
    'Onda k_G': 1.323365491e-05,
    'design height onda': 423.9489352,
    'design height by integration onda': 423.9489352,
    'KGa column average onda': 1.485473498e-06,
    'capture at Z_REF onda': 0.01988476822,
    'rich loading onda': 0.3489440942,
    'capture vs height, sum onda': 0.4227273683,
    'heights in CO2 sweep, sum onda': 1690.227697,
    'design height theory': 3.930867585,
    'design height by integration theory': 3.930878951,
    'KGa column average theory': 0.0001602094801,
    'capture at Z_REF theory': 0.9041763934,
    'rich loading theory': 0.3489439783,
    'capture vs height, sum theory': 10.01525192,
    'heights in CO2 sweep, sum theory': 15.74841767,
    'design height cfd': 4.146787865,
    'design height by integration cfd': 4.146787736,
    'KGa column average cfd': 0.0001518678962,
    'capture at Z_REF cfd': 0.8906977224,
    'rich loading cfd': 0.3489440972,
    'capture vs height, sum cfd': 9.884255619,
    'heights in CO2 sweep, sum cfd': 16.69508987,
}

REFERENCE_PROFILE_SUMS = {
    'y_m': 0.01010000393,
    'depth_below_surface_um': 10099.99608,
    'co2_caseA': 0.0008608558872,
    'mea_caseA': 25.152604,
    'co2_caseB': 0.001048172773,
    'mea_caseB': 14.396189,
}


def input_values():
    """Current values of every input in Sections 1 and 2."""
    vals = {name: globals().get(name) for name in INPUT_NAMES}
    for key, run in FLUENT_RUNS.items():
        for field in ("mea_in", "prod_in", "y_co2_out", "y_prod_out"):
            vals[f"FLUENT_RUNS {key} {field}"] = run.get(field)
    return vals


def key_results(cfd, fv, on, summary, cap, sweep):
    """The numbers the self-check compares (every stage of the calculation)."""
    res = {"k_L0 no reaction": cfd["run0"]["kL"],
           "k_L0 Higbie": cfd["run0"]["kL_higbie"],
           "FV k_L0 no reaction": fv["run0"]}
    for k in ("A", "B"):
        r = cfd[k]
        res[f"k_L,eff Case {k}"] = r["kL"]
        res[f"Ha Case {k}"] = r["Ha"]
        res[f"E Case {k}"] = r["E"]
        res[f"E DeCoursey Case {k}"] = r["E_decoursey"]
        res[f"E Danckwerts Case {k}"] = r["E_danckwerts"]
        res[f"E_inf Case {k}"] = r["E_inf"]
        res[f"FV k_L,eff Case {k}"] = fv[k]
    res["FV k_L,eff Case A finer mesh"] = fv["A_fine"]
    res["r_CFD"] = cfd["r_cfd"]
    res["Onda a_w"] = on["a_w"]
    res["Onda k_L"] = on["k_L"]
    res["Onda k_G"] = on["k_G"]
    for c in ("onda", "theory", "cfd"):
        s = summary[c]
        res[f"design height {c}"] = s["Z"]
        res[f"design height by integration {c}"] = s["Z_int"]
        res[f"KGa column average {c}"] = s["KGa_mean"]
        res[f"capture at Z_REF {c}"] = s["cap_ref"]
        res[f"rich loading {c}"] = s["rich"]
        res[f"capture vs height, sum {c}"] = float(np.sum(cap[c]))
        res[f"heights in CO2 sweep, sum {c}"] = float(np.sum(sweep[c]))
    return {k: float(v) for k, v in res.items()}


def self_check(results):
    """Compare this run with the reference run; returns the report lines."""
    rep = []
    now = input_values()
    changed = []
    for name, ref in REFERENCE_INPUTS.items():
        cur = now.get(name)
        try:
            same = cur is not None and np.array_equal(np.asarray(cur, dtype=float),
                                                      np.asarray(ref, dtype=float))
        except (TypeError, ValueError):
            same = False
        if not same:
            changed.append(f"{name} = {cur} (reference {ref})")
    if changed:
        rep.append("  Inputs differ from the reference run, so the results are not compared:")
        rep += ["    " + c for c in changed]
        rep.append("  (Nothing is wrong if they were changed on purpose.)")
    else:
        bad, worst = [], 0.0
        for name, ref in REFERENCE_RESULTS.items():
            cur = results.get(name)
            if cur is None or not np.isfinite(cur):
                bad.append(f"{name}: missing (reference {ref:.6g})")
                continue
            dev = abs(cur - ref) / abs(ref)
            worst = max(worst, dev)
            if dev > CHECK_TOL:
                bad.append(f"{name} = {cur:.6g} (reference {ref:.6g}, {dev * 100:.2f}% off)")
        if bad:
            rep.append(f"  *** {len(bad)} of {len(REFERENCE_RESULTS)} results DIFFER from the reference run:")
            rep += ["    " + b for b in bad]
            rep.append("  *** The inputs are unchanged, so the code itself must have been altered.")
        else:
            rep.append(f"  OK  inputs unchanged; all {len(REFERENCE_RESULTS)} key results match the "
                       f"reference run (largest difference {worst * 100:.4f}%)")
    path = find_profile_file()
    if path is None:
        rep.append(f"  !   {PROFILE_FILE} not found, so Figure 2 was skipped")
        return rep
    try:
        d = np.genfromtxt(path, delimiter=",", names=True)
        names = d.dtype.names or ()
        diff = [c for c, ref in REFERENCE_PROFILE_SUMS.items()
                if c not in names or abs(float(np.sum(d[c])) - ref) > 1e-4 * abs(ref) + 1e-15]
        if len(d) != PROFILE_ROWS:
            diff.append(f"{len(d)} rows instead of {PROFILE_ROWS}")
    except Exception:
        diff = ["the file could not be read"]
    if diff:
        rep.append(f"  *** {PROFILE_FILE} is not the original ({', '.join(diff)}).")
    else:
        rep.append(f"  OK  {PROFILE_FILE} matches the original Fluent export")
    return rep


if __name__ == "__main__":
    print("absorber.py started (takes about half a minute) ...")
    main()
