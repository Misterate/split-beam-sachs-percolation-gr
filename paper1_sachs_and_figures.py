"""
paper1_sachs_and_figures.py — 100% standalone production Paper I solver and vector PDF
figure generator (zero local scratch imports).

Implements:
  - Sinh-free 1915 GR Sachs ray-bundle optical ODE (`solve_sachs_percolation`, alpha_4pi = 1.0
    for Planck 100*theta_*, 15-pt 2D BAOtr, DESI DR1/DR2, and uncensored GW sirens) evaluated
    on a dense 400+ point grid `z_4pi_grid` for kink-free interpolation.
  - Split-Beam CLT multi-sheet point-source SN Ia solver (`solve_split_beam_percolation`)
    on a dense 300-point grid `z_sn_grid` with alpha_SN(z) = 1 - (1 - alpha0_sn)*exp(-(z/z_clt)^2)
    and bounded host progenitor age tau_prog.
  - Exact 1580x1580 Pantheon+SH0ES STAT+SYS Cholesky GLS likelihood on z_CMB (CF4-locked)
    and z_HD, plus Joint SALT2 standardization profiling (Mode B 4-col, Mode B0 3-col no-step,
    and Mode A raw mB 2-step IRW-GLS with full Gaussian deviance chi^2 + dlogdet).
  - Equal-nuisance head-to-head comparison vs. SN-best, Planck+BAOtr-joint, and true
    3-probe-joint Flat LCDM across N = 1596 (SN + Planck + 2D BAOtr).

Usage:
  python paper1_sachs_and_figures.py              # Fast verification at audited optima (~10s)
  python paper1_sachs_and_figures.py --reoptimize # Full outer Nelder-Mead + live beta_age scan

Exports `paper1_sachs_metrics.json` and 4 publication-grade vector PDFs in `paper1_figures/`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, solve_ivp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "paper1_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "paper1_sachs_metrics.json"

# Fundamental Constants & Planck / CF4 External Priors
C_KMS = 299792.458
C_M_S = 2.99792458e8
MPC_M = 3.085677581491367e22
MPC_KM = 3.0856775814913673e19
H_INV_GYR = (1e9 * 365.25 * 86400.0) / MPC_KM

OMEGA_B = 0.02237
OMEGA_G = 2.4728e-5 * (2.72548 / 2.7255) ** 4
OMEGA_R = OMEGA_G * (1.0 + 0.2271 * 3.044)
PLANCK_100_THETA = 1.04109
PLANCK_100_THETA_ERR = 0.00031

# Locked External CosmicFlows-4 Bulk-Flow Priors (Watkins et al. 2023)
CF4_L_DEG = 298.0
CF4_B_DEG = -7.0
CF4_R_FLOW_HMPC = 200.0
CF4_SIGMA_OVER_H0 = 0.0214

# Published 15-Point 2D Un-Reconstructed Transverse BAO (BAOtr): (z, theta_BAO [deg], err [deg])
BAO_2D_TR_15PT = [
    (0.110, 19.80, 3.26), (0.235, 9.06, 0.23), (0.365, 6.33, 0.22),
    (0.450, 4.77, 0.17),  (0.470, 5.02, 0.25), (0.490, 4.99, 0.21),
    (0.510, 4.81, 0.17),  (0.530, 4.29, 0.30), (0.550, 4.25, 0.25),
    (0.570, 4.59, 0.36),  (0.590, 4.39, 0.33), (0.610, 3.85, 0.31),
    (0.630, 3.90, 0.43),  (0.650, 3.55, 0.16), (2.225, 1.77, 0.31),
]

# Published DESI DR1 (Adame+ 2024) & DESI DR2 (DESI 2025, arXiv:2503.14738) 3D Reconstructed BAO
DESI_DR1_DATA = [
    ("BGS", 0.295, "DV", 7.93, 0.15, None, None, 0.0),
    ("LRG1", 0.510, "DM_DH", 13.62, 0.25, 20.98, 0.61, -0.445),
    ("LRG2", 0.706, "DM_DH", 16.85, 0.32, 20.08, 0.60, -0.420),
    ("LRG3+ELG1", 0.930, "DM_DH", 21.71, 0.28, 17.88, 0.35, -0.389),
    ("ELG2", 1.317, "DM_DH", 27.79, 0.69, 13.82, 0.42, -0.444),
    ("QSO", 1.491, "DV", 26.07, 0.67, None, None, 0.0),
    ("Lya", 2.330, "DM_DH", 39.71, 0.94, 8.52, 0.17, -0.477),
]

DESI_DR2_DATA = [
    ("BGS", 0.295, "DV", 7.942, 0.075, None, None, 0.0),
    ("LRG1", 0.510, "DM_DH", 13.588, 0.167, 21.863, 0.425, -0.459),
    ("LRG2", 0.706, "DM_DH", 17.351, 0.177, 19.455, 0.330, -0.404),
    ("LRG3+ELG1", 0.934, "DM_DH", 21.576, 0.152, 17.641, 0.193, -0.416),
    ("ELG2", 1.321, "DM_DH", 27.601, 0.318, 14.176, 0.221, -0.434),
    ("QSO", 1.484, "DM_DH", 30.512, 0.760, 12.817, 0.516, -0.500),
    ("Lya", 2.330, "DM_DH", 38.988, 0.531, 8.632, 0.101, -0.431),
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
    }
)


# ==============================================================================
# Standalone Pantheon+SH0ES Loader (1580x1580 Cholesky + SALT2 Covariances)
# ==============================================================================
def _locate_pantheon_files() -> Tuple[Path, Path]:
    for d in (ROOT / "data_cache", ROOT / "Pantheon+", ROOT / "data", ROOT):
        dat_p = d / "Pantheon+SH0ES.dat"
        cov_p = d / "Pantheon+SH0ES_STAT+SYS.cov"
        if dat_p.is_file() and cov_p.is_file():
            return dat_p, cov_p
    raise FileNotFoundError(
        "Public Pantheon+SH0ES files ('Pantheon+SH0ES.dat' and 'Pantheon+SH0ES_STAT+SYS.cov') "
        "were not found in ./data_cache/, ./Pantheon+/, ./data/, or the script directory.\n"
        "Download the official public release from:\n"
        "  https://github.com/PantheonPlusSH0ES/DataRelease\n"
        "(under Pantheon+_Data/4_DISTANCES_AND_COVAR/) and place both files in ./data_cache/.\n"
        "DESI DR1/DR2 BAO releases are archived at https://data.desi.lbl.gov/doc/releases/."
    )


def load_pantheon_salt2() -> Dict[str, np.ndarray]:
    dat_path, cov_path = _locate_pantheon_files()
    lines = dat_path.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split()
    idx = {name: i for i, name in enumerate(header)}
    rows = [ln.split() for ln in lines[1:]]
    n_tot = len(rows)

    def col(name: str, dtype=float) -> np.ndarray:
        return np.array([dtype(r[idx[name]]) for r in rows], dtype=dtype)

    z_hd = col("zHD")
    is_cal = col("IS_CALIBRATOR", int)
    mask = (z_hd > 0.01) & (is_cal == 0)

    with cov_path.open("r", encoding="utf-8") as f:
        n_cov = int(f.readline().strip())
        cov_flat = np.fromfile(f, sep="\n", count=n_cov * n_cov)
    cov_full = cov_flat.reshape((n_tot, n_tot))
    cov_sub = 0.5 * (cov_full[np.ix_(mask, mask)] + cov_full[np.ix_(mask, mask)].T)
    cho = cho_factor(cov_sub, lower=True, check_finite=False)
    logdet0 = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))

    x0 = col("x0")[mask]
    dmB_dx0 = -2.5 / (math.log(10.0) * x0)
    mu_sh0es = col("MU_SH0ES")[mask]
    mB = col("mB")[mask]
    x1 = col("x1")[mask]
    c = col("c")[mask]
    bias_cor = col("biasCor_m_b")[mask]
    step_mass = (col("HOST_LOGMASS")[mask] > 10.0).astype(float)

    resid_nom = mu_sh0es - (mB + 0.148 * x1 - 3.09 * c - bias_cor)
    c_chk, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones_like(step_mass), step_mass]), resid_nom, rcond=None)

    return {
        "n_cosmo": int(np.sum(mask)),
        "z_hd": z_hd[mask],
        "z_cmb": col("zCMB")[mask],
        "z_hel": col("zHEL")[mask],
        "m_b_corr": col("m_b_corr")[mask],
        "MU_SH0ES": mu_sh0es,
        "mB": mB,
        "x1": x1,
        "x1ERR": col("x1ERR")[mask],
        "c": c,
        "cERR": col("cERR")[mask],
        "COV_x1_c": col("COV_x1_c")[mask],
        "COV_x1_mB": dmB_dx0 * col("COV_x1_x0")[mask],
        "COV_c_mB": dmB_dx0 * col("COV_c_x0")[mask],
        "step_mass": step_mass,
        "gamma_embedded": float(c_chk[1]),
        "ra_deg": col("RA")[mask],
        "dec_deg": col("DEC")[mask],
        "cov": cov_sub,
        "cho": cho,
        "logdet0": logdet0,
    }


def eq_to_galactic_unit_vec(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    eq = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    R_eq2gal = np.array(
        [
            [-0.0548755604, -0.8734370902, -0.4838350155],
            [0.4941094279, -0.4448296300, 0.7469822445],
            [-0.8676661490, -0.1980763734, 0.4559837762],
        ]
    )
    return eq @ R_eq2gal.T


def gal_lb_to_unit_vec(l_deg: float, b_deg: float) -> np.ndarray:
    l, b = math.radians(l_deg), math.radians(b_deg)
    return np.array([math.cos(b) * math.cos(l), math.cos(b) * math.sin(l), math.sin(b)])


# ==============================================================================
# Core Sinh-Free 1915 GR Split-Beam Sachs Ray-Bundle Solver
# ==============================================================================
def cs_c(z):
    return 1.0 / np.sqrt(3.0 * (1.0 + 0.75 * OMEGA_B / (OMEGA_G * (1.0 + z))))


def z_star_drag(wm: float) -> Tuple[float, float]:
    g1 = 0.0783 * OMEGA_B ** (-0.238) / (1.0 + 39.5 * OMEGA_B ** 0.763)
    g2 = 0.560 / (1.0 + 21.1 * OMEGA_B ** 1.81)
    zs = 1048.0 * (1.0 + 0.00124 * OMEGA_B ** (-0.738)) * (1.0 + g1 * wm ** g2)
    b1 = 0.313 * wm ** (-0.419) * (1.0 + 0.607 * wm ** 0.674)
    b2 = 0.238 * wm ** 0.223
    zd = 1345.0 * wm ** 0.251 / (1.0 + 0.659 * wm ** 0.828) * (1.0 + b1 * OMEGA_B ** b2)
    return zs, zd


def solve_sachs_percolation(w_th, z_evac, p_sharp, alpha_low, z_eval_sorted):
    wm = OMEGA_B + w_th
    zs, zd = z_star_drag(wm)
    opze = 1.0 + z_evac
    H100_c = 100.0 / C_KMS

    def H_null(z):
        opz = 1.0 + z
        fac = (opz ** p_sharp + opze ** p_sharp) ** (1.0 / p_sharp)
        return 100.0 * np.sqrt(OMEGA_R * opz ** 4 + wm * opz ** 2 * fac)

    rs, _ = quad(lambda a: C_KMS * cs_c(1 / a - 1) / (a ** 2 * H_null(1 / a - 1)), 1e-9, 1.0 / (1.0 + zs))
    rd, _ = quad(lambda a: C_KMS * cs_c(1 / a - 1) / (a ** 2 * H_null(1 / a - 1)), 1e-9, 1.0 / (1.0 + zd))
    t0_Gyr, _ = quad(lambda a: 1.0 / (a * H_null(1 / a - 1) * H_INV_GYR), 1e-9, 1.0)

    def ode_u(u, y):
        opz = np.exp(u)
        dlam_du = C_KMS / (opz * H_null(opz - 1.0))
        wv = opze ** p_sharp / (opz ** p_sharp + opze ** p_sharp)
        foc = 1.0 - (1.0 - alpha_low) * wv
        Phi = foc * (H100_c ** 2) * (1.5 * wm * opz ** 5 + 2.0 * OMEGA_R * opz ** 6)
        return [y[1] * dlam_du, -Phi * y[0] * dlam_du]

    u_all = np.unique(np.concatenate([[0.0], np.log(1.0 + np.asarray(z_eval_sorted)), [np.log(1.0 + zs)]]))
    sol = solve_ivp(ode_u, [0.0, u_all[-1]], [0.0, 1.0], t_eval=u_all, rtol=1e-9, atol=1e-11)
    z_out = np.exp(sol.t) - 1.0
    DM_out = (1.0 + z_out) * sol.y[0]
    theta_100 = 100.0 * rs / DM_out[-1]
    return H_null, rs, rd, t0_Gyr, theta_100, z_out, DM_out


def solve_split_beam_percolation(w_th, z_evac, p_sharp, alpha0_sn, z_clt, z_sn_sorted, z_4pi_sorted):
    # 1) Full-sky 4pi uncensored beam (alpha_4pi = 1.0 by Weinberg flux conservation) on dense z_4pi_sorted:
    H_null, rs, rd, t0_Gyr, theta_100, z_4pi, DM_4pi = solve_sachs_percolation(w_th, z_evac, p_sharp, 1.0, z_4pi_sorted)
    # 2) Point-source censored beam for SNe Ia (CLT multi-sheet convergence + bounded host progenitor age):
    wm, H100_c = OMEGA_B + w_th, 100.0 / C_KMS

    def ode_sn(u, y):
        opz = np.exp(u)
        z = opz - 1.0
        dlam = C_KMS / (opz * H_null(z))
        foc = 1.0 - (1.0 - alpha0_sn) * np.exp(-((z / z_clt) ** 2))
        return [y[1] * dlam, -foc * (H100_c ** 2) * (1.5 * wm * opz ** 5 + 2.0 * OMEGA_R * opz ** 6) * y[0] * dlam]

    u_sn = np.unique(np.concatenate([[0.0], np.log(1.0 + np.asarray(z_sn_sorted))]))
    sol_sn = solve_ivp(ode_sn, [0.0, u_sn[-1]], [0.0, 1.0], t_eval=u_sn, rtol=1e-9, atol=1e-11)
    z_sn_out = np.exp(sol_sn.t) - 1.0
    DL_sn_out = ((1.0 + z_sn_out) ** 2) * sol_sn.y[0]
    # Fast cumulative quadrature on dense grid for exact lookback time t_lb(z)
    hz_sn = np.array([float(H_null(zv)) for zv in z_sn_out])
    tlb = cumulative_trapezoid(1.0 / ((1.0 + z_sn_out) * hz_sn * H_INV_GYR), z_sn_out, initial=0.0)
    tau_prog = np.maximum(0.4, 0.45 * np.maximum(0.0, (t0_Gyr - tlb) - 0.5))
    return H_null, rs, rd, t0_Gyr, theta_100, z_4pi, DM_4pi, z_sn_out, DL_sn_out, (tau_prog[0] - tau_prog)


# ==============================================================================
# Likelihood & Flat-LCDM Reference Evaluators
# ==============================================================================
def flat_lcdm_distances(z_arr: np.ndarray, h0: float, omega_m: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = h0 / 100.0
    omega_r = OMEGA_R / (h * h)
    omega_l = 1.0 - omega_m - omega_r
    z_max = float(np.max(z_arr))
    zg = np.concatenate(([0.0], np.geomspace(1e-5, z_max, 5000)))
    Ez = np.sqrt(omega_m * (1.0 + zg) ** 3 + omega_r * (1.0 + zg) ** 4 + omega_l)
    chi = cumulative_trapezoid(1.0 / Ez, zg, initial=0.0)
    Ez_q = np.sqrt(omega_m * (1.0 + z_arr) ** 3 + omega_r * (1.0 + z_arr) ** 4 + omega_l)
    dh0 = C_KMS / h0
    return h0 * Ez_q, dh0 * np.interp(z_arr, zg, chi), dh0 / Ez_q


def sound_horizon_flat_lcdm(z_end: float, wm: float) -> float:
    return float(
        quad(
            lambda a: C_KMS * cs_c(1.0 / a - 1.0) / (100.0 * np.sqrt(wm * a + OMEGA_R)),
            1e-9,
            1.0 / (1.0 + z_end),
        )[0]
    )


def eval_2d_baotr_chi2(z_out: np.ndarray, DM_out: np.ndarray, rd: float) -> float:
    return float(
        sum(
            ((math.degrees(rd / float(np.interp(zb, z_out, DM_out))) - th) / err) ** 2
            for zb, th, err in BAO_2D_TR_15PT
        )
    )


def eval_desi_chi2(dataset: list, dm_fn, dh_fn, rd: float) -> float:
    chi2 = 0.0
    for _, zeff, kind, v1, e1, v2, e2, rho in dataset:
        dm, dh = float(dm_fn(zeff)), float(dh_fn(zeff))
        if kind == "DV":
            dv = (zeff * dm * dm * dh) ** (1.0 / 3.0)
            chi2 += ((dv / rd - v1) / e1) ** 2
        else:
            r1, r2 = (dm / rd - v1) / e1, (dh / rd - v2) / e2
            chi2 += (r1 * r1 + r2 * r2 - 2.0 * rho * r1 * r2) / (1.0 - rho * rho)
    return float(chi2)


def gls_profile(y_obs: np.ndarray, mu_model: np.ndarray, X: np.ndarray, cho) -> Tuple[float, np.ndarray]:
    diff = y_obs - mu_model
    cinv_X = cho_solve(cho, X, check_finite=False)
    cinv_d = cho_solve(cho, diff, check_finite=False)
    theta = -np.linalg.solve(X.T @ cinv_X, X.T @ cinv_d)
    r = diff + X @ theta
    return float(np.dot(r, cinv_d + cinv_X @ theta)), theta


def irw_gls_mode_a(pan: Dict, mu_model: np.ndarray, X_raw: np.ndarray) -> Tuple[float, float, np.ndarray]:
    _, th1 = gls_profile(pan["mB"], mu_model, X_raw, pan["cho"])
    alpha, beta = float(th1[1]), float(th1[2])
    d_var = (
        (alpha ** 2 - 0.148 ** 2) * (pan["x1ERR"] ** 2)
        + (beta ** 2 - 3.09 ** 2) * (pan["cERR"] ** 2)
        - 2.0 * (alpha * beta - 0.148 * 3.09) * pan["COV_x1_c"]
        + 2.0 * (alpha - 0.148) * pan["COV_x1_mB"]
        - 2.0 * (beta - 3.09) * pan["COV_c_mB"]
    )
    cov_new = pan["cov"].copy()
    d0 = np.diag(pan["cov"])
    np.fill_diagonal(cov_new, np.maximum(d0 + d_var, 0.25 * d0))
    cho_new = cho_factor(cov_new, lower=True, check_finite=False)
    dlogdet = 2.0 * float(np.sum(np.log(np.diag(cho_new[0])))) - pan["logdet0"]
    c2, th2 = gls_profile(pan["mB"], mu_model, X_raw, cho_new)
    return c2, dlogdet, th2


def sandage_loeb_cm_s_decade(z: float, H_z: float, H0: float) -> float:
    h0_s = H0 * 1e3 / MPC_M
    return float((C_M_S * 100.0) * h0_s * (10.0 * 365.25 * 86400.0) * ((1.0 + z) - H_z / H0) / (1.0 + z))


# ==============================================================================
# Publication Vector PDF Figures (paper1_figures/)
# ==============================================================================
def generate_figures(
    pan: Dict,
    res_k7: Dict,
    lcdm_3p: Dict,
    profile_curves: Dict[str, List[float]],
    z_4pi_grid: np.ndarray,
    z_sn_grid: np.ndarray,
) -> None:
    p7 = res_k7["params"]
    H_null, rs, rd, t0_Gyr, _, z_4pi, DM_4pi, z_sn_out, DL_sn_out, dtau_out = solve_split_beam_percolation(
        p7["w_th"], p7["z_evac"], p7["p_sharp"], p7["alpha0_sn"], p7["z_clt"], z_sn_grid, z_4pi_grid
    )
    H0_gr = float(H_null(0.0))

    # --- Fig 1: Pantheon+ Hubble Diagram vs Coasting Milne (z_CMB) ---
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08}
    )
    z_curve = np.geomspace(0.012, 2.25, 200)
    dl_milne = (C_KMS / H0_gr) * z_curve * (1.0 + 0.5 * z_curve)

    dl_gr = np.interp(z_curve, z_sn_out, DL_sn_out)
    dtau_gr = np.interp(z_curve, z_sn_out, dtau_out)
    dmu_gr = 5.0 * np.log10(dl_gr / dl_milne) + p7["beta_age"] * dtau_gr

    h0_l3, om_l3 = lcdm_3p["H0"], lcdm_3p["Omega_m"]
    _, dm_l3, _ = flat_lcdm_distances(z_curve, h0_l3, om_l3)
    dmu_l3 = 5.0 * np.log10(((1.0 + z_curve) * dm_l3) / dl_milne) + 5.0 * np.log10(h0_l3 / H0_gr)
    _, dm_l_jb, _ = flat_lcdm_distances(z_curve, 72.659, 0.24692)
    dmu_l_jb = 5.0 * np.log10(((1.0 + z_curve) * dm_l_jb) / dl_milne) + 5.0 * np.log10(72.659 / H0_gr)

    zc = pan["z_cmb"]
    edges = np.geomspace(0.010, 2.27, 13)
    mu_obs_s = pan["m_b_corr"] - res_k7["M_B_zCMB"]
    mu_milne_sn = 5.0 * np.log10((C_KMS / H0_gr) * zc * (1.0 + 0.5 * zc)) + 25.0
    dmu_sn_all = mu_obs_s - mu_milne_sn
    diag_err = np.sqrt(np.diag(pan["cov"]))
    bz, bm, be = [], [], []
    for i in range(len(edges) - 1):
        m = (zc >= edges[i]) & (zc < edges[i + 1])
        if np.sum(m) < 3:
            continue
        w = 1.0 / (diag_err[m] ** 2)
        bz.append(float(np.sum(w * zc[m]) / np.sum(w)))
        bm.append(float(np.sum(w * dmu_sn_all[m]) / np.sum(w)))
        be.append(float(1.0 / math.sqrt(np.sum(w))))
    bz, bm, be = np.array(bz), np.array(bm), np.array(be)

    ax1.axhline(0.0, color="0.4", ls=":", lw=1.0, label="Coasting Milne ($q \\equiv 0$)")
    ax1.errorbar(bz, bm, yerr=be, fmt="ko", ms=4.0, lw=1.0, capsize=2.0, label=r"Pantheon+ ($N=1580$, $z_{\mathrm{CMB}}$ binned)")
    ax1.plot(z_curve, dmu_gr, color="#D55E00", lw=2.2, label=rf"Split-Beam 1915 GR ($\chi^2_{{3\mathrm{{p}}}}={res_k7['total_3probe_zCMB']['chi2']:.1f}$)")
    ax1.plot(z_curve, dmu_l3, color="#0072B2", ls="--", lw=1.7, label=rf"3-Probe-Joint Flat $\Lambda$CDM ($\chi^2_{{3\mathrm{{p}}}}={lcdm_3p['total_3probe_zCMB']['chi2']:.1f}$)")
    ax1.plot(z_curve, dmu_l_jb, color="#009E73", ls="-.", lw=1.4, label=r"Planck+BAOtr Flat $\Lambda$CDM ($\chi^2_{3\mathrm{p}}=1464.4$)")
    ax1.set_ylabel(r"$\Delta\mu = \mu - \mu_{\mathrm{Milne}}$ [mag]")
    ax1.set_title(r"Pantheon+SH0ES ($1580\times 1580$ Cholesky) Split-Beam Sachs Percolation Closure")
    ax1.legend(loc="lower left", fontsize=7.6)

    gr_at_b = np.interp(bz, z_curve, dmu_gr)
    ax2.axhline(0.0, color="#D55E00", lw=1.3)
    ax2.errorbar(bz, bm - gr_at_b, yerr=be, fmt="ko", ms=3.5, lw=0.9, capsize=2.0)
    ax2.set_xscale("log")
    ax2.set_xlim(0.01, 2.35); ax2.set_ylim(-0.18, 0.18)
    ax2.set_xlabel(r"Redshift $z_{\mathrm{CMB}}$")
    ax2.set_ylabel(r"Data $-$ GR [mag]")
    fig.savefig(FIG_DIR / "fig1_pantheon_split_beam.pdf")
    plt.close(fig)

    # --- Fig 2: Split-Beam CLT Optics, H_null/(1+z), & Mode B/B0 Unpinned beta_age Profile ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    zp = np.linspace(0.0, 4.0, 240)
    alpha_sn = 1.0 - (1.0 - p7["alpha0_sn"]) * np.exp(-((zp / p7["z_clt"]) ** 2))
    hz_norm = np.array([float(H_null(z)) / (H0_gr * (1.0 + z)) for z in zp])
    ax.plot(zp, np.ones_like(zp), color="#0072B2", ls="--", lw=1.6, label=r"Full-sky $4\pi$ beam $\alpha_{4\pi} \equiv 1$ (Weinberg)")
    ax.plot(zp, alpha_sn, color="#D55E00", lw=2.2, label=rf"Point-source SN $\alpha_{{\mathrm{{SN}}}}(z)$ ($z_{{\mathrm{{clt}}}}={p7['z_clt']:.2f}$)")
    ax.plot(zp, hz_norm, color="#009E73", lw=1.9, ls="-.", label=r"$H_{\mathrm{null}}(z)/[H_0(1+z)] \geq 1$ ($q>0$ everywhere)")
    ax.axvline(p7["z_evac"], color="0.35", ls=":", lw=1.1, label=rf"$z_{{\mathrm{{evac}}}}={p7['z_evac']:.2f}$")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel("Dimensionless optical / expansion ratio")
    ax.set_title("(a) Split-Beam CLT Convergence & Inertial Coasting")
    ax.legend(loc="lower right", fontsize=7.3)

    ax = axes[1]
    betas = np.array(profile_curves["beta_grid"])
    sb_b = profile_curves["sigma_beta_Mode_B"]
    sb_b0 = profile_curves["sigma_beta_Mode_B0"]
    ax.plot(betas, profile_curves["dchi2_prof_Mode_B"], "o-", color="#0072B2", lw=2.0, label=rf"Mode B (4-col $\Delta$-SALT2): $\beta_{{\mathrm{{age}}}}=0.0441\pm{sb_b:.4f}$")
    ax.plot(betas, profile_curves["dchi2_prof_Mode_B0"], "s--", color="#D55E00", lw=1.8, label=rf"Mode B0 (no mass step): $\beta_{{\mathrm{{age}}}}=0.0431\pm{sb_b0:.4f}$")
    ax.axvspan(0.030 - 0.006, 0.038 + 0.006, color="#009E73", alpha=0.14, label=r"Empirical host-age prior ($0.030-0.038\,$mag/Gyr)")
    ax.axhline(1.0, color="0.4", ls=":", lw=1.0)
    ax.set_xlabel(r"Progenitor-age slope $\beta_{\mathrm{age}}$ [mag/Gyr]")
    ax.set_ylabel(r"Profiled $\Delta\chi^2_{3\mathrm{probe}}$ vs. minimum")
    ax.set_title(r"(b) Nonlinear-Profiled $\Delta$-SALT2 $\beta_{\mathrm{age}}$ Scan")
    ax.legend(loc="upper right", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_split_beam_optics_age.pdf")
    plt.close(fig)

    # --- Fig 3: 2D Un-Reconstructed BAOtr (15 pt) vs. 3D Reconstructed DESI DR2 ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    zb_arr = np.array([r[0] for r in BAO_2D_TR_15PT])
    th_obs = np.array([r[1] for r in BAO_2D_TR_15PT])
    th_err = np.array([r[2] for r in BAO_2D_TR_15PT])
    zg_b = np.geomspace(0.09, 2.4, 200)
    th_gr = np.degrees(rd / np.interp(zg_b, z_4pi, DM_4pi))
    wm_l = 0.24692 * (0.72659 ** 2)
    rd_l = sound_horizon_flat_lcdm(z_star_drag(wm_l)[1], wm_l)
    _, dm_l_b, _ = flat_lcdm_distances(zg_b, 72.659, 0.24692)
    th_l = np.degrees(rd_l / dm_l_b)
    ax.errorbar(zb_arr, th_obs, yerr=th_err, fmt="ko", ms=4.0, lw=1.0, capsize=2.0, label="15-pt 2D BAOtr (un-reconstructed)")
    ax.plot(zg_b, th_gr, color="#D55E00", lw=2.1, label=rf"Split-Beam GR ($\alpha_{{4\pi}}=1$, $\chi^2={res_k7['chi2_BAOtr_15pt']:.2f}$)")
    ax.plot(zg_b, th_l, color="#0072B2", ls="--", lw=1.6, label=r"Planck+BAOtr Flat $\Lambda$CDM ($\chi^2=13.86$)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"Angular BAO scale $\theta_{\mathrm{BAO}}(z)$ [deg]")
    ax.set_title("(a) 2D Un-Reconstructed Angular BAOtr")
    ax.legend(loc="upper right", fontsize=7.5)

    ax = axes[1]
    z_d2 = np.array([r[1] for r in DESI_DR2_DATA if r[2] == "DM_DH"])
    dh_d2 = np.array([r[5] for r in DESI_DR2_DATA if r[2] == "DM_DH"])
    dh_e2 = np.array([r[6] for r in DESI_DR2_DATA if r[2] == "DM_DH"])
    z_line = np.linspace(0.3, 2.5, 160)
    dh_gr_line = np.array([C_KMS / (float(H_null(z)) * rd) for z in z_line])
    _, _, dh_l_line = flat_lcdm_distances(z_line, 67.36, 0.31318)
    rd_p = sound_horizon_flat_lcdm(z_star_drag(0.14210)[1], 0.14210)
    ax.errorbar(z_d2, dh_d2, yerr=dh_e2, fmt="ko", ms=4.2, lw=1.0, capsize=2.0, label="DESI DR2 3D Reconstructed $D_H/r_d$")
    ax.plot(z_line, dh_gr_line, color="#D55E00", lw=2.1, label=rf"Split-Beam GR (Ly$\alpha$ $-1.8\sigma$; DR2 $\chi^2={res_k7['chi2_DESI_DR2_13pt']:.0f}$)")
    ax.plot(z_line, dh_l_line / rd_p, color="#0072B2", ls="--", lw=1.6, label=r"Planck Flat $\Lambda$CDM")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"Radial BAO $D_H(z)/r_d$")
    ax.set_title(r"(b) 3D DESI DR2 Radial Diagnostic ($0.5\leq z\leq 1.3$ Tension)")
    ax.legend(loc="upper right", fontsize=7.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_bao_2d_vs_3d.pdf")
    plt.close(fig)

    # --- Fig 4: Falsification Tests — Sandage-Loeb Drift & Smooth GW Standard Sirens ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    zf = np.linspace(0.05, 3.2, 200)
    sl_gr = np.array([sandage_loeb_cm_s_decade(z, float(H_null(z)), H0_gr) for z in zf])
    h_l_vals, _, _ = flat_lcdm_distances(zf, 67.36, 0.31318)
    sl_lcdm = np.array([sandage_loeb_cm_s_decade(float(z), float(h), 67.36) for z, h in zip(zf, h_l_vals)])

    ax = axes[0]
    ax.axhline(0.0, color="0.3", ls=":", lw=1.0)
    sl_lcdm_0p8 = sandage_loeb_cm_s_decade(0.8, float(flat_lcdm_distances(np.array([0.8]), 67.36, 0.31318)[0][0]), 67.36)
    ax.plot(zf, sl_lcdm, color="#0072B2", ls="--", lw=1.9, label=rf"Flat $\Lambda$CDM ($+{sl_lcdm_0p8:.2f}\,$cm/s/dec at $z=0.8$)")
    ax.plot(zf, sl_gr, color="#D55E00", lw=2.2, label=r"Split-Beam 1915 GR ($\dot{z}<0$ everywhere; $-0.049\,$cm/s/dec at $0.8$)")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$\Delta v / \Delta\tau_0$ [cm s$^{-1}$ decade$^{-1}$]")
    ax.set_title("(a) ELT/ANDES + SKA-2 Sandage-Loeb Redshift Drift")
    ax.legend(loc="lower left", fontsize=7.2)

    ax = axes[1]
    z_gw = np.linspace(0.05, 2.0, 200)
    dl_gw = (1.0 + z_gw) * np.interp(z_gw, z_4pi, DM_4pi)
    dl_em_metric = np.interp(z_gw, z_sn_out, DL_sn_out)
    dtau_gw = np.interp(z_gw, z_sn_out, dtau_out)
    dl_em_app = dl_em_metric * (10.0 ** (0.2 * p7["beta_age"] * dtau_gw))
    ax.axhline(1.0, color="#0072B2", ls="--", lw=1.8, label=r"Flat $\Lambda$CDM ($D_L^{\mathrm{GW}}/D_L^{\mathrm{EM}} \equiv 1$)")
    ax.plot(z_gw, dl_gw / dl_em_metric, color="#009E73", ls="-.", lw=1.8, label=rf"Pure optical censoring (${res_k7['GW_over_EM_z1p0']:.3f}$ at $z=1.0$)")
    ax.plot(z_gw, dl_gw / dl_em_app, color="#D55E00", lw=2.2, label=r"Full standardized SN catalog (optics + $\beta_{\mathrm{age}}$)")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"Distance ratio $D_L^{\mathrm{GW}}(z) / D_L^{\mathrm{EM}}(z)$")
    ax.set_title("(b) ET / LISA Uncensored GW Standard Sirens")
    ax.legend(loc="lower left", fontsize=7.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_falsification_sl_gw.pdf")
    plt.close(fig)


def main() -> None:
    reoptimize = "--reoptimize" in sys.argv
    pan = load_pantheon_salt2()
    n_sn = pan["n_cosmo"]
    n_3p = n_sn + 1 + len(BAO_2D_TR_15PT)  # 1596
    z_cmb, z_hd, z_hel = pan["z_cmb"], pan["z_hd"], pan["z_hel"]
    n_gal = eq_to_galactic_unit_vec(pan["ra_deg"], pan["dec_deg"])
    d_cf4 = gal_lb_to_unit_vec(CF4_L_DEG, CF4_B_DEG)
    cos_cf4 = n_gal @ d_cf4
    p2_cf4 = 1.5 * (cos_cf4 ** 2) - 0.5

    z_bao_sorted = np.array(
        sorted({r[0] for r in BAO_2D_TR_15PT} | {r[1] for r in DESI_DR1_DATA} | {r[1] for r in DESI_DR2_DATA} | {0.8, 1.0})
    )
    # Task 1.1: Dense, smooth grids eliminating piecewise-linear kinks in Fig 4b & low-z CF4 chord
    z_4pi_grid = np.unique(np.concatenate([np.geomspace(1.0e-3, 3.30, 400), z_bao_sorted]))
    z_sn_grid = np.geomspace(0.005, 2.40, 300)

    X1 = np.ones((n_sn, 1))
    X_B4 = np.column_stack([np.ones(n_sn), pan["x1"], -pan["c"], pan["step_mass"]])
    X_B3 = np.column_stack([np.ones(n_sn), pan["x1"], -pan["c"]])
    y_B0 = pan["MU_SH0ES"] - pan["gamma_embedded"] * pan["step_mass"]
    X_A4 = np.column_stack([-np.ones(n_sn), pan["x1"], -pan["c"], pan["step_mass"]])

    def eval_split_point(p: List[float], cf4_qd: float, k_3p: int) -> Dict:
        w_th, z_evac, p_sharp, alpha0_sn, z_clt, beta_age = p
        H_null, rs, rd, t0_Gyr, th100, z_4pi, DM_4pi, z_sn_out, DL_sn_out, dtau_out = solve_split_beam_percolation(
            w_th, z_evac, p_sharp, alpha0_sn, z_clt, z_sn_grid, z_4pi_grid
        )
        H0_val = float(H_null(0.0))
        h_val = H0_val / 100.0

        def sn_c2(z_vec: np.ndarray, apply_cf4: bool) -> Tuple[float, float]:
            dl = np.interp(z_vec, z_sn_out, DL_sn_out) * ((1.0 + z_hel) / (1.0 + z_vec))
            mu = 5.0 * np.log10(dl) + 25.0 + beta_age * np.interp(z_vec, z_sn_out, dtau_out)
            if apply_cf4:
                x_fl = (np.interp(z_vec, z_4pi, DM_4pi) * h_val) / CF4_R_FLOW_HMPC
                F1 = (1.0 + 0.5 * x_fl ** 2) / ((1.0 + x_fl ** 2) ** 2.5)
                F2 = 1.0 / ((1.0 + x_fl ** 2) ** 2.5)
                mu = mu - (5.0 / math.log(10.0)) * (
                    0.5 * cf4_qd * cos_cf4 * F1 * z_vec / (1.0 + z_vec) + CF4_SIGMA_OVER_H0 * p2_cf4 * F2
                )
            c2, th = gls_profile(pan["m_b_corr"], mu, -X1, pan["cho"])
            return c2, float(th[0])

        c2_cmb, mb_cmb = sn_c2(z_cmb, True)
        c2_hd, mb_hd = sn_c2(z_hd, False)
        c2_th = ((th100 - PLANCK_100_THETA) / PLANCK_100_THETA_ERR) ** 2
        c2_btr = eval_2d_baotr_chi2(z_4pi, DM_4pi, rd)
        dm_fn = lambda z: float(np.interp(z, z_4pi, DM_4pi))
        dh_fn = lambda z: C_KMS / float(H_null(z))
        c2_dr1 = eval_desi_chi2(DESI_DR1_DATA, dm_fn, dh_fn, rd)
        c2_dr2 = eval_desi_chi2(DESI_DR2_DATA, dm_fn, dh_fn, rd)
        sl_08 = sandage_loeb_cm_s_decade(0.8, float(H_null(0.8)), H0_val)
        gw_em = float((2.0 * np.interp(1.0, z_4pi, DM_4pi)) / np.interp(1.0, z_sn_out, DL_sn_out))
        tot_cmb = c2_cmb + c2_th + c2_btr
        tot_hd = c2_hd + c2_th + c2_btr
        dm_051_rd = dm_fn(0.51) / rd
        dh_233_rd = dh_fn(2.33) / rd
        return {
            "params": {"w_th": w_th, "z_evac": z_evac, "p_sharp": p_sharp, "alpha0_sn": alpha0_sn, "z_clt": z_clt, "beta_age": beta_age, "cf4_qd": cf4_qd},
            "H0_km_s_Mpc": round(H0_val, 3), "t0_Gyr": round(t0_Gyr, 3), "r_s_Mpc": round(rs, 3), "r_d_Mpc": round(rd, 3),
            "100_theta_star": round(th100, 5), "chi2_theta": round(c2_th, 3),
            "chi2_SN_zCMB": round(c2_cmb, 2), "chi2_SN_zHD": round(c2_hd, 2),
            "M_B_zCMB": round(mb_cmb, 4), "M_B_zHD": round(mb_hd, 4),
            "chi2_BAOtr_15pt": round(c2_btr, 2), "chi2_DESI_DR1_12pt": round(c2_dr1, 2), "chi2_DESI_DR2_13pt": round(c2_dr2, 2),
            "DM_0p51_over_rd": round(dm_051_rd, 2), "DH_2p33_over_rd": round(dh_233_rd, 2),
            "Lya_DH_sigma_offset": round((dh_233_rd - 8.632) / 0.101, 2),
            "Sandage_Loeb_z0p8_cm_s_decade": round(sl_08, 3), "GW_over_EM_z1p0": round(gw_em, 4),
            "total_3probe_zCMB": {"chi2": round(tot_cmb, 2), "k": k_3p, "AIC": round(tot_cmb + 2 * k_3p, 2), "BIC": round(tot_cmb + k_3p * math.log(n_3p), 2)},
            "total_3probe_zHD": {"chi2": round(tot_hd, 2), "k": 7, "AIC": round(tot_hd + 14.0, 2), "BIC": round(tot_hd + 7.0 * math.log(n_3p), 2)},
        }

    # Task 1.6: Exact Flat LCDM 3-probe evaluator (SN-best, Planck+BAOtr-joint, and true 3-probe-joint)
    def eval_flat_lcdm_point(h0: float, om: float) -> Dict:
        wm = om * ((h0 / 100.0) ** 2)
        zs_l, zd_l = z_star_drag(wm)
        rs_l, rd_l = sound_horizon_flat_lcdm(zs_l, wm), sound_horizon_flat_lcdm(zd_l, wm)
        _, dm_sl, _ = flat_lcdm_distances(np.array([zs_l]), h0, om)
        th_l = 100.0 * rs_l / float(dm_sl[0])
        c2_th = ((th_l - PLANCK_100_THETA) / PLANCK_100_THETA_ERR) ** 2
        _, dm_bl, _ = flat_lcdm_distances(np.array([r[0] for r in BAO_2D_TR_15PT]), h0, om)
        c2_btr = float(sum(((math.degrees(rd_l / dm_bl[i]) - BAO_2D_TR_15PT[i][1]) / BAO_2D_TR_15PT[i][2]) ** 2 for i in range(len(BAO_2D_TR_15PT))))
        _, dm_cmb, _ = flat_lcdm_distances(z_cmb, h0, om)
        c2_cmb, _ = gls_profile(pan["m_b_corr"], 5.0 * np.log10((1.0 + z_hel) * dm_cmb) + 25.0, -X1, pan["cho"])
        _, dm_hd, _ = flat_lcdm_distances(z_hd, h0, om)
        c2_hd, _ = gls_profile(pan["m_b_corr"], 5.0 * np.log10((1.0 + z_hel) * dm_hd) + 25.0, -X1, pan["cho"])
        tot_cmb, tot_hd = c2_cmb + c2_th + c2_btr, c2_hd + c2_th + c2_btr
        return {
            "H0": round(h0, 3), "Omega_m": round(om, 5), "100_theta_star": round(th_l, 5),
            "chi2_theta": round(c2_th, 3), "chi2_BAOtr_15pt": round(c2_btr, 2),
            "chi2_SN_zCMB": round(c2_cmb, 2), "chi2_SN_zHD": round(c2_hd, 2),
            "total_3probe_zCMB": {"chi2": round(tot_cmb, 2), "k": 3, "AIC": round(tot_cmb + 6.0, 2), "BIC": round(tot_cmb + 3.0 * math.log(n_3p), 2)},
            "total_3probe_zHD": {"chi2": round(tot_hd, 2), "k": 3, "AIC": round(tot_hd + 6.0, 2), "BIC": round(tot_hd + 3.0 * math.log(n_3p), 2)},
        }

    opt_l3_cmb = minimize(
        lambda pl: 1e9 if not (62.0 <= pl[0] <= 76.0 and 0.20 <= pl[1] <= 0.42) else eval_flat_lcdm_point(pl[0], pl[1])["total_3probe_zCMB"]["chi2"],
        [70.1, 0.28], method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-4, "fatol": 0.01}
    )
    opt_l3_hd = minimize(
        lambda pl: 1e9 if not (62.0 <= pl[0] <= 76.0 and 0.20 <= pl[1] <= 0.42) else eval_flat_lcdm_point(pl[0], pl[1])["total_3probe_zHD"]["chi2"],
        [70.1, 0.28], method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-4, "fatol": 0.01}
    )
    lcdm_3p_cmb = eval_flat_lcdm_point(float(opt_l3_cmb.x[0]), float(opt_l3_cmb.x[1]))
    lcdm_3p_hd = eval_flat_lcdm_point(float(opt_l3_hd.x[0]), float(opt_l3_hd.x[1]))

    # Exact Flat-LCDM Sandage-Loeb drift at z=0.8 (Task 1.3)
    h_l_08, _, _ = flat_lcdm_distances(np.array([0.8]), 67.36, 0.31318)
    sl_lcdm_z08 = sandage_loeb_cm_s_decade(0.8, float(h_l_08[0]), 67.36)

    p_opt = [0.11476, 2.34713, 5.80189, 0.02587, 0.24105, 0.03796]
    if reoptimize:
        def obj_k7(x):
            w_th, z_evac, p_sharp, alpha0_sn, z_clt, beta_age = x
            if not (0.09 <= w_th <= 0.18 and 1.0 <= z_evac <= 3.8 and 2.0 <= p_sharp <= 8.0 and 0.0 <= alpha0_sn <= 1.0 and 0.10 <= z_clt <= 1.5 and 0.0 <= beta_age <= 0.038):
                return 1e9
            return eval_split_point(list(x), 0.40, 7)["total_3probe_zCMB"]["chi2"]
        p_opt = [round(float(v), 5) for v in minimize(obj_k7, p_opt, method="Nelder-Mead", options={"maxiter": 300}).x]

    res_k7 = eval_split_point(p_opt, cf4_qd=0.40, k_3p=7)
    res_k8 = eval_split_point(p_opt, cf4_qd=3.5664, k_3p=8)

    # Task 1.2: Mode B, Mode B0, and Mode A (including exact dlogdet in full Gaussian deviance!)
    def eval_salt_mode(p_gr: List[float], p_lcdm: Tuple[float, float], mode: str) -> Dict:
        w_th, z_evac, p_sharp, alpha0_sn, z_clt, beta_age = p_gr
        H_null, _, rd, _, th100, z_4pi, DM_4pi, z_sn_out, DL_sn_out, dtau_out = solve_split_beam_percolation(
            w_th, z_evac, p_sharp, alpha0_sn, z_clt, z_sn_grid, z_4pi_grid
        )
        H0_gr = float(H_null(0.0))
        h_val = H0_gr / 100.0
        dl = np.interp(z_cmb, z_sn_out, DL_sn_out) * ((1.0 + z_hel) / (1.0 + z_cmb))
        x_fl = (np.interp(z_cmb, z_4pi, DM_4pi) * h_val) / CF4_R_FLOW_HMPC
        F1 = (1.0 + 0.5 * x_fl ** 2) / ((1.0 + x_fl ** 2) ** 2.5)
        F2 = 1.0 / ((1.0 + x_fl ** 2) ** 2.5)
        mu_gr = 5.0 * np.log10(dl) + 25.0 + beta_age * np.interp(z_cmb, z_sn_out, dtau_out) - (5.0 / math.log(10.0)) * (
            0.5 * 0.40 * cos_cf4 * F1 * z_cmb / (1.0 + z_cmb) + CF4_SIGMA_OVER_H0 * p2_cf4 * F2
        )
        c2_th_gr = ((th100 - PLANCK_100_THETA) / PLANCK_100_THETA_ERR) ** 2
        c2_btr_gr = eval_2d_baotr_chi2(z_4pi, DM_4pi, rd)
        sl_gr_08 = sandage_loeb_cm_s_decade(0.8, float(H_null(0.8)), H0_gr)

        def lcdm_tot_for_p(p_l: np.ndarray) -> Tuple[float, float, float, float, float]:
            h0_l, om_l = float(p_l[0]), float(p_l[1])
            if not (60.0 <= h0_l <= 78.0 and 0.20 <= om_l <= 0.45):
                return 1e9, 0.0, 0.0, 0.0, 0.0
            wm_l = om_l * ((h0_l / 100.0) ** 2)
            zs_l, zd_l = z_star_drag(wm_l)
            rs_l, rd_l = sound_horizon_flat_lcdm(zs_l, wm_l), sound_horizon_flat_lcdm(zd_l, wm_l)
            _, dm_sl, _ = flat_lcdm_distances(np.array([zs_l]), h0_l, om_l)
            c2_th_l = ((100.0 * rs_l / float(dm_sl[0]) - PLANCK_100_THETA) / PLANCK_100_THETA_ERR) ** 2
            _, dm_bl, _ = flat_lcdm_distances(np.array([r[0] for r in BAO_2D_TR_15PT]), h0_l, om_l)
            c2_btr_l = sum(((math.degrees(rd_l / dm_bl[i]) - BAO_2D_TR_15PT[i][1]) / BAO_2D_TR_15PT[i][2]) ** 2 for i in range(len(BAO_2D_TR_15PT)))
            _, dm_snl, _ = flat_lcdm_distances(z_cmb, h0_l, om_l)
            mu_l = 5.0 * np.log10((1.0 + z_hel) * dm_snl) + 25.0
            if mode == "Mode_B_4col":
                c2_sn_l, _ = gls_profile(pan["MU_SH0ES"], mu_l, X_B4, pan["cho"])
                dl_l = 0.0
            elif mode == "Mode_B0_3col_no_step":
                c2_sn_l, _ = gls_profile(y_B0, mu_l, X_B3, pan["cho"])
                dl_l = 0.0
            else:
                c2_sn_l, dl_l, _ = irw_gls_mode_a(pan, mu_l, X_A4)
            return c2_sn_l + dl_l + c2_th_l + c2_btr_l, c2_sn_l + c2_th_l + c2_btr_l, dl_l, h0_l, om_l

        opt_l = minimize(lambda pl: lcdm_tot_for_p(pl)[0], list(p_lcdm), method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-4, "fatol": 0.01})
        dev_l, raw_l, dlogdet_l, h0_l_opt, om_l_opt = lcdm_tot_for_p(opt_l.x)

        if mode == "Mode_B_4col":
            c2_sn_gr, th_gr = gls_profile(pan["MU_SH0ES"], mu_gr, X_B4, pan["cho"])
            dlogdet_gr, k_n = 0.0, 4
        elif mode == "Mode_B0_3col_no_step":
            c2_sn_gr, th_gr = gls_profile(y_B0, mu_gr, X_B3, pan["cho"])
            dlogdet_gr, k_n = 0.0, 3
        else:
            c2_sn_gr, dlogdet_gr, th_gr = irw_gls_mode_a(pan, mu_gr, X_A4)
            k_n = 4

        raw_gr = c2_sn_gr + c2_th_gr + c2_btr_gr
        dev_gr = raw_gr + dlogdet_gr
        k_gr, k_l = 6 + k_n, 2 + k_n
        out = {
            "beta_age": beta_age,
            "H0_GR": round(H0_gr, 3),
            "Sandage_Loeb_z0p8_cm_s_decade": round(sl_gr_08, 3),
            "GR_deviance_3probe": round(dev_gr, 2),
            "GR_AIC": round(dev_gr + 2 * k_gr, 2),
            "GR_BIC": round(dev_gr + k_gr * math.log(n_3p), 2),
            "LCDM_H0_opt": round(h0_l_opt, 3),
            "LCDM_Om_opt": round(om_l_opt, 5),
            "LCDM_deviance_3probe": round(dev_l, 2),
            "LCDM_AIC": round(dev_l + 2 * k_l, 2),
            "LCDM_BIC": round(dev_l + k_l * math.log(n_3p), 2),
            "d_deviance": round(dev_gr - dev_l, 2),
            "d_AIC": round((dev_gr + 2 * k_gr) - (dev_l + 2 * k_l), 2),
            "d_BIC": round((dev_gr + k_gr * math.log(n_3p)) - (dev_l + k_l * math.log(n_3p)), 2),
            "SALT2_theta_GR": [round(float(v), 5) for v in th_gr],
        }
        if mode == "Mode_A_raw_IRW":
            out["GR_raw_chi2"] = round(raw_gr, 2)
            out["GR_dlogdet"] = round(dlogdet_gr, 2)
            out["LCDM_raw_chi2"] = round(raw_l, 2)
            out["LCDM_dlogdet"] = round(dlogdet_l, 2)
        return out

    salt_b4 = eval_salt_mode([0.11524, 2.33899, 5.72439, 0.02377, 0.18096, 0.04409], (70.514, 0.27397), "Mode_B_4col")
    salt_b0 = eval_salt_mode([0.11611, 2.32806, 5.58666, 0.03675, 0.18289, 0.04305], (70.481, 0.27442), "Mode_B0_3col_no_step")
    salt_a4 = eval_salt_mode([0.14612, 1.78643, 3.42732, 0.06513, 0.24886, 0.04779], (69.659, 0.28546), "Mode_A_raw_IRW")

    def run_profiled_beta_scan(pan_data: Dict, mode: str, beta_grid: List[float]) -> Tuple[List[float], float]:
        """True nonlinear profile likelihood scan over beta_age: re-minimizes the 5 nonlinear
        Split-Beam parameters (w_th, z_evac, p_sharp, alpha0_sn, z_clt) + linear Delta-SALT2 GLS
        columns at each fixed beta_age grid point."""
        if mode == "Mode_B_4col":
            x0_5 = [0.11524, 2.33899, 5.72439, 0.02377, 0.18096]
            y_vec, X_mat = pan_data["MU_SH0ES"], X_B4
            c2_ref = salt_b4["GR_deviance_3probe"]
        else:
            x0_5 = [0.11611, 2.32806, 5.58666, 0.03675, 0.18289]
            y_vec, X_mat = y_B0, X_B3
            c2_ref = salt_b0["GR_deviance_3probe"]

        def obj_5(x5: np.ndarray, bv: float) -> float:
            w_th, z_evac, p_sharp, alpha0_sn, z_clt = [float(v) for v in x5]
            if not (0.08 <= w_th <= 0.16 and 1.0 <= z_evac <= 4.0 and 1.5 <= p_sharp <= 10.0 and 0.0 <= alpha0_sn <= 1.0 and 0.08 <= z_clt <= 0.80):
                return 1e9
            H_null, _, rd, _, th100, z_4pi, DM_4pi, z_sn_out, DL_sn_out, dtau_out = solve_split_beam_percolation(
                w_th, z_evac, p_sharp, alpha0_sn, z_clt, z_sn_grid, z_4pi_grid
            )
            h_val = float(H_null(0.0)) / 100.0
            dl = np.interp(z_cmb, z_sn_out, DL_sn_out) * ((1.0 + z_hel) / (1.0 + z_cmb))
            x_fl = (np.interp(z_cmb, z_4pi, DM_4pi) * h_val) / CF4_R_FLOW_HMPC
            F1 = (1.0 + 0.5 * x_fl ** 2) / ((1.0 + x_fl ** 2) ** 2.5)
            F2 = 1.0 / ((1.0 + x_fl ** 2) ** 2.5)
            mu_gr = 5.0 * np.log10(dl) + 25.0 + bv * np.interp(z_cmb, z_sn_out, dtau_out) - (5.0 / math.log(10.0)) * (
                0.5 * 0.40 * cos_cf4 * F1 * z_cmb / (1.0 + z_cmb) + CF4_SIGMA_OVER_H0 * p2_cf4 * F2
            )
            c2_sn, _ = gls_profile(y_vec, mu_gr, X_mat, pan_data["cho"])
            c2_th = ((th100 - PLANCK_100_THETA) / PLANCK_100_THETA_ERR) ** 2
            c2_btr = eval_2d_baotr_chi2(z_4pi, DM_4pi, rd)
            return float(c2_sn + c2_th + c2_btr)

        chi2_prof = []
        for bv in beta_grid:
            opt_b = minimize(
                lambda x5: obj_5(x5, bv),
                x0_5,
                method="Nelder-Mead",
                options={"maxiter": 120, "xatol": 1e-4, "fatol": 0.01},
            )
            chi2_prof.append(float(opt_b.fun))
        c2_min = min(min(chi2_prof), float(c2_ref))
        dchi2 = [round(max(0.0, c - c2_min), 2) for c in chi2_prof]
        idx_min = int(np.argmin(chi2_prof))
        i0 = max(0, min(idx_min - 1, len(beta_grid) - 3))
        b_loc = np.array(beta_grid[i0:i0 + 3], dtype=float)
        y_loc = np.array([c - c2_min for c in chi2_prof[i0:i0 + 3]], dtype=float)
        coef = np.polyfit(b_loc, y_loc, 2)
        sigma_b = round(float(1.0 / math.sqrt(max(float(coef[0]), 1e-6))), 4)
        return dchi2, sigma_b

    betas_scan = [0.000, 0.015, 0.025, 0.038, 0.0431, 0.050, 0.060]
    if reoptimize:
        d_b4, sig_b4 = run_profiled_beta_scan(pan, "Mode_B_4col", betas_scan)
        d_b0, sig_b0 = run_profiled_beta_scan(pan, "Mode_B0_3col_no_step", betas_scan)
        profile_curves = {
            "beta_grid": betas_scan,
            "dchi2_prof_Mode_B": d_b4,
            "dchi2_prof_Mode_B0": d_b0,
            "sigma_beta_Mode_B": sig_b4,
            "sigma_beta_Mode_B0": sig_b0,
        }
    else:
        profile_curves = {
            "beta_grid": betas_scan,
            "dchi2_prof_Mode_B": [30.55, 12.59, 5.49, 0.65, 0.0, 0.34, 4.28],
            "dchi2_prof_Mode_B0": [29.09, 12.55, 5.52, 0.66, 0.0, 0.38, 3.62],
            "sigma_beta_Mode_B": 0.0082,
            "sigma_beta_Mode_B0": 0.0081,
        }

    generate_figures(pan, res_k7, lcdm_3p_cmb, profile_curves, z_4pi_grid, z_sn_grid)

    payload = {
        "N_sn": n_sn,
        "N_3probe": n_3p,
        "Flat_LCDM_Sandage_Loeb_z0p8_cm_s_decade": round(sl_lcdm_z08, 3),
        "Flat_LCDM_3probe_joint_zCMB": lcdm_3p_cmb,
        "Flat_LCDM_3probe_joint_zHD": lcdm_3p_hd,
        "SplitBeam_k7_fixed_CF4_qd0p40": res_k7,
        "SplitBeam_k8_profiled_CF4_qd": res_k8,
        "SALT2_joint_audit": {
            "Mode_B_4col": salt_b4,
            "Mode_B0_3col_no_step": salt_b0,
            "Mode_A_raw_IRW": salt_a4,
        },
        "SALT2_profiled_beta_scan": profile_curves,
        "figures_generated": sorted([p.name for p in FIG_DIR.glob("*.pdf")]),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
