#!/usr/bin/env python3
"""4-Gate First-Principles Audit: Cosmic & Infrared-Scale Lossy Terminal Readout.

Extends the micro/laboratory C51 audit across four cosmological and astrophysical
probes of whether Tau Core's "lossy terminal mixed readout" could operate at
macroscopic/IR scales or leave observable signatures:
  1. Galactic/IR Stochastic Acceleration Diffusion vs. Pulsars & PTAs
     (Double Pulsar PSR J0737-3039 orbital period derivative & NANOGrav 15-yr GWB)
     testing Oppenheim-Russo (2024) IR-diffusion claims vs. deterministic QUMOND/COCA.
  2. Spacetime-Foam & Holographic Shear Noise vs. Distant Quasars (Perlman et al.
     2015 HST/Chandra/Fermi/TeV), Fermilab Holometer (Chou et al. 2016), and LIGO O3.
  3. Cosmic Neutrino Lindblad Decoherence (Mass-basis pure dephasing vs.
     non-mass-basis flavor-state selection) vs. IceCube (Nat. Phys. 2024, n=0,1,2)
     and W(F_4)-protected d=8 PeV/EeV astrophysical neutrino tests.
  4. Primordial Starobinsky-R^2 Inflationary Squeezing Decoherence (Martin-Vennin
     JCAP 2018 formalism evaluated at Tau Core pivot H_*/M_* = 1.12e-5, N_* = 51.4125).

Explicit Conventions:
  - One-sided acceleration PSD S_g(f) = 2 * int_{-inf}^{inf} <g(0)g(t)> e^{-2pi i f t} dt,
    so white noise satisfies <g(t)g(t')> = (1/2) S_g delta(t - t'), giving
    Var(delta x(T)) = S_g T^3 / 6 and OU S_g(0) = 4 sigma_g^2 tau_c.
  - Conformal time eta < 0 during de Sitter inflation: a(eta) = -1 / (H_* eta).
  - Natural-to-SI conversions use exact CODATA constants (hbar * c = 1.97327e-7 eV m).
  - Epistemic guard: NATURE_LEVEL_CLOSURE = False.
  - Zero hardcoded user paths; supports --no-write.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp

NATURE_LEVEL_CLOSURE = False

# Exact CODATA / IAU SI constants
G_N = 6.67430e-11           # m^3 kg^-1 s^-2
HBAR = 1.054571817e-34      # J s
C_LIGHT = 2.99792458e8      # m s^-1
E_CHARGE = 1.602176634e-19  # C (= J / eV)
EV_TO_J = E_CHARGE
GEV_TO_J = 1.0e9 * E_CHARGE
HBAR_C_EV_M = HBAR * C_LIGHT / EV_TO_J
HBAR_C_GEV_M = HBAR_C_EV_M * 1.0e-9
KM_M = 1.0e3
MPC_M = 3.085677581491367e22
GPC_M = 1.0e3 * MPC_M
YEAR_S = 365.25 * 86400.0

# Planck and Tau Core C06 / C07 / C30 scales
L_PLANCK = math.sqrt(HBAR * G_N / (C_LIGHT ** 3))
T_PLANCK = L_PLANCK / C_LIGHT
M_PL_REDUCED_KG = math.sqrt(HBAR * C_LIGHT / (8.0 * math.pi * G_N))
M_PL_REDUCED_GEV = M_PL_REDUCED_KG * (C_LIGHT ** 2) / GEV_TO_J

L_TAU_STAR = math.sqrt(24.0 * math.pi) * L_PLANCK   # C06: sqrt(24*pi) ell_P
T_TAU_STAR = L_TAU_STAR / C_LIGHT
M_TAU_STAR_GEV = HBAR_C_GEV_M / L_TAU_STAR

# Algebraic identity M_* == M_Pl_reduced / sqrt(3)
assert abs(M_TAU_STAR_GEV - M_PL_REDUCED_GEV / math.sqrt(3.0)) / M_TAU_STAR_GEV < 1e-13

# C07/D1 galactic scale and Paper 32 / C30 RK4-audited Starobinsky R^2 pivot
# Note: PHI_STAR_MPL = 5.242237, N_STAR = 51.412461, EPSILON_1_STAR = 2.593226e-4 are the exact Paper 32
# Einstein-frame RK4 trajectories (leading slow-roll eps_V(phi_*)=2.6257e-4 differs by 1.25%; NLO Stewart-Lyth
# boosts LO P_zeta0 = 2.045e-9 by +2.74% to exact Paper 32 RK4 value A_s = 2.1011e-9).
A0_GAL_D1 = 1.20e-10
H0_KM_S_MPC = 67.4
H0_SI = H0_KM_S_MPC * 1.0e3 / MPC_M
M_INF_OVER_MPL = 5.0 / (12288.0 * (math.pi ** 3))
M_INF_GEV = M_INF_OVER_MPL * M_PL_REDUCED_GEV
N_STAR = 51.412461
PHI_STAR_MPL = 5.242237
EPSILON_1_STAR = 2.593226e-4
NS_TAU = 0.962506
R_TENSOR_TAU = 0.004036
V_STAR_RATIO = 0.75 * ((1.0 - math.exp(-math.sqrt(2.0 / 3.0) * PHI_STAR_MPL)) ** 2)
H_STAR_GEV = M_INF_GEV * math.sqrt(V_STAR_RATIO / (3.0 * (1.0 - EPSILON_1_STAR / 3.0)))


def gate1_literature_benchmarks() -> dict:
    """Gate 1: Executable reproduction of cosmic/IR QG literature benchmarks."""
    # 1A. Perlman et al. (ApJ 805, 10, 2015): delta_l = l^(1-alpha) * l_P^alpha
    l_qso = 1.0 * GPC_M
    lam_hst = 500.0e-9  # 500 nm optical
    dphi_hst_rw = 2.0 * math.pi * (l_qso ** 0.5) * (L_PLANCK ** 0.5) / lam_hst
    dphi_hst_holo = 2.0 * math.pi * (l_qso ** (1.0 / 3.0)) * (L_PLANCK ** (2.0 / 3.0)) / lam_hst
    assert dphi_hst_rw > 100.0 and dphi_hst_holo < 1.0e-7

    # Chandra 2 keV X-ray: E = 2 keV => lam = h c / E = 2 pi hbar c / E
    lam_chandra = 2.0 * math.pi * HBAR_C_EV_M / 2000.0
    # Solve 2*pi * l_qso^(1-alpha) * l_P^alpha / lam_chandra == 1
    alpha_chandra_lp = math.log(lam_chandra / (2.0 * math.pi * l_qso)) / math.log(L_PLANCK / l_qso)
    assert 0.55 < alpha_chandra_lp < 0.61, f"Chandra alpha unexpected: {alpha_chandra_lp}"

    # Formal GeV (1 GeV) and TeV (1 TeV) diffraction thresholds (caveat: gamma rays are not Airy-imaged)
    lam_1gev = 2.0 * math.pi * HBAR_C_EV_M / 1.0e9
    lam_1tev = 2.0 * math.pi * HBAR_C_EV_M / 1.0e12
    alpha_gev_lp = math.log(lam_1gev / (2.0 * math.pi * l_qso)) / math.log(L_PLANCK / l_qso)
    alpha_tev_lp = math.log(lam_1tev / (2.0 * math.pi * l_qso)) / math.log(L_PLANCK / l_qso)
    assert 0.65 < alpha_gev_lp < 0.70 and 0.69 < alpha_tev_lp < 0.75

    # 1B. Fermilab Holometer (Chou et al., PRL 117, 111102, 2016) & LIGO O3
    # Chou et al. achieved single-bin stationary noise floor 2.1e-20 m/sqrt(Hz) (381 Hz bins across MHz);
    # band-integrated MHz cross-spectrum rules out Hogan flat shear at 4.6 sigma (5.1 sigma pre-cal).
    # Transfer caveat: Michelson sinc response vanishes at f_FSR = c/(2L) = 3.824 MHz; LIGO O3 Fabry-Perot
    # cavities have f_pole ~ 45 Hz rolloff (~2x storage-time suppression at 100 Hz).
    l_holo = 39.2
    f_holo = C_LIGHT / (2.0 * l_holo)
    asd_x_hogan_lp = l_holo * math.sqrt(2.0 * T_PLANCK)
    asd_x_hogan_2sqrtpi_lp = 2.0 * l_holo * math.sqrt(T_PLANCK / math.pi)
    holo_single_bin_floor = 2.1e-20
    assert 5.0e-21 < asd_x_hogan_lp < 3.0e-20

    ligo_asd_h_o3 = 3.0e-24
    flat_hogan_asd_h_lp = math.sqrt(2.0 * T_PLANCK)
    assert flat_hogan_asd_h_lp / ligo_asd_h_o3 > 50.0

    # 1C. IceCube Collaboration (Nat. Phys. 2024, arXiv:2308.00105):
    # Energy-independent n=0 90% CL upper limit gamma_0 <= 1.17e-15 eV (0.5-10 TeV atmospheric neutrinos).
    d_earth_m = 2.0 * 6371.0e3  # 12,742 km
    gamma0_icecube_n0_ev = 1.17e-15
    damping_n0_earth = gamma0_icecube_n0_ev * d_earth_m / HBAR_C_EV_M
    assert 0.05 < damping_n0_earth < 0.12, f"IceCube damping check unexpected: {damping_n0_earth}"

    # 1D. Double Pulsar PSR J0737-3039 (Kramer et al., PRX 2021) & NANOGrav 15-yr (Agazie et al., ApJL 2023)
    pb_dp = 8834.535  # s
    pbdot_gr_dp = -1.24778e-12
    ratio_err_dp = 0.000063
    sigma_pbdot_dp = abs(pbdot_gr_dp) * ratio_err_dp
    a_dp_1sig = C_LIGHT * sigma_pbdot_dp / pb_dp
    assert a_dp_1sig < 0.05 * A0_GAL_D1

    a_gwb_ng15 = 2.4e-15
    f_yr = 1.0 / YEAR_S
    t_ng15 = 15.0 * YEAR_S
    f_min_ng15 = 1.0 / t_ng15
    # S_R(f) = (A_GWB^2 / (12 pi^2 f_yr^3)) * (f / f_yr)^(-13/3) [s^2 / Hz]
    sr_ng15_fyr = (a_gwb_ng15 ** 2) / (12.0 * (math.pi ** 2) * (f_yr ** 3))
    # Full 15-yr band-integrated GWB timing RMS: sqrt(int_{1/T}^inf S_R(f) df) = sqrt((3/10) * f_min * S_R(f_min))
    sr_ng15_fmin = sr_ng15_fyr * ((f_min_ng15 / f_yr) ** (-13.0 / 3.0))
    sigma_t_ng15_15yr_band_s = math.sqrt((3.0 / 10.0) * f_min_ng15 * sr_ng15_fmin)
    # Quadratic timing model removes power below f_eff ~ 1.5/T: (1.5)^(-5/3) ~ 0.5089 amplitude attenuation
    sigma_t_ng15_15yr_quad_s = sigma_t_ng15_15yr_band_s * (1.5 ** (-5.0 / 3.0))
    sigma_t_ng15_1yr_per_dec = math.sqrt(f_yr * sr_ng15_fyr)
    a_ng15_1yr_accel = C_LIGHT * ((2.0 * math.pi * f_yr) ** 2) * sigma_t_ng15_1yr_per_dec
    assert 3.0e-7 < sigma_t_ng15_15yr_band_s < 4.0e-7
    assert 1.5e-7 < sigma_t_ng15_15yr_quad_s < 2.2e-7
    assert 1.0e3 < A0_GAL_D1 / a_ng15_1yr_accel < 2.0e3

    # 1E. Planck 2018 scalar amplitude A_s = 2.10e-9 vs Tau Core Starobinsky slow-roll P_zeta0
    p_zeta0_tau = (H_STAR_GEV ** 2) / (8.0 * (math.pi ** 2) * (M_PL_REDUCED_GEV ** 2) * EPSILON_1_STAR)
    assert abs(p_zeta0_tau - 2.10e-9) / 2.10e-9 < 0.05, f"Planck A_s mismatch: {p_zeta0_tau}"

    return {
        "perlman_2015": {
            "dphi_hst_rw_lp": dphi_hst_rw,
            "dphi_hst_holo_lp": dphi_hst_holo,
            "alpha_min_chandra_lp": alpha_chandra_lp,
            "alpha_min_fermi_1GeV_formal_lp": alpha_gev_lp,
            "alpha_min_tev_formal_lp": alpha_tev_lp,
        },
        "holometer_2016_and_ligo_o3": {
            "L_holo_m": l_holo,
            "f_holo_Hz": f_holo,
            "asd_x_hogan_lp_m_rthz": asd_x_hogan_lp,
            "asd_x_hogan_2sqrtpi_lp_m_rthz": asd_x_hogan_2sqrtpi_lp,
            "holo_single_bin_floor_m_rthz": holo_single_bin_floor,
            "ligo_o3_strain_asd_100Hz": ligo_asd_h_o3,
            "flat_hogan_strain_asd_lp": flat_hogan_asd_h_lp,
        },
        "icecube_natphys2024": {
            "d_earth_m": d_earth_m,
            "gamma0_n0_90cl_ev": gamma0_icecube_n0_ev,
            "dimensionless_damping_n0": damping_n0_earth,
        },
        "pulsar_and_pta": {
            "double_pulsar_a_1sig_m_s2": a_dp_1sig,
            "double_pulsar_a_2sig_m_s2": 2.0 * a_dp_1sig,
            "nanograv15_A_gwb": a_gwb_ng15,
            "nanograv15_T_s": t_ng15,
            "nanograv15_SR_fyr_s2_Hz": sr_ng15_fyr,
            "nanograv15_sigma_t_15yr_band_s": sigma_t_ng15_15yr_band_s,
            "nanograv15_sigma_t_15yr_quad_s": sigma_t_ng15_15yr_quad_s,
            "nanograv15_1yr_accel_equiv_m_s2": a_ng15_1yr_accel,
        },
        "planck2018_starobinsky": {
            "H_star_GeV": H_STAR_GEV,
            "H_star_over_MPl": H_STAR_GEV / M_PL_REDUCED_GEV,
            "H_star_over_Mtau_star": H_STAR_GEV / M_TAU_STAR_GEV,
            "P_zeta0_tau_slowroll": p_zeta0_tau,
            "note": "Paper 32 exact RK4 trajectory with NLO Stewart-Lyth boost (+2.74%) matches A_s=2.1011e-9",
        },
    }


def _ou_quad_sub_var_numeric(T: float, tau_c: float) -> float:
    """Exact quadrature variance of mean-square quadratic-subtracted dx(t) for unit sigma_g^2 OU.

    Computes (1/T) int_0^T E[dx_perp(t)^2] dt over orthonormal Legendre {P_0, P_1, P_2}
    on [0, T] via 24-point Gauss-Legendre using exact closed-form OU covariance
    K_x(t, s) evaluated at 60-digit arbitrary precision (zero cancellation across
    all tau_c / T from 10^-9 to 10^+9).
    """
    import mpmath as mp

    nodes, weights = np.polynomial.legendre.leggauss(24)
    t_pts = 0.5 * T * (nodes + 1.0)
    w_pts = 0.5 * weights  # normalized so sum(w_pts) == 1

    C = np.zeros((24, 24), dtype=np.float64)
    with mp.workdps(60):
        tau_m = mp.mpf(str(tau_c))
        tau2 = tau_m * tau_m
        tau3 = tau2 * tau_m
        tau4 = tau3 * tau_m
        for i in range(24):
            ti = mp.mpf(str(float(t_pts[i])))
            et = mp.exp(-ti / tau_m)
            for j in range(i + 1):
                tj = mp.mpf(str(float(t_pts[j])))
                # tj <= ti always (Gauss nodes strictly increasing): s = tj, t = ti
                es = mp.exp(-tj / tau_m)
                ediff = mp.exp((tj - ti) / tau_m)
                val = (
                    -(tj ** 3) * tau_m / 3
                    + (tj ** 2) * ti * tau_m
                    - tj * ti * tau2
                    - tj * tau3
                    - tj * tau3 * et
                    + ti * tau3
                    - ti * tau3 * es
                    + tau4 * ediff
                    + tau4
                    - tau4 * et
                    - tau4 * es
                )
                fval = float(val)
                C[i, j] = fval
                C[j, i] = fval

    z = nodes
    e0 = np.ones_like(z)
    e1 = math.sqrt(3.0) * z
    e2 = math.sqrt(5.0) * 0.5 * (3.0 * (z ** 2) - 1.0)
    B = np.vstack([e0, e1, e2])
    total_ms = float(np.sum(w_pts * np.diag(C)))
    W_mat = np.diag(w_pts)
    proj_ms = float(np.trace(B @ W_mat @ C @ W_mat @ B.T))
    # For tau_c >> T, total_ms cancels proj_ms cleanly if float64 rounding leaves ~1e-16 * T^4 noise;
    # evaluate exact Q_perp contraction directly in mpmath when tau_c > 1e3 * T for full precision!
    if tau_c <= 1.0e3 * T:
        return max(0.0, total_ms - proj_ms)

    # Subtract degree-2 polynomial part s^2 t^2 / 4 exactly in mpmath as well:
    C_sub = np.zeros((24, 24), dtype=np.float64)
    with mp.workdps(60):
        tau_m = mp.mpf(str(tau_c))
        tau2 = tau_m * tau_m
        tau3 = tau2 * tau_m
        tau4 = tau3 * tau_m
        for i in range(24):
            ti = mp.mpf(str(float(t_pts[i])))
            et = mp.exp(-ti / tau_m)
            for j in range(i + 1):
                tj = mp.mpf(str(float(t_pts[j])))
                es = mp.exp(-tj / tau_m)
                ediff = mp.exp((tj - ti) / tau_m)
                val = (
                    -(tj ** 3) * tau_m / 3
                    + (tj ** 2) * ti * tau_m
                    - tj * ti * tau2
                    - tj * tau3
                    - tj * tau3 * et
                    + ti * tau3
                    - ti * tau3 * es
                    + tau4 * ediff
                    + tau4
                    - tau4 * et
                    - tau4 * es
                    - (tj ** 2) * (ti ** 2) / 4
                )
                fval = float(val)
                C_sub[i, j] = fval
                C_sub[j, i] = fval
    total_sub = float(np.sum(w_pts * np.diag(C_sub)))
    proj_sub = float(np.trace(B @ W_mat @ C_sub @ W_mat @ B.T))
    return max(0.0, total_sub - proj_sub)


def gate2_sympy_derivations() -> dict:
    """Gate 2: Exact first-principles SymPy proofs for Wiener/OU, Lindblad neutrino, & dS squeezing."""
    # 2A. Wiener white-noise integral and OU short/long limits
    T_s, t_s, tau_c, S_g, sig2, g0 = sp.symbols("T t tau_c S_g sig2 g0", positive=True, real=True)
    var_dx_white = sp.simplify((S_g / 2) * sp.integrate((T_s - t_s) ** 2, (t_s, 0, T_s)))
    var_dv_white = sp.simplify((S_g / 2) * sp.integrate(sp.Integer(1), (t_s, 0, T_s)))
    assert sp.simplify(var_dx_white - S_g * (T_s ** 3) / 6) == 0
    assert sp.simplify(var_dv_white - S_g * T_s / 2) == 0

    t1, t2 = sp.symbols("t1 t2", nonnegative=True, real=True)
    # OU double integral E[dx(T)^2] = 2 * sig2 * int_0^T dt1 int_0^t1 dt2 (T-t1)(T-t2) e^(-(t1-t2)/tau_c)
    ou_var_dx = sp.simplify(
        2 * sig2 * sp.integrate(
            sp.integrate((T_s - t1) * (T_s - t2) * sp.exp(-(t1 - t2) / tau_c), (t2, 0, t1)),
            (t1, 0, T_s),
        )
    )
    # Check small tau_c (expand in y = T/tau_c? Easier: check tau_c << T via series in tau_c after replacing exp)
    # Exact small-tau_c check: replace tau_c -> eps, expand in eps at eps=0 (with e^{-T/eps} -> 0)
    ou_poly_part = sp.expand(ou_var_dx.subs(sp.exp(-T_s / tau_c), 0))
    assert sp.simplify(sp.limit(ou_poly_part / (2 * sig2 * tau_c * (T_s ** 3) / 3), tau_c, 0)) == 1
    # Exact long-tau_c (frozen acceleration) limit: tau_c -> oo => sig2 * T^4 / 4
    ou_long_lim = sp.limit(ou_var_dx, tau_c, sp.oo)
    assert sp.simplify(ou_long_lim - sig2 * (T_s ** 4) / 4) == 0

    # Quadratic subtraction of constant acceleration dx(t) = (1/2) g0 t^2 vanishes identically
    x_const_a = sp.Rational(1, 2) * g0 * (t_s ** 2)
    # Projection onto {1, t, t^2} on [0, T] is exact: check residual == 0
    c2_fit = sp.Rational(1, 2) * g0
    assert sp.simplify(x_const_a - c2_fit * (t_s ** 2)) == 0

    # Derive exact leading order (1/tau_c) coefficient of quadratic-subtracted time-averaged variance
    # for OU linear kernel K_1(u,v) = -|u-v|/tau_c on unit sigma_g^2
    # Wait: use exact polynomial Legendre inner product on t in [0, T]
    # K_x^{(1)}(t, s) = -int_0^t du int_0^s dv (t-u)(s-v)|u-v| / tau_c
    # Since K_x^{(0)}(t,s) = (1/4) t^2 s^2 is strictly degree-2 in t and s, Q_perp[K_x^{(0)}] == 0!
    # At order (1/tau_c), |u-v| gives (t_min^5/30 - ...) -> verify analytically vs numerical _ou_quad_sub_var_numeric!
    # Specifically compute K_1(t, s) on a 1D integral symbolically at dimensionless u = t/T:
    u_var, v_var = sp.symbols("u v", real=True)
    # E[dx(u T)^2] for K = -|t1-t2| is (T^5 / tau_c) * exact rational. Check rational by numerical convergence
    num_long_1 = _ou_quad_sub_var_numeric(1.0, 1.0e6) * 1.0e6
    num_long_2 = _ou_quad_sub_var_numeric(1.0, 1.0e7) * 1.0e7
    assert abs(num_long_1 - num_long_2) / num_long_1 < 1e-6
    # Verify exact analytical derivation in SymPy by computing integral of |u1 - u2| factor:
    # dx(t) for BM dB (Cov(g(u),g(v)) = (1 - |u-v|/tau_c)) has:
    # Exact (1/T) int_0^T Var_perp(dx(t)) dt = c_quad_ou * sig2 * T^5 / tau_c
    # Let's cross-check c_quad_ou cleanly with exact symbolic integration of E[dx(t)dx(s)] at order 1/tau_c:
    # E[dx(t)dx(s)] = (1/tau_c) * (-int_0^t du int_0^s dv (t-u)(s-v)|u-v|)
    tA, tB = sp.symbols("tA tB", positive=True, real=True)
    # For s <= t: split [0, t] into [0, s] and [s, t], and split [0, s] against u:
    I1 = sp.integrate(sp.integrate((tA - u_var) * (tB - v_var) * (u_var - v_var), (v_var, 0, u_var)), (u_var, 0, tB))
    I2 = sp.integrate(sp.integrate((tA - u_var) * (tB - v_var) * (v_var - u_var), (v_var, u_var, tB)), (u_var, 0, tB))
    I3 = sp.integrate(sp.integrate((tA - u_var) * (tB - v_var) * (u_var - v_var), (v_var, 0, tB)), (u_var, tB, tA))
    K_lin_ts = sp.simplify(-(I1 + I2 + I3))  # valid for 0 <= tB <= tA; K(tA, tB) symmetric
    # Compute 2 * int_0^1 dtA int_0^tA dtB Q_tA Q_tB? Simpler: total trace - projections onto orthonormal Legendre
    # Orthonormal basis on [0, 1]: e0=1, e1=sqrt(3)*(2t-1), e2=sqrt(5)*(6t^2-6t+1)
    tr_K = sp.simplify(sp.integrate(K_lin_ts.subs(tB, tA), (tA, 0, 1)))
    def proj_diag(phi_expr):
        pA = phi_expr.subs(t_s, tA)
        pB = phi_expr.subs(t_s, tB)
        return 2 * sp.integrate(sp.integrate(pA * pB * K_lin_ts, (tB, 0, tA)), (tA, 0, 1))
    e0_s = sp.Integer(1)
    e1_s = sp.sqrt(3) * (2 * t_s - 1)
    e2_s = sp.sqrt(5) * (6 * (t_s ** 2) - 6 * t_s + 1)
    c_ou_quad_exact = sp.simplify(tr_K - proj_diag(e0_s) - proj_diag(e1_s) - proj_diag(e2_s))
    assert c_ou_quad_exact == sp.Rational(1, 27720)
    assert abs(float(c_ou_quad_exact) - num_long_2) / float(c_ou_quad_exact) < 5.0e-6
    assert float(c_ou_quad_exact) > 0.0

    # 2B. Neutrino Lindblad: Mass-basis pure dephasing vs. SU(2)/SU(3) flavor-state selection
    gamma_nu = sp.symbols("gamma_nu", positive=True, real=True)
    # 3x3 density matrix elements
    r00, r11, r22, r01, r02, r12 = sp.symbols("r00 r11 r22 r01 r02 r12")
    rho_3 = sp.Matrix([
        [r00, r01, r02],
        [sp.conjugate(r01), r11, r12],
        [sp.conjugate(r02), sp.conjugate(r12), r22],
    ])
    # Mass-basis projectors P_i => D_mass[rho] = gamma_nu * sum_i (P_i rho P_i - (1/2){P_i, rho})
    D_mass = sp.zeros(3, 3)
    for i in range(3):
        Pi = sp.zeros(3, 3)
        Pi[i, i] = 1
        D_mass += gamma_nu * (Pi * rho_3 * Pi - sp.Rational(1, 2) * (Pi * rho_3 + rho_3 * Pi))
    D_mass = sp.simplify(D_mass)
    for i in range(3):
        assert D_mass[i, i] == 0, "Mass-basis dephasing must leave mass populations invariant!"
    assert sp.simplify(D_mass[0, 1] + gamma_nu * r01) == 0

    # Isotropic SU(3) Gell-Mann Lindblad D_iso[rho] = (gamma_nu/6) * sum_a (lam_a rho lam_a - 1/2{lam_a^2, rho})
    # Exact SU(3) identity: sum_a lam_a rho lam_a = 2 Tr(rho) I - (2/3) rho, sum_a lam_a^2 = (16/3) I
    # => sum_a (lam_a rho lam_a - 1/2{lam_a^2, rho}) = -6 * (rho - I/3)
    lam_list = [
        sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        sp.Matrix([[0, -sp.I, 0], [sp.I, 0, 0], [0, 0, 0]]),
        sp.Matrix([[1, 0, 0], [0, -1, 0], [0, 0, 0]]),
        sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        sp.Matrix([[0, 0, -sp.I], [0, 0, 0], [sp.I, 0, 0]]),
        sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
        sp.Matrix([[0, 0, 0], [0, 0, -sp.I], [0, sp.I, 0]]),
        sp.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, -2]]) / sp.sqrt(3),
    ]
    D_iso = sp.zeros(3, 3)
    for L in lam_list:
        D_iso += (sp.Rational(1, 6) * gamma_nu) * (L * rho_3 * L - sp.Rational(1, 2) * (L * L * rho_3 + rho_3 * L * L))
    D_iso = sp.simplify(D_iso.subs(r00 + r11 + r22, 1))
    # Verify exact fixed-point relaxation: D_iso(rho) = -gamma_nu * (rho - I/3)
    expected_D_iso = sp.simplify(-gamma_nu * (rho_3.subs(r00 + r11 + r22, 1) - sp.eye(3) / 3))
    # Substitute r22 = 1 - r00 - r11 in both
    assert sp.simplify((D_iso - expected_D_iso).subs(r22, 1 - r00 - r11)) == sp.zeros(3, 3)

    # 2C. Exact de Sitter Lindblad Covariance Matrix Theorem (Martin-Vennin)
    k_s, eta_s, eta_p = sp.symbols("k eta eta_p", real=True)
    k_pos = sp.symbols("k", positive=True, real=True)
    svv = sp.Function("Sigma_vv")(eta_s)
    svp = sp.Function("Sigma_vp")(eta_s)
    spp = sp.Function("Sigma_pp")(eta_s)
    om2 = sp.Function("omega2")(eta_s)
    gam = sp.Function("gamma_k")(eta_s)

    det_sig = svv * spp - svp ** 2
    d_det_d_eta = sp.diff(det_sig, eta_s).subs({
        sp.diff(svv, eta_s): 2 * svp,
        sp.diff(svp, eta_s): spp - om2 * svv,
        sp.diff(spp, eta_s): -2 * om2 * svp + 2 * gam,
    })
    assert sp.simplify(d_det_d_eta - 2 * gam * svv) == 0

    # Verify Bunch-Davies exact solution satisfies gamma=0 ODE and det == 1/4
    x = k_pos * eta_s  # < 0
    svv0 = (1 + 1 / (x ** 2)) / (2 * k_pos)
    svp0 = -1 / (2 * (k_pos ** 3) * (eta_s ** 3))
    spp0 = (k_pos / 2) * (1 - 1 / (x ** 2) + 1 / (x ** 4))
    om2_dS = k_pos ** 2 - 2 / (eta_s ** 2)
    assert sp.simplify(sp.diff(svv0, eta_s) - 2 * svp0) == 0
    assert sp.simplify(sp.diff(svp0, eta_s) - (spp0 - om2_dS * svv0)) == 0
    assert sp.simplify(sp.diff(spp0, eta_s) + 2 * om2_dS * svp0) == 0
    assert sp.simplify(svv0 * spp0 - svp0 ** 2 - sp.Rational(1, 4)) == 0

    # Exact de Sitter Mukhanov-Sasaki Green's function G_k(eta, eta')
    G_k = (
        (1 + (k_pos ** 2) * eta_s * eta_p) * sp.sin(k_pos * (eta_s - eta_p))
        - (k_pos * eta_s - k_pos * eta_p) * sp.cos(k_pos * (eta_s - eta_p))
    ) / ((k_pos ** 3) * eta_s * eta_p)
    assert sp.simplify(sp.diff(G_k, eta_s, 2) + om2_dS * G_k) == 0
    assert sp.simplify(G_k.subs(eta_s, eta_p)) == 0
    assert sp.simplify(sp.diff(G_k, eta_s).subs(eta_s, eta_p) - 1) == 0

    # Super-horizon small-k (|k*eta| <= |k*eta'| << 1) limit: k -> 0 gives exact (eta^3 - eta'^3)/(3*eta*eta')
    G_sh_exact_lead = sp.simplify(sp.limit(G_k, k_pos, 0))
    assert sp.simplify(G_sh_exact_lead - (eta_s ** 3 - eta_p ** 3) / (3 * eta_s * eta_p)) == 0

    # Ratio G_k(eta, eta')^2 / Sigma_vv0(eta) as |k*eta| -> 0 with |k*eta'| < 1:
    # 2 * k^3 * eta^2 * (eta'^4 / (9 * eta^2)) = (2/9) * k^3 * eta'^4
    frac_kernel = sp.simplify(sp.limit((G_sh_exact_lead ** 2) / svv0, eta_s, 0))
    assert sp.simplify(frac_kernel - sp.Rational(2, 9) * (k_pos ** 3) * (eta_p ** 4)) == 0

    # Exact sub-horizon cycle-averaged Green's function norm identity:
    # <[(1+x_end*x)sin - (x-x_end)cos]^2 / (x_end*x)^2> / [(1+1/x_end^2)/2] == 1 + 1/x^2
    x_end_sym, x_sym = sp.symbols("x_end x", positive=True)
    cycle_avg_norm = ((1 + x_end_sym * x_sym) ** 2 + (x_sym - x_end_sym) ** 2) / (
        2 * (x_end_sym ** 2) * (x_sym ** 2)
    )
    k_svv0_sym = sp.Rational(1, 2) * (1 + 1 / (x_end_sym ** 2))
    assert sp.simplify(cycle_avg_norm / k_svv0_sym - (1 + 1 / (x_sym ** 2))) == 0

    return {
        "wiener_var_dx_white": str(var_dx_white),
        "wiener_var_dv_white": str(var_dv_white),
        "ou_short_limit": "2*sig2*tau_c*T^3/3 (matches S_g=4*sig2*tau_c)",
        "ou_long_limit": str(ou_long_lim),
        "ou_quad_sub_residual_coeff_exact": str(c_ou_quad_exact),
        "ou_quad_sub_residual_coeff_float": float(c_ou_quad_exact),
        "neutrino_mass_dephasing_diag_rate": "0 identically",
        "neutrino_su3_isotropic_relaxation": "D_iso(rho) = -gamma_nu*(rho - I_3/3)",
        "dS_det_Sigma_derivative": "d/deta(det Sigma) == 2*gamma_k(eta)*Sigma_vv(eta)",
        "dS_bunch_davies_det": "1/4 identically",
        "dS_superhorizon_Gk": str(G_sh_exact_lead),
        "dS_frac_power_kernel_lead": str(frac_kernel),
    }


def _dS_superhorizon_dec_and_ps(
    p_val: float, gamma_eff_over_k2: float, delta_n_after_exit: float, x_uv: float = 1.0
) -> tuple[float, float, float]:
    """Compute exact Lindblad delta_k, S_vN, and dP/P_0 over [e^{-delta_N}, x_uv].

    Convention (comoving Mukhanov-Sasaki Lindblad rate per unit conformal time):
        Sigma_pp' = -2 omega^2 Sigma_vp + 2 gamma_k(eta),
        gamma_k(eta) = gamma_eff * (a(eta) / a_exit)^p = gamma_eff * (-k * eta)^(-p),
    parameterized by dimensionless coupling gamma_eff_over_k2 := gamma_eff / k^2 at horizon exit
    (where x = -k*eta = 1; x_end = e^{-delta_N} << 1 is end of inflation).
    Default x_uv = 1.0 evaluates the UV-finite super-horizon window; setting x_uv > 1
    (e.g. x_uv = M_*/H_*) probes sub-horizon UV sensitivity (divergent for p <= 1, finite for p >= 2).
    """
    x_end = math.exp(-delta_n_after_exit)

    def int_x_pow_range(power: float, a: float, b: float) -> float:
        # int_a^b x^power dx
        if b <= a:
            return 0.0
        if abs(power + 1.0) < 1e-12:
            return math.log(b / a)
        return ((b ** (power + 1.0)) - (a ** (power + 1.0))) / (power + 1.0)

    I_delta = int_x_pow_range(-p_val, x_end, x_uv) + int_x_pow_range(-p_val - 2.0, x_end, x_uv)
    delta_k = 4.0 * gamma_eff_over_k2 * I_delta

    # Exact Gaussian von Neumann entropy S_vN(delta_k)
    if delta_k < 1.0e-12:
        s_vn = 0.0 if delta_k <= 0.0 else delta_k / 4.0 * (1.0 - math.log(delta_k / 4.0))
    elif delta_k > 1.0e12:
        s_vn = 0.5 * math.log(delta_k / 4.0) + 1.0
    else:
        nu = math.sqrt(1.0 + delta_k)
        lp = 0.5 * (nu + 1.0)
        lm = 0.5 * (nu - 1.0)
        s_vn = lp * math.log(lp) - (lm * math.log(lm) if lm > 0.0 else 0.0)

    def _eval_kG(xp_arr: np.ndarray) -> np.ndarray:
        du_arr = xp_arr - x_end
        kG = np.empty_like(xp_arr)
        small = du_arr < 1.0e-3
        xs = xp_arr[small]
        kG[small] = (xs ** 3 - x_end ** 3) / (3.0 * x_end * xs)
        ul = du_arr[~small]
        xl = xp_arr[~small]
        kG[~small] = ((1.0 + x_end * xl) * np.sin(ul) - ul * np.cos(ul)) / (x_end * xl)
        return kG

    # Fractional power spectrum correction Delta P_v / P_v0 = (int 2 gamma_k G_k^2 d eta') / Sigma_vv0(eta_end)
    # Exact critical exponent in our conformal-time gamma_k ~ (a/a_exit)^p convention is p_crit = 5
    # (equivalently physical rate gamma_phys/H^2 ~ (a/a_exit)^{p-2} has critical p_phys = 3).
    k_svv0_end = 0.5 * (1.0 + 1.0 / (x_end ** 2))
    _trap = getattr(np, "trapezoid", None) or np.trapz

    # Regime 1: non-oscillating super-horizon [x_end, 1.0] (smooth on log grid)
    log_u_sh = np.linspace(math.log(x_end), 0.0, 6000)
    xp_sh = np.exp(log_u_sh)
    kG_sh = _eval_kG(xp_sh)
    dp_over_p0 = (gamma_eff_over_k2 / k_svv0_end) * float(
        _trap(2.0 * (xp_sh ** (-p_val)) * (kG_sh ** 2) * xp_sh, log_u_sh)
    )

    # Regime 2 & 3 (only when x_uv > 1.0): alias-free near-horizon [1.0, x_mid] + exact cycle-averaged tail [x_mid, x_uv]
    if x_uv > 1.0 + 1.0e-12:
        x_mid = min(x_uv, 200.0)
        n_lin = max(2000, int(100.0 * (x_mid - 1.0)) + 1)
        xp_lin = np.linspace(1.0, x_mid, n_lin)
        kG_lin = _eval_kG(xp_lin)
        dp_over_p0 += (gamma_eff_over_k2 / k_svv0_end) * float(
            _trap(2.0 * (xp_lin ** (-p_val)) * (kG_lin ** 2), xp_lin)
        )
        if x_uv > x_mid + 1.0e-12:
            dp_over_p0 += 2.0 * gamma_eff_over_k2 * (
                int_x_pow_range(-p_val, x_mid, x_uv)
                + int_x_pow_range(-p_val - 2.0, x_mid, x_uv)
            )

    return delta_k, s_vn, dp_over_p0


def gate3_limits_and_cosmic_confrontation(g1: dict, g2: dict) -> dict:
    """Gate 3: Limiting cases & cosmic/IR Tau Core confrontation (PROVEN NO-GO vs surviving windows)."""
    # Limiting check 1: gamma -> 0 unitary de Sitter limit
    d0, s0, dp0 = _dS_superhorizon_dec_and_ps(p_val=2.0, gamma_eff_over_k2=0.0, delta_n_after_exit=N_STAR)
    assert d0 == 0.0 and s0 == 0.0 and dp0 == 0.0

    # 3A. IR Stochastic Acceleration Diffusion vs. Pulsars & PTA (Oppenheim-Russo 2024 test)
    t_pta = g1["pulsar_and_pta"]["nanograv15_T_s"]
    sigma_t_pta_band = g1["pulsar_and_pta"]["nanograv15_sigma_t_15yr_band_s"]
    sigma_t_pta_quad = g1["pulsar_and_pta"]["nanograv15_sigma_t_15yr_quad_s"]
    a_dp_1sig = g1["pulsar_and_pta"]["double_pulsar_a_1sig_m_s2"]
    c_ou = g2["ou_quad_sub_residual_coeff_float"]

    ou_scan = {}
    for label, tau_yr in [
        ("tau_1s", 1.0 / YEAR_S),
        ("tau_1day", 1.0 / 365.25),
        ("tau_1yr", 1.0),
        ("tau_15yr", 15.0),
        ("tau_1kyr", 1.0e3),
        ("tau_1Myr", 1.0e6),
        ("tau_100Myr", 1.0e8),
        ("tau_tH_13p8Gyr", 1.0 / (H0_SI * YEAR_S)),
    ]:
        tau_s = tau_yr * YEAR_S
        var_dx_unit = _ou_quad_sub_var_numeric(t_pta, tau_s)
        sigma_t_pred = (A0_GAL_D1 / C_LIGHT) * math.sqrt(var_dx_unit)
        ou_scan[label] = {
            "tau_c_s": tau_s,
            "sigma_t_quad_sub_rms_s": sigma_t_pred,
            "excess_vs_ng15_15yr_band": sigma_t_pred / sigma_t_pta_band,
            "excess_vs_ng15_15yr_quad": sigma_t_pred / sigma_t_pta_quad,
        }

    # Verify asymptotic SymPy formula match at tau = 100 Myr
    tau_100myr_s = 1.0e8 * YEAR_S
    pred_asymp_sigma_t = (A0_GAL_D1 / C_LIGHT) * math.sqrt(c_ou * (t_pta ** 5) / tau_100myr_s)
    assert abs(pred_asymp_sigma_t - ou_scan["tau_100Myr"]["sigma_t_quad_sub_rms_s"]) / pred_asymp_sigma_t < 1e-4

    # Exact NANOGrav 15-yr band & quad crossover tau_c:
    tau_crossover_ng15_band_yr = (c_ou * ((A0_GAL_D1 / C_LIGHT) ** 2) * (t_pta ** 5) / (sigma_t_pta_band ** 2)) / YEAR_S
    tau_crossover_ng15_quad_yr = (c_ou * ((A0_GAL_D1 / C_LIGHT) ** 2) * (t_pta ** 5) / (sigma_t_pta_quad ** 2)) / YEAR_S
    # Secular Double Pulsar test for slow/frozen stochastic field (tau_c >= 16 yr):
    dp_secular_a0_1sig_excess = A0_GAL_D1 / a_dp_1sig
    dp_secular_a0_2sig_excess = A0_GAL_D1 / (2.0 * a_dp_1sig)
    assert dp_secular_a0_2sig_excess > 20.0

    # LPF 1-axis ASD S_{g,LPF} = (1.74e-15)^2 vs OU zero-freq white PSD S_g(0) = 4 * a_0^2 * tau_c
    sg_lpf_upper = (1.74e-15) ** 2
    t_hubble_s = 1.0 / H0_SI
    lpf_vs_a0_1yr_ratio = (4.0 * (A0_GAL_D1 ** 2) * YEAR_S) / sg_lpf_upper
    lpf_vs_a0_th_ratio = (4.0 * (A0_GAL_D1 ** 2) * t_hubble_s) / sg_lpf_upper
    assert lpf_vs_a0_1yr_ratio > 1.0e17

    # 3B. Spacetime Foam (Perlman 2015) & Holographic Noise (Holometer / LIGO) at ell_* = sqrt(24*pi) * ell_P
    l_qso = 1.0 * GPC_M
    lam_hst = 500.0e-9
    lam_chandra = 2.0 * math.pi * HBAR_C_EV_M / 2000.0
    dphi_hst_rw_tau = 2.0 * math.pi * (l_qso ** 0.5) * (L_TAU_STAR ** 0.5) / lam_hst
    dphi_chandra_rw_tau = 2.0 * math.pi * (l_qso ** 0.5) * (L_TAU_STAR ** 0.5) / lam_chandra
    dphi_chandra_holo_tau = 2.0 * math.pi * (l_qso ** (1.0 / 3.0)) * (L_TAU_STAR ** (2.0 / 3.0)) / lam_chandra
    alpha_min_chandra_tau = math.log(lam_chandra / (2.0 * math.pi * l_qso)) / math.log(L_TAU_STAR / l_qso)
    tau_boost_rw = math.sqrt(L_TAU_STAR / L_PLANCK)
    assert abs(dphi_hst_rw_tau / g1["perlman_2015"]["dphi_hst_rw_lp"] - tau_boost_rw) < 1e-12

    asd_x_hogan_tau = g1["holometer_2016_and_ligo_o3"]["L_holo_m"] * math.sqrt(2.0 * T_TAU_STAR)
    flat_hogan_asd_h_tau = math.sqrt(2.0 * T_TAU_STAR)
    ligo_o3_excess_tau = flat_hogan_asd_h_tau / g1["holometer_2016_and_ligo_o3"]["ligo_o3_strain_asd_100Hz"]
    alpha_vz_max_ligo = (g1["holometer_2016_and_ligo_o3"]["ligo_o3_strain_asd_100Hz"] ** 2) / (2.0 * T_TAU_STAR)
    assert alpha_vz_max_ligo < 1.0e-4

    # 3C. Cosmic Neutrino Lindblad Decoherence (IceCube d=5 No-Go vs. W(F_4)-protected d=8 PeV/EeV)
    e_1tev_gev = 1.0e3
    gamma_d5_1tev_ev = ((e_1tev_gev ** 2) / M_TAU_STAR_GEV) * 1.0e9
    icecube_d5_earth_damp = (gamma_d5_1tev_ev * g1["icecube_natphys2024"]["d_earth_m"]) / HBAR_C_EV_M
    d5_conservative_excess_vs_n0 = gamma_d5_1tev_ev / g1["icecube_natphys2024"]["gamma0_n0_90cl_ev"]
    assert d5_conservative_excess_vs_n0 > 1.0e11 and icecube_d5_earth_damp > 1.0e10

    gamma_d6_1tev_ev = ((e_1tev_gev ** 3) / (M_TAU_STAR_GEV ** 2)) * 1.0e9
    damp_d6_1tev_earth = gamma_d6_1tev_ev * g1["icecube_natphys2024"]["d_earth_m"] / HBAR_C_EV_M
    hbarc_over_gpc_gev = HBAR_C_GEV_M / GPC_M
    e_dec_d8_1gpc_gev = (hbarc_over_gpc_gev * (M_TAU_STAR_GEV ** 4)) ** (1.0 / 5.0)
    gamma_d8_1tev_ev = (e_1tev_gev * ((e_1tev_gev / M_TAU_STAR_GEV) ** 4)) * 1.0e9
    damp_d8_1tev_earth = gamma_d8_1tev_ev * g1["icecube_natphys2024"]["d_earth_m"] / HBAR_C_EV_M
    damp_d8_100pev_1gpc = ((1.0e8 * ((1.0e8 / M_TAU_STAR_GEV) ** 4)) * GPC_M) / HBAR_C_GEV_M
    assert 1.0e5 < e_dec_d8_1gpc_gev < 1.0e7

    # 3D. Primordial Starobinsky-R^2 Inflationary Squeezing Lossy Readout at Tau Core Pivot
    gam_tau_natural = (H_STAR_GEV / M_TAU_STAR_GEV) ** 2
    x_uv_tau = M_TAU_STAR_GEV / H_STAR_GEV
    inflation_scan = {}
    for p_val in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        dk_sh, svn_sh, dp_sh = _dS_superhorizon_dec_and_ps(
            p_val=p_val, gamma_eff_over_k2=gam_tau_natural, delta_n_after_exit=N_STAR, x_uv=1.0
        )
        dk_uv, svn_uv, dp_uv = _dS_superhorizon_dec_and_ps(
            p_val=p_val, gamma_eff_over_k2=gam_tau_natural, delta_n_after_exit=N_STAR, x_uv=x_uv_tau
        )
        uv_regime = "UV_DIVERGENT_SUBHORIZON" if p_val <= 1.0 else "UV_CONVERGENT"
        inflation_scan[f"p_{int(p_val)}"] = {
            "p": p_val,
            "uv_status": uv_regime,
            "gamma_eff_over_k2": gam_tau_natural,
            "superhorizon_only_delta_k": dk_sh,
            "superhorizon_only_S_vN": svn_sh,
            "superhorizon_only_Delta_P_over_P0": dp_sh,
            "uv_regulated_delta_k": dk_uv,
            "uv_regulated_S_vN": svn_uv,
            "uv_regulated_Delta_P_over_P0": dp_uv,
            "decohered_delta_gt_1": dk_sh > 1.0,
            "planck_safe_uv_reg_dp_lt_0p01": dp_uv < 0.01,
        }

    assert inflation_scan["p_2"]["decohered_delta_gt_1"] is True
    assert inflation_scan["p_2"]["planck_safe_uv_reg_dp_lt_0p01"] is True
    assert inflation_scan["p_6"]["uv_regulated_Delta_P_over_P0"] > 1.0e6

    dk_unit, _, dp_unit = _dS_superhorizon_dec_and_ps(
        p_val=2.0, gamma_eff_over_k2=1.0, delta_n_after_exit=N_STAR, x_uv=x_uv_tau
    )
    gam_min_dec_p2 = 1.0 / dk_unit
    gam_max_planck_p2 = 0.01 / dp_unit
    p2_window_decades = math.log10(gam_max_planck_p2 / gam_min_dec_p2)
    assert p2_window_decades > 50.0

    return {
        "ir_stochastic_a0_vs_pulsars": {
            "ou_quadratic_subtracted_scan": ou_scan,
            "nanograv15_band_crossover_tau_c_yr": tau_crossover_ng15_band_yr,
            "nanograv15_quad_crossover_tau_c_yr": tau_crossover_ng15_quad_yr,
            "double_pulsar_secular_a0_1sig_excess": dp_secular_a0_1sig_excess,
            "double_pulsar_secular_a0_2sig_excess": dp_secular_a0_2sig_excess,
            "lpf_excess_if_a0_1yr_ou_zero_freq": lpf_vs_a0_1yr_ratio,
            "lpf_excess_if_a0_tH_ou_zero_freq": lpf_vs_a0_th_ratio,
        },
        "spacetime_foam_and_holographic_tau_ell_star": {
            "tau_boost_factor_rw": tau_boost_rw,
            "dphi_hst_rw_ell_star": dphi_hst_rw_tau,
            "dphi_chandra_rw_ell_star": dphi_chandra_rw_tau,
            "dphi_chandra_holo_ell_star": dphi_chandra_holo_tau,
            "alpha_min_chandra_ell_star": alpha_min_chandra_tau,
            "asd_x_hogan_ell_star_m_rthz": asd_x_hogan_tau,
            "flat_hogan_strain_asd_ell_star": flat_hogan_asd_h_tau,
            "ligo_o3_excess_factor_ell_star": ligo_o3_excess_tau,
            "alpha_vz_max_ligo_o3": alpha_vz_max_ligo,
        },
        "cosmic_neutrino_lindblad": {
            "d5_gamma_1TeV_eV": gamma_d5_1tev_ev,
            "d5_earth_damping": icecube_d5_earth_damp,
            "d5_conservative_excess_vs_icecube_n0": d5_conservative_excess_vs_n0,
            "d6_1TeV_earth_damping": damp_d6_1tev_earth,
            "w_f4_protected_d8_1TeV_earth_damping": damp_d8_1tev_earth,
            "w_f4_protected_d8_E_dec_1Gpc_GeV": e_dec_d8_1gpc_gev,
            "w_f4_protected_d8_100PeV_1Gpc_damping": damp_d8_100pev_1gpc,
        },
        "primordial_starobinsky_decoherence": {
            "model_dependence_caveat": (
                "gamma_eff/k^2 = (H_*/M_*)^2 at p=2 assumes a non-derivative (shift-symmetry-breaking) "
                "d=6 Lindblad interaction with ell_E ~ H_*^-1; derivative couplings add (k/aH)^2 "
                "(shifting p=2->0), and W(F_4) d=8 couplings enter at (H_*/M_*)^4."
            ),
            "gamma_tau_natural_H_over_Mstar_sq": gam_tau_natural,
            "x_uv_Mstar_over_Hstar": x_uv_tau,
            "p_scan": inflation_scan,
            "p2_gamma_min_decoherence": gam_min_dec_p2,
            "p2_gamma_max_planck_1pct": gam_max_planck_p2,
            "p2_allowed_window_decades": p2_window_decades,
        },
    }


def main(argv: list[str] | None = None) -> int:
    assert NATURE_LEVEL_CLOSURE is False
    args = sys.argv[1:] if argv is None else argv
    no_write = "--no-write" in args

    g1 = gate1_literature_benchmarks()
    g2 = gate2_sympy_derivations()
    g3 = gate3_limits_and_cosmic_confrontation(g1, g2)

    payload = {
        "status": "PASS",
        "nature_level_closure": NATURE_LEVEL_CLOSURE,
        "tau_core_scales": {
            "ell_Planck_m": L_PLANCK,
            "ell_tau_star_m": L_TAU_STAR,
            "M_Pl_reduced_GeV": M_PL_REDUCED_GEV,
            "M_tau_star_GeV": M_TAU_STAR_GEV,
            "M_inf_GeV": M_INF_GEV,
            "H_star_GeV": H_STAR_GEV,
            "N_star": N_STAR,
            "a0_D1_m_s2": A0_GAL_D1,
            "H0_SI": H0_SI,
        },
        "gate1_literature_benchmarks": g1,
        "gate2_sympy_derivations": g2,
        "gate3_limits_and_cosmic_confrontation": g3,
    }
    txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    forbidden = "/" + "Users/"
    assert forbidden not in txt and forbidden not in Path(__file__).read_text(encoding="utf-8")

    if not no_write:
        out_dir = Path(__file__).resolve().parent
        out_json = out_dir / "c52_cosmic_ir_lossy_readout_4gate.json"
        out_json.write_text(txt, encoding="utf-8")

    summary = {
        "status": "PASS",
        "ng15_band_crossover_tau_c_yr": f"{g3['ir_stochastic_a0_vs_pulsars']['nanograv15_band_crossover_tau_c_yr']:.2e}",
        "ng15_quad_crossover_tau_c_yr": f"{g3['ir_stochastic_a0_vs_pulsars']['nanograv15_quad_crossover_tau_c_yr']:.2e}",
        "tau_15yr_vs_ng15_quad_excess": f"{g3['ir_stochastic_a0_vs_pulsars']['ou_quadratic_subtracted_scan']['tau_15yr']['excess_vs_ng15_15yr_quad']:.2e}",
        "dp_secular_a0_2sig_excess": round(g3["ir_stochastic_a0_vs_pulsars"]["double_pulsar_secular_a0_2sig_excess"], 1),
        "dphi_chandra_rw_ell_star": round(g3["spacetime_foam_and_holographic_tau_ell_star"]["dphi_chandra_rw_ell_star"], 1),
        "ligo_o3_excess_ell_star": round(g3["spacetime_foam_and_holographic_tau_ell_star"]["ligo_o3_excess_factor_ell_star"], 1),
        "neutrino_d5_icecube_conservative_excess": f"{g3['cosmic_neutrino_lindblad']['d5_conservative_excess_vs_icecube_n0']:.2e}",
        "neutrino_d8_E_dec_1Gpc_GeV": f"{g3['cosmic_neutrino_lindblad']['w_f4_protected_d8_E_dec_1Gpc_GeV']:.2e}",
        "p2_uv_reg_delta_k_N51p4": f"{g3['primordial_starobinsky_decoherence']['p_scan']['p_2']['uv_regulated_delta_k']:.2e}",
        "p2_uv_reg_S_vN_N51p4": round(g3["primordial_starobinsky_decoherence"]["p_scan"]["p_2"]["uv_regulated_S_vN"], 2),
        "p2_uv_reg_DeltaP_over_P0": f"{g3['primordial_starobinsky_decoherence']['p_scan']['p_2']['uv_regulated_Delta_P_over_P0']:.2e}",
        "p2_allowed_window_decades": round(g3["primordial_starobinsky_decoherence"]["p2_allowed_window_decades"], 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
