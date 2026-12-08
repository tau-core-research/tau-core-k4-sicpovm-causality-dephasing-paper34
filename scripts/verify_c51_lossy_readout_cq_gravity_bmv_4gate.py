#!/usr/bin/env python3
"""4-Gate First-Principles Audit: Lossy Terminal Mixed Readout vs CQ Gravity & BMV.

Tests whether Tau Core's "lossy terminal mixed readout" description of 4D
quantum gravity produces sharp, falsifiable predictions or exclusions under:
  1. Oppenheim-Diosi Classical-Quantum (CQ) decoherence-diffusion trade-off
     (4 D_2 D_0 >= D_1^2 in SymPy-locked Kraus/Kramers-Moyal convention),
  2. Diosi-Penrose (DP) momentum diffusion / underground Ge heating bounds,
  3. Bose-Marletto-Vedral (BMV) two-qubit gravitational entanglement witness
     under LOCC/CQ classical channels, QND pure-dephasing, K4 Luders collapse,
     and local/global depolarizing readout noise.

Conventions stated explicitly throughout:
  - Uniform Gaussian mass-density smearing: rho(k) = m * exp(-k^2 * R_0^2 / 2),
    i.e., rho(r) = m / (2*pi*R_0^2)^(3/2) * exp(-r^2 / (2*R_0^2)), giving
    int d^3x rho(r)^2 = m^2 / (4*pi*R_0^2)^(3/2) consistently in Gates 2B & 3.
  - One-sided white acceleration PSD S_{g,1-axis}(f) = 2 * tau * Var(g_1-axis(tau))
    = (2/3) * tau * Var(|vec(g)|(tau)) for isotropic 3D density noise, cancelling tau.
  - Epistemic guard: NATURE_LEVEL_CLOSURE = False.
  - Zero hardcoded user paths; supports --no-write for read-only audits.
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
G_N = 6.67430e-11         # m^3 kg^-1 s^-2
HBAR = 1.054571817e-34    # J s
C_LIGHT = 2.99792458e8    # m s^-1
AMU = 1.66053906660e-27   # kg
L_PLANCK = math.sqrt(HBAR * G_N / (C_LIGHT ** 3))
L_TAU_STAR = math.sqrt(24.0 * math.pi) * L_PLANCK  # C06: ell_* = sqrt(24*pi)*ell_P


def gate1_literature_benchmarks() -> dict:
    """Gate 1: Executable reproduction of published BMV, Donadi-DP, Fein, Westphal, LPF."""
    # 1A. BMV (Bose et al., PRL 119, 240401, 2017):
    # m = 1e-14 kg, dx = 250 um, d - dx = 200 um => d = 450 um, tau = 2.5 s
    m_bmv = 1.0e-14
    dx_bmv = 250.0e-6
    d_min_bmv = 200.0e-6
    d_bmv = d_min_bmv + dx_bmv  # 450 um
    tau_bmv = 2.5

    phi_rl = G_N * (m_bmv ** 2) * tau_bmv / (HBAR * d_min_bmv)
    phi_ll = G_N * (m_bmv ** 2) * tau_bmv / (HBAR * d_bmv)
    phi_lr = G_N * (m_bmv ** 2) * tau_bmv / (HBAR * (d_bmv + dx_bmv))
    dphi_ent = phi_rl + phi_lr - 2.0 * phi_ll

    assert abs(phi_rl - 0.7911) < 0.005, f"BMV phi_RL mismatch: {phi_rl}"
    assert 0.30 < dphi_ent < 0.35, f"BMV Delta phi mismatch: {dphi_ent}"

    # 1B. Donadi et al. (Nature Physics 17, 74, 2021) Underground Ge DP bound:
    r0_donadi_min = 5.4e-11  # m
    r0_nuclear = 1.0e-15     # m
    dp_exclusion_factor = (r0_donadi_min / r0_nuclear) ** 3
    assert dp_exclusion_factor > 1.5e14, f"Expected >1.5e14 factor, got {dp_exclusion_factor}"

    # 1C. Fein et al. (Nature Physics 15, 1242, 2019) fluorinated oligoporphyrin benchmark:
    # Exact nominal composition C707 H260 F908 N16 S53 Zn4 (>25 kDa)
    fein_formula = [("C", 707, 12.011), ("H", 260, 1.008), ("F", 908, 18.998),
                    ("N", 16, 14.007), ("S", 53, 32.06), ("Zn", 4, 65.38)]
    fein_exact_mass_amu = sum(n * a for _, n, a in fein_formula)
    fein_sum_mi2_amu2 = sum(n * (a ** 2) for _, n, a in fein_formula)
    m_fein = fein_exact_mass_amu * AMU
    t_fein = 7.6e-3
    v_fein_obs_min = 0.1  # observed >10% visibility => Gamma_dec * t <= ln(1/V) ~ 2.30
    assert 25000.0 < fein_exact_mass_amu < 29000.0
    assert fein_sum_mi2_amu2 > 4.5e5

    # 1D. Westphal et al. (Nature 591, 225, 2021) mg Au sphere benchmark & LPF (Armano et al., PRL 2018):
    m_westphal = 92.1e-6  # kg (diameter ~2.08 mm => r ~ 1.04 mm)
    r_westphal = 1.04e-3  # m
    assert 19000.0 * 0.9 < (m_westphal / ((4.0 / 3.0) * math.pi * (r_westphal ** 3))) < 19500.0 * 1.1

    lpf_cube_L = 0.046  # 46 mm cubic Au-Pt test mass
    lpf_r_eq = ((3.0 * (lpf_cube_L ** 3)) / (4.0 * math.pi)) ** (1.0 / 3.0)
    assert abs(lpf_r_eq - 0.02854) < 0.0002

    return {
        "bmv_prl2017": {
            "m_kg": m_bmv,
            "dx_m": dx_bmv,
            "d_m": d_bmv,
            "d_min_m": d_min_bmv,
            "tau_s": tau_bmv,
            "phi_RL_rad": phi_rl,
            "phi_LL_rad": phi_ll,
            "phi_LR_rad": phi_lr,
            "delta_phi_ent_rad": dphi_ent,
        },
        "donadi_dp_natphys2021": {
            "R0_lower_bound_m": r0_donadi_min,
            "R0_nuclear_m": r0_nuclear,
            "nuclear_heating_excess_factor": dp_exclusion_factor,
        },
        "fein_natphys2019": {
            "formula": "C707 H260 F908 N16 S53 Zn4",
            "mass_amu": fein_exact_mass_amu,
            "mass_kg": m_fein,
            "sum_mi2_amu2": fein_sum_mi2_amu2,
            "coherence_time_s": t_fein,
            "visibility_floor": v_fein_obs_min,
        },
        "westphal_nature2021": {
            "mass_kg": m_westphal,
            "radius_m": r_westphal,
            "apparent_sphere_density_kg_m3": m_westphal / ((4.0 / 3.0) * math.pi * (r_westphal ** 3)),
        },
        "lpf_prl2018": {
            "cube_side_m": lpf_cube_L,
            "vol_equiv_radius_m": lpf_r_eq,
            "differential_asd_min_m_s2_rthz": 1.74e-15,
            "differential_asd_ref_m_s2_rthz": 5.2e-15,
        },
    }


def gate2_sympy_derivations() -> dict:
    """Gate 2: Exact first-principles SymPy derivations (zero memorized prefactors)."""
    # 2A. Exact Kraus/Kramers-Moyal CQ expansion & positivity bound 4 D2 D0 >= D1^2
    p_sym, xi, sig2, c_sym, dt, hbar_sym = sp.symbols(
        "p xi sig2 c dt hbar", real=True, positive=True
    )
    l1, l2 = sp.symbols("l1 l2", real=True)
    r00, r01, r10, r11 = [sp.Function(nm)(p_sym) for nm in ("r00", "r01", "r10", "r11")]
    rho = sp.Matrix([[r00, r01], [r10, r11]])
    L_op = sp.Matrix([[l1, 0], [0, l2]])
    I2 = sp.eye(2)

    K_no_p = I2 + c_sym * xi * L_op - sp.Rational(1, 2) * (c_sym ** 2) * sig2 * dt * (L_op ** 2)
    norm_raw = sp.expand(K_no_p.H * K_no_p)
    norm_exp = norm_raw.applyfunc(
        lambda expr: sp.expand(expr).subs({xi ** 2: sig2 * dt, xi: 0})
    )
    norm_order_dt = norm_exp.applyfunc(lambda expr: sp.expand(expr).coeff(dt, 1))
    assert norm_order_dt == sp.zeros(2, 2), f"Kraus normalization failed at O(dt): {norm_order_dt}"

    rho_shifted = rho - xi * rho.diff(p_sym) + sp.Rational(1, 2) * (xi ** 2) * rho.diff(p_sym, 2)
    evolved_raw = (K_no_p * rho_shifted * K_no_p.H).applyfunc(
        lambda expr: sp.expand(expr)
        .subs({xi ** 4: 0, xi ** 3: 0, xi ** 2: sig2 * dt, xi: 0})
    )
    generator = evolved_raw.applyfunc(lambda expr: sp.expand(expr).coeff(dt, 1))

    D2_val = sig2
    D1_val = -2 * c_sym * sig2
    D0_val = (c_sym ** 2) * sig2
    d_p_L_anti = (L_op * rho + rho * L_op).diff(p_sym)
    lindblad = L_op * rho * L_op - sp.Rational(1, 2) * (L_op ** 2 * rho + rho * L_op ** 2)
    target = (
        sp.Rational(1, 2) * D2_val * rho.diff(p_sym, 2)
        + sp.Rational(1, 2) * D1_val * d_p_L_anti
        + D0_val * lindblad
    )
    diff_cq = (generator - target).applyfunc(sp.simplify)
    assert diff_cq == sp.zeros(2, 2), f"CQ Kramers-Moyal mismatch: {diff_cq}"
    assert sp.simplify(4 * D2_val * D0_val - D1_val ** 2) == 0

    w1, w2, c1, c2, s1, s2 = sp.symbols("w1 w2 c1 c2 s1 s2", real=True, positive=True)
    D2_mix = w1 * s1 + w2 * s2
    D0_mix = w1 * (c1 ** 2) * s1 + w2 * (c2 ** 2) * s2
    D1_mix = -2 * (w1 * c1 * s1 + w2 * c2 * s2)
    cs_diff = sp.factor(4 * D2_mix * D0_mix - D1_mix ** 2)
    assert sp.simplify(cs_diff - 4 * w1 * w2 * s1 * s2 * (c1 - c2) ** 2) == 0

    # 2B. Exact Diosi-Penrose Gaussian self-energy, density norm, and DP heating rate in 3D
    # Uniform convention: rho(k) = m * exp(-k^2 R_0^2 / 2) <=> rho(r) = m/(2*pi*R_0^2)^(3/2) * exp(-r^2/(2 R_0^2))
    k, r, r0, m_s, G_s = sp.symbols("k r R_0 m G", real=True, positive=True)
    rho_r = m_s / ((2 * sp.pi * (r0 ** 2)) ** sp.Rational(3, 2)) * sp.exp(-(r ** 2) / (2 * r0 ** 2))
    rho_int_1_3d = sp.simplify(sp.integrate(4 * sp.pi * (r ** 2) * rho_r, (r, 0, sp.oo)))
    assert sp.simplify(rho_int_1_3d - m_s) == 0
    rho_l2_exact = sp.simplify(sp.integrate(4 * sp.pi * (r ** 2) * (rho_r ** 2), (r, 0, sp.oo)))
    rho_l2_expected = (m_s ** 2) / ((4 * sp.pi * (r0 ** 2)) ** sp.Rational(3, 2))
    assert sp.simplify(rho_l2_exact - rho_l2_expected) == 0, f"L2 mismatch: {rho_l2_exact}"

    integrand_U0 = (4 * sp.pi * (k ** 2) / (8 * sp.pi ** 3)) * (4 * sp.pi * G_s * (m_s ** 2) / (k ** 2)) * sp.exp(-(k ** 2) * (r0 ** 2))
    U0_exact = sp.simplify(sp.integrate(integrand_U0, (k, 0, sp.oo)))
    assert sp.simplify(U0_exact - G_s * (m_s ** 2) / (sp.sqrt(sp.pi) * r0)) == 0

    integrand_Edot = (
        (4 * sp.pi * (k ** 2) / (8 * sp.pi ** 3))
        * (G_s / hbar_sym)
        * (4 * sp.pi / (k ** 2))
        * (m_s ** 2)
        * sp.exp(-(k ** 2) * (r0 ** 2))
        * ((hbar_sym * k) ** 2 / (2 * m_s))
    )
    Edot_DP = sp.simplify(sp.integrate(integrand_Edot, (k, 0, sp.oo)))
    assert sp.simplify(Edot_DP - G_s * hbar_sym * m_s / (4 * sp.sqrt(sp.pi) * (r0 ** 3))) == 0

    # 2C. Exact Newtonian acceleration variance (3D trace & 1-axis) from white density noise D2
    R_s, D2_s, tau_s = sp.symbols("R D_2 tau", real=True, positive=True)
    integrand_g_gauss = (
        (4 * sp.pi * (k ** 2) / (8 * sp.pi ** 3))
        * ((4 * sp.pi * G_s) ** 2 / (k ** 2))
        * sp.exp(-(k ** 2) * (R_s ** 2))
    )
    var_g3d_gauss = sp.simplify((D2_s / tau_s) * sp.integrate(integrand_g_gauss, (k, 0, sp.oo)))
    expected_g3d_gauss = 4 * sp.sqrt(sp.pi) * (G_s ** 2) * D2_s / (R_s * tau_s)
    assert sp.simplify(var_g3d_gauss - expected_g3d_gauss) == 0
    var_g1ax_gauss = sp.simplify(var_g3d_gauss / 3)

    u_var = sp.Symbol("u", real=True, positive=True)
    W_hard = 3 * (sp.sin(u_var) - u_var * sp.cos(u_var)) / (u_var ** 3)
    hard_dimless_exact = sp.simplify(sp.integrate(W_hard ** 2, (u_var, 0, sp.oo)))
    var_g3d_hard = sp.simplify((D2_s / tau_s) * ((4 * sp.pi * G_s) ** 2 / (2 * sp.pi ** 2 * R_s)) * hard_dimless_exact)
    var_g1ax_hard = sp.simplify(var_g3d_hard / 3)
    assert sp.simplify(var_g3d_hard - sp.Rational(24, 5) * sp.pi * (G_s ** 2) * D2_s / (R_s * tau_s)) == 0
    assert sp.simplify(var_g1ax_hard - sp.Rational(8, 5) * sp.pi * (G_s ** 2) * D2_s / (R_s * tau_s)) == 0
    hard_to_gauss_ratio = sp.simplify(var_g3d_hard / var_g3d_gauss)

    # 2D. Exact BMV Two-Qubit Density Matrix, PPT Eigenvalue, Concurrence & Witness
    dphi, VQ, p_dep, q_loc = sp.symbols("Delta_phi V_Q p_dep q_loc", real=True)
    pLL, pLR, pRL, pRR = sp.symbols("phi_LL phi_LR phi_RL phi_RR", real=True)
    psi_full = sp.Rational(1, 2) * sp.Matrix([
        sp.exp(-sp.I * pLL),
        sp.exp(-sp.I * pLR),
        sp.exp(-sp.I * pRL),
        sp.exp(-sp.I * pRR),
    ])
    rho_full = psi_full * psi_full.H

    def partial_transpose_B(M: sp.Matrix) -> sp.Matrix:
        out = sp.zeros(4, 4)
        for i1 in range(2):
            for j1 in range(2):
                for i2 in range(2):
                    for j2 in range(2):
                        out[2 * i1 + j2, 2 * i2 + j1] = M[2 * i1 + j1, 2 * i2 + j2]
        return out

    rho_full_TB = partial_transpose_B(rho_full)
    det_TB = sp.expand(rho_full_TB.det(method="berkowitz"))
    det_expected = sp.expand((-sp.sin((pRL + pLR - pLL - pRR) / 2) ** 4 / 16).rewrite(sp.exp))
    assert sp.expand(det_TB - det_expected) == 0

    psi = sp.Rational(1, 2) * sp.Matrix([1, sp.exp(-sp.I * dphi / 2), sp.exp(-sp.I * dphi / 2), 1])
    rho_pure = psi * psi.H

    rho_qnd = sp.zeros(4, 4)
    for i1 in range(2):
        for j1 in range(2):
            for i2 in range(2):
                for j2 in range(2):
                    fac = (VQ if i1 != i2 else 1) * (VQ if j1 != j2 else 1)
                    rho_qnd[2 * i1 + j1, 2 * i2 + j2] = fac * rho_pure[2 * i1 + j1, 2 * i2 + j2]
    rho_qnd_TB = partial_transpose_B(rho_qnd)

    X = sp.Matrix([[0, 1], [1, 0]])
    Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    Z = sp.Matrix([[1, 0], [0, -1]])
    W_op = sp.kronecker_product(Y, Z) + sp.kronecker_product(Z, Y)
    W_exp_qnd = sp.simplify(sp.trace(rho_qnd * W_op))
    assert sp.simplify(W_exp_qnd + 2 * VQ * sp.sin(dphi / 2)) == 0

    rho_werner = (1 - p_dep) * rho_pure + (p_dep / 4) * sp.eye(4)
    rho_werner_TB = partial_transpose_B(rho_werner)
    eigs_werner_pi = list(rho_werner_TB.subs(dphi, sp.pi).eigenvals().keys())
    assert any(sp.simplify(ev - (3 * p_dep - 2) / 4) == 0 for ev in eigs_werner_pi), eigs_werner_pi

    lam_s = sp.Symbol("lambda", real=True)
    cp_pid2 = sp.factor((rho_qnd_TB.subs(dphi, sp.pi / 2) - lam_s * sp.eye(4)).det(method="berkowitz").rewrite(sp.cos))
    det_qnd_pid2 = sp.factor(sp.expand(rho_qnd_TB.subs(dphi, sp.pi / 2).det(method="berkowitz").rewrite(sp.cos)))

    pauli_B = [sp.eye(2), X, Y, Z]
    rho_locdep = sp.zeros(4, 4)
    for a in range(4):
        for b in range(4):
            Pab = sp.kronecker_product(pauli_B[a], pauli_B[b])
            coeff = sp.Rational(1, 4) * sp.trace(rho_pure * Pab)
            scale = (1 if a == 0 else (1 - q_loc)) * (1 if b == 0 else (1 - q_loc))
            rho_locdep += scale * coeff * Pab

    return {
        "cq_identity": "4 * D2 * D0 - D1^2 == 0 (minimal Gaussian); >= 0 (general mixture)",
        "D2_exact_expr": str(D2_val),
        "D1_exact_expr": str(D1_val),
        "D0_exact_expr": str(D0_val),
        "cs_mixture_gap_expr": str(cs_diff),
        "gaussian_rho_l2_convention": str(rho_l2_exact),
        "DP_U0_exact": str(U0_exact),
        "DP_heating_rate_exact": str(Edot_DP),
        "accel_noise_3d_trace_gaussian_var_exact": str(var_g3d_gauss),
        "accel_noise_1axis_gaussian_var_exact": str(var_g1ax_gauss),
        "accel_noise_3d_trace_hardsphere_var_exact": str(var_g3d_hard),
        "accel_noise_1axis_hardsphere_var_exact": str(var_g1ax_hard),
        "accel_noise_hardsphere_to_gaussian_ratio": float(hard_to_gauss_ratio.evalf()),
        "bmv_det_TB_rephasing_invariant": "-sin((phi_RL + phi_LR - phi_LL - phi_RR)/2)^4 / 16",
        "bmv_qnd_witness_W": str(W_exp_qnd),
        "bmv_werner_pcrit_max_entangled": 2.0 / 3.0,
        "bmv_qnd_TB_det_at_dphi_pi_over_2": str(det_qnd_pid2),
        "bmv_qnd_TB_charpoly_at_dphi_pi_over_2": str(cp_pid2),
        "rho_qnd_func": rho_qnd,
        "rho_werner_func": rho_werner,
        "rho_locdep_func": rho_locdep,
        "W_op": W_op,
        "syms": (dphi, VQ, p_dep, q_loc),
    }


def min_eig_partial_transpose(rho_num: np.ndarray) -> float:
    """Numerical minimum eigenvalue of rho^{T_B} for a 4x4 density matrix."""
    tb = rho_num.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    vals = np.linalg.eigvalsh(0.5 * (tb + tb.conj().T))
    return float(np.min(vals))


def concurrence_2q(rho_num: np.ndarray) -> float:
    """Wootters concurrence of a 4x4 Hermitian density matrix."""
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sysy = np.kron(sy, sy)
    r_tilde = sysy @ rho_num.conj() @ sysy
    mat = rho_num @ r_tilde
    eigs_r = np.real(np.linalg.eigvals(mat))
    eigs_r = np.where(eigs_r < 1e-13 * max(1.0, float(np.max(eigs_r))), 0.0, eigs_r)
    svals = np.sort(np.sqrt(eigs_r))[::-1]
    return float(max(0.0, svals[0] - svals[1] - svals[2] - svals[3]))


def gate3_limits_and_tau_confrontation(g1: dict, g2: dict) -> dict:
    """Gate 3: Limiting checks & quantitative confrontation with real experiments."""
    dphi, VQ, p_dep, q_loc = g2["syms"]
    rho_qnd_s = g2["rho_qnd_func"]
    rho_w_s = g2["rho_werner_func"]
    rho_loc_s = g2["rho_locdep_func"]
    W_op_np = np.array(g2["W_op"].tolist(), dtype=complex)

    def eval_rho_qnd(dp_v: float, vq_v: float) -> np.ndarray:
        m = rho_qnd_s.subs({dphi: dp_v, VQ: vq_v})
        return np.array(m.evalf().tolist(), dtype=complex)

    def eval_rho_werner(dp_v: float, p_v: float) -> np.ndarray:
        m = rho_w_s.subs({dphi: dp_v, p_dep: p_v})
        return np.array(m.evalf().tolist(), dtype=complex)

    def eval_rho_locdep(dp_v: float, q_v: float) -> np.ndarray:
        m = rho_loc_s.subs({dphi: dp_v, q_loc: q_v})
        return np.array(m.evalf().tolist(), dtype=complex)

    # 3A. Limiting-case assertions on BMV channels
    for dp_test in [0.3139, math.pi / 2.0, math.pi]:
        r_pure = eval_rho_qnd(dp_test, 1.0)
        c_meas = concurrence_2q(r_pure)
        c_exact = abs(math.sin(dp_test / 2.0))
        assert abs(c_meas - c_exact) < 1e-12, f"Pure concurrence mismatch: {c_meas} vs {c_exact}"

    assert min_eig_partial_transpose(eval_rho_qnd(math.pi, 0.0)) >= -1e-14
    assert min_eig_partial_transpose(eval_rho_qnd(0.0, 1.0)) >= -1e-14
    assert concurrence_2q(eval_rho_werner(math.pi, 1.0)) == 0.0

    # Paper 34 K4 tetrahedral SIC-POVM Luders measurement:
    # rho -> (1/3)*rho + (2/3)*(I/2), i.e., local depolarizing q_loc = 2/3, MUST break all entanglement!
    for dp_test in [0.3139, math.pi / 2.0, math.pi]:
        assert min_eig_partial_transpose(eval_rho_locdep(dp_test, 2.0 / 3.0)) >= -1e-14

    def bisect_threshold(fn, lo: float, hi: float, want_positive_at_lo: bool = True) -> float:
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            val = fn(mid)
            if (val > 0) == want_positive_at_lo:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    bmv_thresholds = {}
    dphi_bmv = g1["bmv_prl2017"]["delta_phi_ent_rad"]
    for label, dp_v in [
        ("bmv_prl2017_0p314rad", dphi_bmv),
        ("quarter_turn_pi_over_2", math.pi / 2.0),
        ("bell_maximal_pi", math.pi),
    ]:
        vq_ppt = bisect_threshold(
            lambda v: -min_eig_partial_transpose(eval_rho_qnd(dp_v, v)),
            lo=1.0, hi=0.0, want_positive_at_lo=True,
        )
        w_pure = abs(float(np.real(np.trace(eval_rho_qnd(dp_v, 1.0) @ W_op_np))))
        vq_w = None
        if w_pure > 1.0:
            vq_w = bisect_threshold(
                lambda v: abs(float(np.real(np.trace(eval_rho_qnd(dp_v, v) @ W_op_np)))) - 1.0,
                lo=1.0, hi=0.0, want_positive_at_lo=True,
            )
        p_werner_ppt = bisect_threshold(
            lambda p: -min_eig_partial_transpose(eval_rho_werner(dp_v, p)),
            lo=0.0, hi=1.0, want_positive_at_lo=True,
        )
        q_loc_ppt = bisect_threshold(
            lambda q: -min_eig_partial_transpose(eval_rho_locdep(dp_v, q)),
            lo=0.0, hi=1.0, want_positive_at_lo=True,
        )
        eta_ne1 = 0.5 * math.acos(min(1.0, vq_ppt))
        eta_ne16 = 0.5 * math.acos(min(1.0, vq_ppt ** (1.0 / 16.0)))

        bmv_thresholds[label] = {
            "delta_phi_rad": dp_v,
            "pure_concurrence": abs(math.sin(dp_v / 2.0)),
            "pure_W_YZ_ZY": w_pure,
            "qnd_VQ_crit_PPT": vq_ppt,
            "qnd_VQ_crit_W_witness": vq_w,
            "qnd_eta_crit_NE1_rad": eta_ne1,
            "qnd_eta_crit_NE16_rad": eta_ne16,
            "global_werner_p_crit_PPT": p_werner_ppt,
            "local_qubit_depolarizing_q_crit_PPT": q_loc_ppt,
            "midflight_K4_Luders_collapse_qloc": 2.0 / 3.0,
            "midflight_K4_Luders_breaks_entanglement": q_loc_ppt < (2.0 / 3.0),
            "terminal_K4_POVM_noise_threshold_max_allowable_p": q_loc_ppt,
            "terminal_K4_POVM_exceeds_paper34_nonproj_pcrit_1_3": q_loc_ppt > (1.0 / 3.0),
        }

    assert abs(bmv_thresholds["bell_maximal_pi"]["global_werner_p_crit_PPT"] - 2.0 / 3.0) < 1e-10
    assert abs(bmv_thresholds["bell_maximal_pi"]["pure_W_YZ_ZY"] - 2.0) < 1e-12
    assert abs(bmv_thresholds["quarter_turn_pi_over_2"]["pure_W_YZ_ZY"] - math.sqrt(2.0)) < 1e-12

    # 3B. Tau Core Lossy CQ Gravity Bounds (consistent Gaussian R_0 convention from Gate 2B!)
    r0_donadi = g1["donadi_dp_natphys2021"]["R0_lower_bound_m"]
    dp_tau_star_excess = (r0_donadi / L_TAU_STAR) ** 3
    assert dp_tau_star_excess > 1e69, f"Expected >1e69 DP exclusion at ell_*, got {dp_tau_star_excess}"

    # Under Gate 2B's exact Gaussian smearing rho(r) = m/(2*pi*R0^2)^(3/2) * exp(-r^2/(2 R0^2)):
    #   int d^3x rho_1^2 = m^2 / (4*pi*R0^2)^(3/2)
    #   Gamma_dec = (1/2) * D0 * 2 * sum_i int rho_1^2 = D0 * sum_i m_i^2 / (4*pi*R0^2)^(3/2)
    # Using Fein et al. (2019) C707 H260 F908 N16 S53 Zn4 exact composition:
    t_fein = g1["fein_natphys2019"]["coherence_time_s"]
    gamma_fein_max = -math.log(g1["fein_natphys2019"]["visibility_floor"]) / t_fein
    fein_n_nucleons = g1["fein_natphys2019"]["mass_amu"]  # bound nucleon mass = 1 AMU
    fein_sum_mi2_kg2 = g1["fein_natphys2019"]["sum_mi2_amu2"] * (AMU ** 2)

    smearing_regimes = {}
    for sname, r_smear, sum_m2_kg2 in [
        ("tau_ell_star_1p4e_34m_nucleon_mass", L_TAU_STAR, fein_n_nucleons * (AMU ** 2)),
        ("nuclear_0p85fm_gauss_R0", 0.85e-15, fein_n_nucleons * (AMU ** 2)),
        ("proton_compton_0p21fm_gauss_R0", HBAR / (AMU * C_LIGHT), fein_n_nucleons * (AMU ** 2)),
        ("atomic_1A_exact_fein_stoich", 1.0e-10, fein_sum_mi2_kg2),
    ]:
        geom_integral = sum_m2_kg2 / ((4.0 * math.pi * (r_smear ** 2)) ** 1.5)
        d0_upper = gamma_fein_max / geom_integral
        d2_lower = 1.0 / (4.0 * d0_upper)
        # Hard-sphere constituent comparison: int rho_hard^2 = 3 m^2 / (4*pi*R^3)
        geom_hard = (3.0 * sum_m2_kg2) / (4.0 * math.pi * (r_smear ** 3))
        d2_lower_hardsphere = geom_hard / (4.0 * gamma_fein_max)
        smearing_regimes[sname] = {
            "r_smear_m": r_smear,
            "D0_upper_gauss_m3_kgm2_sm1": d0_upper,
            "D2_lower_gauss_kg2_s_mm3": d2_lower,
            "D2_lower_hardsphere_kg2_s_mm3": d2_lower_hardsphere,
        }

    # Exact 1-axis acceleration-noise upper bounds on D2 using Gate-2C 1-axis factor (1/3)
    # and differential 2-test-mass factor (n_tm = 2 for LPF differential Delta g_x):
    # One-sided ASD S_{g,1axis} = 2 * tau * Var(g_1axis(tau)) = n_tm * (2/3) * tau * Var_3D(tau)
    # => S_{g,1axis}^{gauss} = n_tm * (8*sqrt(pi)/3) * G^2 * D2 / R
    # => S_{g,1axis}^{hard}  = n_tm * (16*pi/5) * G^2 * D2 / R
    r_hg = g2["accel_noise_hardsphere_to_gaussian_ratio"]
    accel_bounds = {}
    for bname, R_m, asd_1ax, n_tm, note in [
        ("westphal_mg_sphere_ref_1e_11_asd", g1["westphal_nature2021"]["radius_m"], 1.0e-11, 1,
         "Single-axis m s^-2 Hz^-1/2 reference scale (~92 mg Au sphere)"),
        ("torsion_balance_1e_12_asd", 5.0e-3, 1.0e-12, 1,
         "Single-axis sub-cm torsion pendulum reference ASD"),
        ("kibble_mass_1kg_1e_8_asd", 0.047, 1.0e-8, 1,
         "Single-axis 1 kg static/low-freq reference (~1e-9 g Hz^-1/2)"),
        ("lpf_prl2018_asd_5p2e_15", g1["lpf_prl2018"]["vol_equiv_radius_m"], 5.2e-15, 2,
         "LPF PRL 120, 061101 (2018) differential 2-mass ASD (5.2e-15 m s^-2 Hz^-1/2)"),
        ("lpf_prl2018_asd_1p74e_15", g1["lpf_prl2018"]["vol_equiv_radius_m"], 1.74e-15, 2,
         "LPF best mHz differential 2-mass ASD floor (1.74e-15 m s^-2 Hz^-1/2)"),
    ]:
        # S_{g,1axis} = asd_1ax^2 => Var_{3D}(tau=1s) = (3 / (2 * n_tm)) * S_{g,1axis}
        var_3d_equiv_1s = (3.0 / (2.0 * n_tm)) * (asd_1ax ** 2)
        d2_upper_gauss = R_m * var_3d_equiv_1s / (4.0 * math.sqrt(math.pi) * (G_N ** 2))
        d2_upper_hard = d2_upper_gauss / r_hg
        accel_bounds[bname] = {
            "R_equiv_m": R_m,
            "asd_1axis_m_s2_rthz": asd_1ax,
            "n_test_masses_diff": n_tm,
            "note": note,
            "D2_upper_gauss_kg2_s_mm3": d2_upper_gauss,
            "D2_upper_hardsphere_kg2_s_mm3": d2_upper_hard,
        }

    d2_nucl_gauss = smearing_regimes["nuclear_0p85fm_gauss_R0"]["D2_lower_gauss_kg2_s_mm3"]
    d2_nucl_hard = smearing_regimes["nuclear_0p85fm_gauss_R0"]["D2_lower_hardsphere_kg2_s_mm3"]
    d2_torsion_high = accel_bounds["torsion_balance_1e_12_asd"]["D2_upper_hardsphere_kg2_s_mm3"]
    d2_lpf_cons_high = accel_bounds["lpf_prl2018_asd_5p2e_15"]["D2_upper_hardsphere_kg2_s_mm3"]
    d2_lpf_best_high = accel_bounds["lpf_prl2018_asd_1p74e_15"]["D2_upper_hardsphere_kg2_s_mm3"]
    d2_tau_low = smearing_regimes["tau_ell_star_1p4e_34m_nucleon_mass"]["D2_lower_gauss_kg2_s_mm3"]

    assert d2_tau_low > 1e50 * d2_torsion_high, "ell_* ultra-local CQ must be overwhelmingly excluded"
    assert d2_nucl_gauss > 50.0 * d2_lpf_cons_high, "Nucleon-scale ultra-local CQ must be excluded by LPF ASD"

    return {
        "bmv_lossy_readout_thresholds": bmv_thresholds,
        "proven_nogo_tau_ell_star_local_cq": {
            "ell_star_m": L_TAU_STAR,
            "dp_donadi_heating_excess_ratio": dp_tau_star_excess,
            "cq_ultralocal_D2_lower_gauss_kg2_s_mm3": d2_tau_low,
            "cq_excess_over_torsion_upper": d2_tau_low / d2_torsion_high,
            "cq_excess_over_lpf_best_upper": d2_tau_low / d2_lpf_best_high,
        },
        "oppenheim_cq_smearing_lower_bounds": smearing_regimes,
        "acceleration_noise_upper_bounds": accel_bounds,
        "squeezed_window_summary": {
            "nuclear_0p85fm_gauss_vs_torsion_upper_ratio": d2_nucl_gauss / d2_torsion_high,
            "nuclear_0p85fm_gauss_vs_lpf_5p2_upper_ratio": d2_nucl_gauss / d2_lpf_cons_high,
            "nuclear_0p85fm_gauss_vs_lpf_1p74_upper_ratio": d2_nucl_gauss / d2_lpf_best_high,
            "nuclear_0p85fm_hardsphere_vs_lpf_1p74_upper_ratio": d2_nucl_hard / d2_lpf_best_high,
            "atomic_1A_gauss_open_orders_below_lpf_best": math.log10(
                d2_lpf_best_high / smearing_regimes["atomic_1A_exact_fein_stoich"]["D2_lower_gauss_kg2_s_mm3"]
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    assert NATURE_LEVEL_CLOSURE is False
    args = sys.argv[1:] if argv is None else argv
    no_write = "--no-write" in args

    g1 = gate1_literature_benchmarks()
    g2 = gate2_sympy_derivations()
    g3 = gate3_limits_and_tau_confrontation(g1, g2)

    g2_serial = {
        k: v for k, v in g2.items()
        if k not in ("rho_qnd_func", "rho_werner_func", "rho_locdep_func", "W_op", "syms")
    }
    payload = {
        "status": "PASS",
        "nature_level_closure": NATURE_LEVEL_CLOSURE,
        "tau_core_scales_si": {
            "ell_Planck_m": L_PLANCK,
            "ell_tau_star_m": L_TAU_STAR,
        },
        "gate1_literature_benchmarks": g1,
        "gate2_sympy_derivations": g2_serial,
        "gate3_limits_and_tau_confrontation": g3,
    }
    txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    forbidden = "/" + "Users/"
    assert forbidden not in txt and forbidden not in Path(__file__).read_text(encoding="utf-8")

    if not no_write:
        out_dir = Path(__file__).resolve().parent
        out_json = out_dir / "c51_lossy_readout_cq_gravity_bmv_4gate.json"
        out_json.write_text(txt, encoding="utf-8")

    summary = {
        "status": "PASS",
        "bmv_delta_phi_rad": round(g1["bmv_prl2017"]["delta_phi_ent_rad"], 4),
        "dp_tau_star_excess": f"{g3['proven_nogo_tau_ell_star_local_cq']['dp_donadi_heating_excess_ratio']:.2e}",
        "cq_tau_star_excess_over_lpf_best": f"{g3['proven_nogo_tau_ell_star_local_cq']['cq_excess_over_lpf_best_upper']:.2e}",
        "nuclear_0p85fm_gauss_D2_lower": f"{g3['oppenheim_cq_smearing_lower_bounds']['nuclear_0p85fm_gauss_R0']['D2_lower_gauss_kg2_s_mm3']:.2e}",
        "lpf_5p2_D2_upper_hard": f"{g3['acceleration_noise_upper_bounds']['lpf_prl2018_asd_5p2e_15']['D2_upper_hardsphere_kg2_s_mm3']:.2e}",
        "lpf_1p74_D2_upper_hard": f"{g3['acceleration_noise_upper_bounds']['lpf_prl2018_asd_1p74e_15']['D2_upper_hardsphere_kg2_s_mm3']:.2e}",
        "nuclear_vs_lpf_1p74_ratio": round(g3["squeezed_window_summary"]["nuclear_0p85fm_gauss_vs_lpf_1p74_upper_ratio"], 1),
        "atomic_1A_open_orders": round(g3["squeezed_window_summary"]["atomic_1A_gauss_open_orders_below_lpf_best"], 2),
        "bmv_0p314_qnd_VQ_crit": round(g3["bmv_lossy_readout_thresholds"]["bmv_prl2017_0p314rad"]["qnd_VQ_crit_PPT"], 4),
        "bmv_0p314_locdep_q_crit": round(g3["bmv_lossy_readout_thresholds"]["bmv_prl2017_0p314rad"]["local_qubit_depolarizing_q_crit_PPT"], 4),
        "bmv_pi_over_2_locdep_q_crit": round(g3["bmv_lossy_readout_thresholds"]["quarter_turn_pi_over_2"]["local_qubit_depolarizing_q_crit_PPT"], 4),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
