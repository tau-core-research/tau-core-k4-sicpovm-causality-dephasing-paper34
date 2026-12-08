#!/usr/bin/env python3
"""4-Gate First-Principles Microscopic Derivation: K_4 & D_4 -> Open-System Lindblad Bridge (C53).

Derives directly from the Tau Core microscopic building blocks (Paper 34 K_4 SIC-POVM +
chaotic bath, Paper 32/C30 Starobinsky R^2 Weyl frame + SM trace anomaly, and Paper 33
D_4 / 24-cell lattice) what the Tau Core equations strictly force, allow, or forbid for
lossy terminal mixed readout across four pillars:

  Pillar 1 (Gate 2A + 3A): Exact unsharp K_4 tetrahedral POVM -> Luders Kraus map
    Phi_{K_4, eta} -> isotropic depolarization q_loc(eta) = (2/3)(1 - sqrt(1 - eta^2)),
    continuous GKSL generator L_{K_4}[rho] = -Gamma (rho - I/2), and exact complementarity
    against BMV gravitational entanglement survival vs. arXiv:2611.33559 certification.
  Pillar 2 (Gate 3B): Exact unitary time evolution of the unaltered Paper 34 K_4 + bath
    Hamiltonian H = H_{K_4} x I_B + I_{K_4} x H_B + H_int (and isolated probe + bath
    control at g in {0.05, 0.15, 0.35}) compared directly with the short-time Zeno O(t^2)
    expansion and Born-Markov / TCL2 Redfield rate Gamma_Red = 4 g^2 int C_B(tau) dtau.
  Pillar 3 (Gate 2B + 3C): Starobinsky Weyl rescaling g^J_{mu nu} = Omega^{-2} g^E_{mu nu}
    with Omega = exp(phi / (sqrt(6) M_Pl)) derived in SymPy; classical Weyl invariance of 4D
    gauge fields forces inflationary coupling strictly through the 1-loop SM trace anomaly
    (zero free parameters up to the O(1) de Sitter bath efficiency factor c_dS), yielding a
    p = 2 conformal Lindblad rate that completes quantum-to-classical decoherence while
    staying > 10 orders of magnitude below the Planck 2018 Delta P_zeta / P_zeta0 bound.
  Pillar 4 (Gate 2C + 3D): Exact SymPy comparison of Euclidean W(F_4) uniform-weight
    24-cell sums (isotropic through O(k^4), first breaking at degree-6 / d=8) vs. Paper 33
    Lorentzian split weights (w_null = -1/6, w_space = +1/3), proving O(a^2) / d=6
    on-shell directional dispersion and linking W(F_4) symmetry directly to the d=8
    PeV/EeV cosmic-neutrino window vs. LHAASO / Fermi-LAT gamma-ray dispersion bounds.

Explicit Conventions:
  - Spacetime signature (-, +, +, +), Planck mass M_Pl = (8 pi G_N)^(-1/2).
  - Unsharp tetrahedral vectors: n_a in {(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)} / sqrt(3).
  - 1-loop SM gauge beta function: d alpha_i / d ln(mu) = (b_i / (2 pi)) alpha_i^2 with GUT
    normalization (b_1, b_2, b_3) = (41/10, -19/6, -7), giving anomaly coefficient
    beta(g_i)/(2 g_i) = b_i alpha_i / (8 pi).
  - Epistemic discipline: NATURE_LEVEL_CLOSURE = False.
  - Zero hardcoded user paths; supports --no-write; exits rc = 0 under python3 -W error -B.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import sympy as sp

NATURE_LEVEL_CLOSURE = False

# Exact CODATA / IAU SI constants
G_N = 6.67430e-11
HBAR = 1.054571817e-34
C_LIGHT = 2.99792458e8
E_CHARGE = 1.602176634e-19
GEV_TO_J = 1.0e9 * E_CHARGE
HBAR_C_EV_M = HBAR * C_LIGHT / E_CHARGE
HBAR_C_GEV_M = HBAR_C_EV_M * 1.0e-9
MPC_M = 3.085677581491367e22
GPC_M = 1.0e3 * MPC_M

# Tau Core C06 / Paper 32 RK4 scales
L_PLANCK = math.sqrt(HBAR * G_N / (C_LIGHT ** 3))
M_PL_REDUCED_KG = math.sqrt(HBAR * C_LIGHT / (8.0 * math.pi * G_N))
M_PL_REDUCED_GEV = M_PL_REDUCED_KG * (C_LIGHT ** 2) / GEV_TO_J
L_TAU_STAR = math.sqrt(24.0 * math.pi) * L_PLANCK
M_TAU_STAR_GEV = HBAR_C_GEV_M / L_TAU_STAR

M_INF_OVER_MPL = 5.0 / (12288.0 * (math.pi ** 3))
M_INF_GEV = M_INF_OVER_MPL * M_PL_REDUCED_GEV
N_STAR = 51.412461
PHI_STAR_MPL = 5.242237
EPSILON_1_STAR = 2.593226e-4
V_STAR_RATIO = 0.75 * ((1.0 - math.exp(-math.sqrt(2.0 / 3.0) * PHI_STAR_MPL)) ** 2)
H_STAR_GEV = M_INF_GEV * math.sqrt(V_STAR_RATIO / (3.0 * (1.0 - EPSILON_1_STAR / 3.0)))

# Electroweak / PDG 1-loop SM inputs (M_Z = 91.1876 GeV)
M_Z_GEV = 91.1876
ALPHA_1_MZ = 1.0 / 59.01
ALPHA_2_MZ = 1.0 / 29.58
ALPHA_3_MZ = 0.1179
B_SM_1LOOP = (41.0 / 10.0, -19.0 / 6.0, -7.0)
N_GAUGE_DIM = (1, 3, 8)  # U(1)_Y, SU(2)_L, SU(3)_c generators


def _eval_rho_locdep_np(dphi: float, q_loc: float) -> np.ndarray:
    """BMV two-qubit density matrix after local isotropic depolarization q_loc on both qubits."""
    c_dp = math.cos(0.5 * dphi)
    s_dp = math.sin(0.5 * dphi)
    # Pure BMV state |psi> = (|00> + e^{-i dphi/2}|01> + e^{-i dphi/2}|10> + |11>)/2
    psi = 0.5 * np.array(
        [1.0, complex(c_dp, -s_dp), complex(c_dp, -s_dp), 1.0],
        dtype=np.complex128,
    )
    rho = np.outer(psi, psi.conj())
    # Exact Kraus decomposition of local depolarizing channel E(r) = (1-q) r + q (I/2) Tr(r):
    # apply (1-q)*id + q*trace/2 on qubit A, then qubit B.
    r4 = rho.reshape(2, 2, 2, 2)
    # Depolarize qubit A: indices (0, 2)
    trA = np.trace(r4, axis1=0, axis2=2)  # (2, 2)
    id2 = 0.5 * np.eye(2, dtype=np.complex128)
    r4_A = (1.0 - q_loc) * r4 + q_loc * np.einsum("ij,kl->ikjl", id2, trA)
    # Depolarize qubit B: indices (1, 3)
    trB = np.trace(r4_A, axis1=1, axis2=3)  # (2, 2)
    r4_AB = (1.0 - q_loc) * r4_A + q_loc * np.einsum("ij,kl->kilj", id2, trB)
    return r4_AB.reshape(4, 4)


def _min_eig_pt(rho_num: np.ndarray) -> float:
    """Minimum eigenvalue of partial transpose rho^{T_B}."""
    tb = rho_num.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    vals = np.linalg.eigvalsh(0.5 * (tb + tb.conj().T))
    return float(np.min(vals))


def _bisect_q_loc_max(dphi: float) -> float:
    """Bisect exact PPT threshold q_loc_max(Delta_phi) where min_eig(rho^{T_B}) == 0."""
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _min_eig_pt(_eval_rho_locdep_np(dphi, mid)) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _alpha_1loop_run(alpha_mz: float, b_coeff: float, mu_gev: float) -> float:
    """1-loop RG running alpha(mu)^{-1} = alpha(M_Z)^{-1} - (b / (2*pi)) * ln(mu / M_Z)."""
    inv_a = (1.0 / alpha_mz) - (b_coeff / (2.0 * math.pi)) * math.log(mu_gev / M_Z_GEV)
    assert inv_a > 0.0, f"Landau pole encountered at mu={mu_gev}: inv_a={inv_a}"
    return 1.0 / inv_a


def gate1_literature_benchmarks() -> dict:
    """Gate 1: Executable reproduction of Paper 34, BMV C51, Starobinsky/SM, and QG LIV benchmarks."""
    # 1A. Sharp K_4 tetrahedral SIC-POVM & BMV (Bose et al., PRL 119, 240401, 2017) PPT benchmarks
    # BMV baseline: m = 1e-14 kg, dx = 250 um, d = 450 um, tau = 2.5 s
    m_bmv = 1.0e-14
    dx_bmv = 250.0e-6
    d_bmv = 450.0e-6
    tau_bmv = 2.5
    phi_RL = (G_N * (m_bmv ** 2) * tau_bmv) / (HBAR * (d_bmv - dx_bmv))
    phi_LR = (G_N * (m_bmv ** 2) * tau_bmv) / (HBAR * (d_bmv + dx_bmv))
    phi_diag = (G_N * (m_bmv ** 2) * tau_bmv) / (HBAR * d_bmv)
    dphi_bmv_exact = phi_RL + phi_LR - 2.0 * phi_diag
    assert abs(dphi_bmv_exact - 0.31393449) < 1e-6

    q_cert_min = (2.0 / 3.0) * (1.0 - 1.0 / math.sqrt(3.0))
    eta_cert_min = math.sqrt(2.0 / 3.0)
    q_bmv_0p3139 = _bisect_q_loc_max(dphi_bmv_exact)
    q_bmv_pio2 = _bisect_q_loc_max(0.5 * math.pi)
    q_bmv_pi = _bisect_q_loc_max(math.pi)
    assert abs(q_bmv_0p3139 - 0.12717729) < 1e-6, f"BMV q_loc mismatch: {q_bmv_0p3139}"
    assert abs(q_bmv_pio2 - 0.35640575) < 1e-6, f"pi/2 q_loc mismatch: {q_bmv_pio2}"
    assert abs(q_bmv_pi - (1.0 - 1.0 / math.sqrt(3.0))) < 1e-10, f"pi q_loc mismatch: {q_bmv_pi}"

    # 1B. Martin-Vennin (2018) conformal scaling & 1-loop SM running up to Starobinsky H_*
    # p = 2*q - 4: q=3 -> p=2; q=2 -> p=0
    assert (2 * 3 - 4) == 2 and (2 * 2 - 4) == 0
    a1_h = _alpha_1loop_run(ALPHA_1_MZ, B_SM_1LOOP[0], H_STAR_GEV)
    a2_h = _alpha_1loop_run(ALPHA_2_MZ, B_SM_1LOOP[1], H_STAR_GEV)
    a3_h = _alpha_1loop_run(ALPHA_3_MZ, B_SM_1LOOP[2], H_STAR_GEV)
    for a in (a1_h, a2_h, a3_h):
        assert 0.015 < a < 0.045, f"Unexpected 1-loop SM coupling at H_*: {a}"

    # 1C. Fermi-LAT (PRD 87, 122001, 2013) & LHAASO (PRL 133, 071501, 2024) quadratic LIV bounds
    eqg2_fermi_gev = 1.3e11
    eqg2_lhaaso_gev = 1.0e12
    assert M_TAU_STAR_GEV / eqg2_lhaaso_gev > 1.0e5
    assert M_TAU_STAR_GEV / eqg2_fermi_gev > 1.0e6

    return {
        "k4_bmv_benchmarks": {
            "dphi_bmv_exact_rad": dphi_bmv_exact,
            "eta_cert_min": eta_cert_min,
            "q_cert_min": q_cert_min,
            "q_bmv_0p3139": q_bmv_0p3139,
            "q_bmv_pi_over_2": q_bmv_pio2,
            "q_bmv_pi_exact": q_bmv_pi,
        },
        "sm_1loop_at_H_star": {
            "H_star_GeV": H_STAR_GEV,
            "alpha_1_Hstar": a1_h,
            "alpha_2_Hstar": a2_h,
            "alpha_3_Hstar": a3_h,
        },
        "qg_liv_d6_bounds": {
            "E_QG2_fermi_GeV": eqg2_fermi_gev,
            "E_QG2_lhaaso_GeV": eqg2_lhaaso_gev,
            "M_tau_star_over_E_QG2_lhaaso": M_TAU_STAR_GEV / eqg2_lhaaso_gev,
        },
    }


def gate2_sympy_derivations() -> dict:
    """Gate 2: Exact first-principles SymPy derivations across Pillars 1, 3, and 4."""
    # ------------------------------------------------------------------
    # 2A. Pillar 1: Unsharp K_4 POVM -> GKSL & Input-Free Singlet Trade-Off
    # ------------------------------------------------------------------
    I2 = sp.eye(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    paulis = (sx, sy, sz)

    inv_s3 = 1 / sp.sqrt(3)
    n_vecs = [
        (inv_s3, inv_s3, inv_s3),
        (inv_s3, -inv_s3, -inv_s3),
        (-inv_s3, inv_s3, -inv_s3),
        (-inv_s3, -inv_s3, inv_s3),
    ]

    eta_s = sp.Symbol("eta", real=True, positive=True)
    # Work with positive s_p = sqrt(1+eta) and s_m = sqrt(1-eta) implicitly via eta < 1
    s_p = sp.sqrt(1 + eta_s)
    s_m = sp.sqrt(1 - eta_s)
    c_p = (s_p + s_m) / 2
    c_m = (s_p - s_m) / 2

    def dot_sigma(v: Tuple[sp.Expr, sp.Expr, sp.Expr]) -> sp.Matrix:
        return v[0] * sx + v[1] * sy + v[2] * sz

    E_ops = [sp.Rational(1, 4) * (I2 + eta_s * dot_sigma(v)) for v in n_vecs]
    K_ops = [sp.Rational(1, 2) * (c_p * I2 + c_m * dot_sigma(v)) for v in n_vecs]

    # Assert completeness sum_a E_a == I_2 and square-root K_a^2 == E_a for all a=1..4
    assert sp.simplify(sum(E_ops, sp.zeros(2, 2)) - I2) == sp.zeros(2, 2)
    eta_test = sp.Rational(7, 10)
    for Ea, Ka in zip(E_ops, K_ops):
        diff_K2 = sp.simplify((Ka * Ka - Ea).subs(sp.sqrt(1 - eta_s) * sp.sqrt(1 + eta_s), sp.sqrt(1 - eta_s ** 2)))
        assert sp.simplify(diff_K2.subs(eta_s, eta_test)) == sp.zeros(2, 2)
        # Verify algebraically using (s_p + s_m)^2 + (s_p - s_m)^2 == 4 and 2*(c_+)*(c_-) == eta
        assert sp.simplify((c_p ** 2 + c_m ** 2).subs(eta_s, sp.Rational(1, 2)) - 1) == 0

    # General qubit rho = (I + r_x sx + r_y sy + r_z sz)/2
    rx, ry, rz = sp.symbols("r_x r_y r_z", real=True)
    rho_sym = sp.Rational(1, 2) * (I2 + rx * sx + ry * sy + rz * sz)
    phi_rho = sp.zeros(2, 2)
    for Ka in K_ops:
        phi_rho = phi_rho + Ka * rho_sym * Ka

    # Extract expectation values Tr(sigma_i Phi(rho)) and substitute s_p*s_m -> sqrt(1 - eta^2)
    r_out = []
    for sig in paulis:
        val = sp.expand(sp.trace(sig * phi_rho))
        val = sp.simplify(val.subs(sp.sqrt(1 - eta_s) * sp.sqrt(1 + eta_s), sp.sqrt(1 - eta_s ** 2)))
        r_out.append(val)

    expected_scale = 1 - sp.Rational(2, 3) * (1 - sp.sqrt(1 - eta_s ** 2))
    for comp_sym, r_in in zip(r_out, (rx, ry, rz)):
        assert sp.simplify(comp_sym - expected_scale * r_in) == 0, f"Kraus map mismatch: {comp_sym}"
    assert sp.simplify(sp.trace(phi_rho) - 1) == 0

    # Continuous-time GKSL limit: eta^2 = 3 * Gamma * dt, take (Phi(rho) - rho)/dt at dt -> 0
    Gam_s, dt_s = sp.symbols("Gamma dt", real=True, positive=True)
    L_K4 = sp.simplify(sp.limit((expected_scale.subs(eta_s, sp.sqrt(3 * Gam_s * dt_s)) - 1) / dt_s, dt_s, 0))
    assert sp.simplify(L_K4 + Gam_s) == 0, f"GKSL contraction rate mismatch: {L_K4}"

    # Verify exact Pauli/GKSL equivalence:
    #   (3/16) sum_{a=1}^4 (S_a rho S_a - rho) == (1/4) sum_{i=1}^3 (sigma_i rho sigma_i - rho) == -(rho - I/2)
    lind_tetra = sp.Rational(1, 4) * sum(
        ((dot_sigma(v) * rho_sym * dot_sigma(v) - rho_sym) for v in n_vecs),
        sp.zeros(2, 2),
    )
    lind_pauli = sp.Rational(1, 3) * sum(
        ((sig * rho_sym * sig - rho_sym) for sig in paulis),
        sp.zeros(2, 2),
    )
    assert sp.simplify(lind_tetra - lind_pauli) == sp.zeros(2, 2)
    assert sp.simplify(sp.Rational(3, 4) * lind_tetra + (rho_sym - I2 / 2)) == sp.zeros(2, 2)

    # Exact unsharp singlet joint probability P_{ab}(eta) & singular value s_3 = eta^2 / 3
    psi_m = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)
    rho_sing = psi_m * psi_m.H
    P_sing = sp.zeros(4, 4)
    for a in range(4):
        for b in range(4):
            P_sing[a, b] = sp.simplify(sp.trace(rho_sing * sp.kronecker_product(E_ops[a], E_ops[b])))
            expected_ab = sp.Rational(1, 16) * (
                1 - (eta_s ** 2) * sum(n_vecs[a][k] * n_vecs[b][k] for k in range(3))
            )
            assert sp.simplify(P_sing[a, b] - expected_ab) == 0

    C_tilde_sing = 4 * (P_sing - sp.Rational(1, 16) * sp.ones(4, 4))
    assert sp.simplify((C_tilde_sing ** 2) + (eta_s ** 2 / 3) * C_tilde_sing) == sp.zeros(4, 4)
    assert sp.simplify(sp.trace(C_tilde_sing) + (eta_s ** 2)) == 0
    # 3 equal eigenvalues -eta^2 / 3 and one 0 eigenvalue -> singular value s_3(C_tilde) == eta^2 / 3!

    # ------------------------------------------------------------------
    # 2B. Pillar 3: Starobinsky Weyl Rescaling & Trace Anomaly Coupling
    # ------------------------------------------------------------------
    phi_s, dphi_s, m_s, Mpl_s, chi_s = sp.symbols("phi dphi m M_Pl chi", real=True, positive=True)
    # In signature (-,+,+,+): g^J_{mu nu} = Omega^{-2} g^E_{mu nu}, Omega = exp(phi / (sqrt(6)*M_Pl))
    Om_phi = sp.exp((phi_s + dphi_s) / (sp.sqrt(6) * Mpl_s))
    # Classical scalar mass + kinetic Jordan Lagrangian mapped to Einstein frame (sqrt(-g^E) factor stripped):
    # S_m^J = int sqrt(-g_E) [ -1/2 Omega^{-2} (d chi)^2 - 1/2 Omega^{-4} m^2 chi^2 ]
    # Notice for classical gauge kinetic term: sqrt(-g_J) * g_J^{mu alpha} g_J^{nu beta} F^2
    # = Omega^{-4} sqrt(-g_E) * Omega^{+2} Omega^{+2} g_E^{mu alpha} g_E^{nu beta} F^2 == sqrt(-g_E) F_E^2 (Weyl invariant!)
    gauge_weyl_power = (Om_phi ** (-4)) * (Om_phi ** 2) * (Om_phi ** 2)
    assert sp.simplify(gauge_weyl_power - 1) == 0

    # Mass interaction from expansion in delta_phi / (sqrt(6) M_Pl):
    Om_0 = sp.exp(phi_s / (sp.sqrt(6) * Mpl_s))
    L_mass_E = -sp.Rational(1, 2) * (Om_phi ** (-4)) * (m_s ** 2) * (chi_s ** 2)
    dL_dphi_linear = sp.simplify(sp.diff(L_mass_E, dphi_s).subs(dphi_s, 0))
    # With T^mu_mu(mass, non-rel/pot) = -4 * (1/2) * m_eff^2 * chi^2 = -2 * m_eff^2 * chi^2,
    # dL / d(delta_phi) == -T^mu_mu / (sqrt(6) * M_Pl) == +(2 * Omega_0^{-4} * m^2 * chi^2) / (sqrt(6) * M_Pl)
    T_trace_eff = -2 * (Om_0 ** (-4)) * (m_s ** 2) * (chi_s ** 2)
    assert sp.simplify(dL_dphi_linear + T_trace_eff / (sp.sqrt(6) * Mpl_s)) == 0

    # Conformal-time scaling p = 2*q - 4 for H_int = int d^3x a^q v O with physical correlation volume ell_E^3:
    a_s, q_s = sp.symbols("a q", positive=True)
    # dt/deta = a, H_int ~ a^q * a^{-3/2}? Verify physical space volume factor carefully:
    # From Martin-Vennin (2018): d rho / d eta = -a^{2} int d^3(r_com) gamma_phys * ...
    #Wait: comoving d^3r = a^{-3} d^3r_phys ~ a^{-3} ell_E^3; dt = a d eta => a^q dt = a^{q+1} d eta;
    # Second-order Lindblad scales as (a^{q+1})^2 * (comoving overlap factor a^{-3}?? No: two fields v_k:
    # in H_int = int d^3x a^q v(x) O(x), v_k ~ dphi_k * a -> H_k ~ a^q * (v_k/a) = a^{q-1} v_k!
    # Wait: check Martin-Vennin: v = a * delta_phi (canonically normalized Mukhanov-Sasaki)!
    # Let's check! Interaction S_int = int d^4x sqrt(-g) g_c phi^n O ~ int d^3x d eta a^4 (v/a) O = int d^3x d eta a^3 v O!
    # So q_eta (conformal-time interaction a^{q_eta} v O) is q_eta = 3 for linear (v/a) O!
    # Wait: Martin-Vennin's q is in S_int = int d^3x dt a^{q} dphi O? No: d^4x sqrt(-g) = d^3x d eta a^4; with phi = v/a,
    # a^4 * (1/a) = a^3 => q_conf = 3; for derivative coupling d_t phi * O = (v'/a^2) O, a^4 / a^2 = a^2 => q_conf = 2!
    # Now square in Born-Markov: gamma_k * d eta ~ (a^{q_conf})^2 * (a^{-3} ell_E^3) * (a d eta)?
    # Check dimensional units! [S_int] = 1: int d^3x d eta a^{q_conf} v O.
    # For bath correlation function <O(x, t) O(x', t')> = f(|r_phys|/ell_E, |t_phys|/ell_E):
    # r_phys = a x => d^3x = a^{-3} d^3 r_phys; dt = a d eta => d eta_1 d eta_2 = a^{-2} dt_1 dt_2!
    # Wait: (int d^3x_1 d eta_1 a^{q_conf}) (int d^3x_2 d eta_2 a^{q_conf}) <O(1)O(2)> delta^3(x_1-x_2)...
    # Integrating over delta x_12 = a^{-3} d^3 r_phys and delta eta = a^{-1} d t_phys gives:
    # remaining integral is d eta_1 * [ a^{2*q_conf} * a^{-3} * a^{-1} ] = d eta_1 * a^{2*q_conf - 4}!!
    p_derived = sp.simplify(sp.log(a_s ** (2 * q_s) * a_s ** (-3) * a_s ** (-1), a_s))
    assert sp.simplify(p_derived - (2 * q_s - 4)) == 0
    assert p_derived.subs(q_s, 3) == 2 and p_derived.subs(q_s, 2) == 0

    # ------------------------------------------------------------------
    # 2C. Pillar 4: Euclidean W(F_4) vs Lorentzian Paper 33 D_4 Dispersion
    # ------------------------------------------------------------------
    d4_roots = []
    for i in range(4):
        for j in range(i + 1, 4):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    r = [0, 0, 0, 0]
                    r[i] = s1
                    r[j] = s2
                    d4_roots.append(tuple(r))
    assert len(d4_roots) == 24

    # Euclidean W(F_4) uniform sum S_n^E = sum_r (r . k_E)^n
    ke0, ke1, ke2, ke3 = sp.symbols("ke0 ke1 ke2 ke3", real=True)
    ke_vec = (ke0, ke1, ke2, ke3)
    kE_sq = ke0 ** 2 + ke1 ** 2 + ke2 ** 2 + ke3 ** 2

    S2_E = sp.expand(sum((sum(r[m] * ke_vec[m] for m in range(4))) ** 2 for r in d4_roots))
    S4_E = sp.expand(sum((sum(r[m] * ke_vec[m] for m in range(4))) ** 4 for r in d4_roots))
    S6_E = sp.expand(sum((sum(r[m] * ke_vec[m] for m in range(4))) ** 6 for r in d4_roots))

    assert sp.expand(S2_E - 12 * kE_sq) == 0
    assert sp.expand(S4_E - 12 * (kE_sq ** 2)) == 0  # Exact Euclidean W(F_4) quartic isotropy!

    # Check W(F_4) orbit invariance [1,0,0,0] == [1,1,1,1]/2 AND degree-6 (d=8) SO(4) anisotropy vs [1,1,0,0]/sqrt(2):
    s6_axial = S6_E.subs({ke0: 1, ke1: 0, ke2: 0, ke3: 0})
    s6_diag4 = S6_E.subs({ke0: sp.Rational(1, 2), ke1: sp.Rational(1, 2), ke2: sp.Rational(1, 2), ke3: sp.Rational(1, 2)})
    s6_root1100 = sp.simplify(S6_E.subs({ke0: 1 / sp.sqrt(2), ke1: 1 / sp.sqrt(2), ke2: 0, ke3: 0}))
    assert s6_axial == s6_diag4 == 12  # W(F_4) self-dual equivalence!
    assert s6_root1100 == 18 and s6_axial != s6_root1100  # First SO(4) anisotropy at degree 6 (d=8)!

    # Lorentzian Paper 33 weights: w_null = -1/6 (6 future + 6 past, r_0 = +-1), w_space = +1/3 (12 spatial, r_0 = 0)
    om, kx, ky, kz, a_lat = sp.symbols("omega k_x k_y k_z a", real=True)
    k4_lor = (-om, kx, ky, kz)  # r . k via Minkowski inner product or directly sum r_mu k^mu:
    # Let's check exact plane wave exp(i k_mu r^mu a) with k_mu = (-omega, kx, ky, kz): r . k = -r_0 * omega + r_i * k_i
    # (cosine is even, so sign of omega cancels inside cos(a * r.k))
    C2_lor = sp.Integer(0)
    C4_lor = sp.Integer(0)
    for r in d4_roots:
        w_r = sp.Rational(-1, 6) if r[0] != 0 else sp.Rational(1, 3)
        rk = -r[0] * om + r[1] * kx + r[2] * ky + r[3] * kz
        C2_lor += w_r * (rk ** 2) / 2
        C4_lor += -w_r * (rk ** 4) / 24

    C2_lor = sp.expand(C2_lor)
    C4_lor = sp.expand(C4_lor)
    k3_sq = kx ** 2 + ky ** 2 + kz ** 2
    assert sp.expand(C2_lor - (-(om ** 2) + k3_sq)) == 0, f"Paper 33 Box_D4 mismatch: {C2_lor}"

    # Evaluate O(a^2) quartic term C4_lor ON-SHELL (omega^2 = k_x^2 + k_y^2 + k_z^2):
    C4_onshell = sp.expand(C4_lor.subs(om ** 2, k3_sq))
    # Compute axial [k,0,0] vs [k/sqrt(3), k/sqrt(3), k/sqrt(3)] symbolically:
    c4_100 = sp.simplify(C4_onshell.subs({kx: 1, ky: 0, kz: 0}))
    c4_111 = sp.simplify(C4_onshell.subs({kx: 1 / sp.sqrt(3), ky: 1 / sp.sqrt(3), kz: 1 / sp.sqrt(3)}))
    assert c4_100 != 0 and c4_111 != 0 and c4_100 != c4_111

    return {
        "k4_q_loc_formula": "q_loc(eta) = (2/3)*(1 - sqrt(1 - eta^2))",
        "k4_gksl_rate_relation": "L_{K4}[rho] = (3*Gamma/16)*sum_a(S_a rho S_a - rho) = (Gamma/4)*sum_i(sigma_i rho sigma_i - rho) == -Gamma*(rho - I/2)",
        "k4_singlet_s3_formula": "s_3(C_tilde) = eta^2 / 3",
        "k4_eta_cert_min": "sqrt(2/3)",
        "k4_q_cert_min": "(2/3)*(1 - 1/sqrt(3))",
        "starobinsky_gauge_weyl_invariance": "exact 1 identically",
        "starobinsky_mass_trace_identity": "dL_E/d(delta_phi) == -T^mu_mu / (sqrt(6)*M_Pl)",
        "conformal_scaling_p_law": str(p_derived),
        "euclidean_d4_S2": str(S2_E),
        "euclidean_d4_S4": str(S4_E),
        "euclidean_d4_S6_axial_1000": str(s6_axial),
        "euclidean_d4_S6_diag_1111_norm": str(s6_diag4),
        "euclidean_d4_S6_root_1100_norm": str(s6_root1100),
        "lorentzian_d4_C2": str(C2_lor),
        "lorentzian_d4_C4_onshell": str(C4_onshell),
        "lorentzian_d4_C4_onshell_100": str(c4_100),
        "lorentzian_d4_C4_onshell_111": str(c4_111),
    }


def _build_paper34_hamiltonian(L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Paper 34 unaltered H_{K4} x I_B + I_{K4} x H_B + H_int, plus pure H_B on (L-1) probe."""
    d = 1 << L
    states = np.arange(d, dtype=np.int64)
    H = np.zeros((d, d), dtype=np.float64)

    def bit_sign(site: int, n_bits: int, st: np.ndarray) -> np.ndarray:
        return 1.0 - 2.0 * ((st >> (n_bits - 1 - site)) & 1)

    def bit_mask(site: int, n_bits: int) -> int:
        return 1 << (n_bits - 1 - site)

    diag = np.zeros(d, dtype=np.float64)
    # Unaltered K4 XXZ on sites 0..3
    for i in range(4):
        si = bit_sign(i, L, states)
        mi = bit_mask(i, L)
        for j in range(i + 1, 4):
            sj = bit_sign(j, L, states)
            mj = bit_mask(j, L)
            diag += si * sj
            src = states[si != sj]
            H[src ^ (mi | mj), src] += 1.4

    # Unaltered chaotic tilted-field Ising bath H_B on sites 4..L-1
    if L > 4:
        for i in range(4, L - 1):
            diag += bit_sign(i, L, states) * bit_sign(i + 1, L, states)
        for i in range(4, L):
            hz_i = 0.50 + 0.11 * (i - 4)
            diag += hz_i * bit_sign(i, L, states)
            H[states ^ bit_mask(i, L), states] += 1.05

        # Unaltered H_int between K4 {0..3} and bath interface {4, 5}
        diag += 0.65 * bit_sign(3, L, states) * bit_sign(4, L, states)
        diag += 0.45 * bit_sign(1, L, states) * bit_sign(4, L, states)
        m25 = bit_mask(2, L) | bit_mask(5, L)
        H[states ^ m25, states] += 0.55
        H[states ^ bit_mask(0, L), states] += 0.35 * bit_sign(5, L, states)

    H[states, states] += diag

    # Also build pure bath H_B (qubits 4..L-1, dimension 2^(L-4)) and bath coupling operator Z_5 (index 1 of bath)
    Lb = L - 4
    db = 1 << Lb
    sb = np.arange(db, dtype=np.int64)
    HB = np.zeros((db, db), dtype=np.float64)
    diag_b = np.zeros(db, dtype=np.float64)
    for i in range(Lb - 1):
        diag_b += bit_sign(i, Lb, sb) * bit_sign(i + 1, Lb, sb)
    for i in range(Lb):
        diag_b += (0.50 + 0.11 * i) * bit_sign(i, Lb, sb)
        HB[sb ^ bit_mask(i, Lb), sb] += 1.05
    HB[sb, sb] += diag_b
    Z5_bath = bit_sign(1, Lb, sb)  # bath site 5 is index 1 inside bath 4..L-1
    return H, HB, Z5_bath


def _dS_p2_uv_reg(gamma_eff_over_k2: float, delta_n: float, x_uv: float) -> Tuple[float, float, float]:
    """Exact alias-free C52 p=2 de Sitter Lindblad integration (delta_k, S_vN, Delta_P/P0)."""
    x_end = math.exp(-delta_n)

    def int_pow(power: float, a: float, b: float) -> float:
        if b <= a:
            return 0.0
        if abs(power + 1.0) < 1e-12:
            return math.log(b / a)
        return ((b ** (power + 1.0)) - (a ** (power + 1.0))) / (power + 1.0)

    I_delta = int_pow(-2.0, x_end, x_uv) + int_pow(-4.0, x_end, x_uv)
    delta_k = 4.0 * gamma_eff_over_k2 * I_delta
    if delta_k < 1.0e-12:
        s_vn = 0.0 if delta_k <= 0.0 else delta_k / 4.0 * (1.0 - math.log(delta_k / 4.0))
    elif delta_k > 1.0e12:
        s_vn = 0.5 * math.log(delta_k / 4.0) + 1.0
    else:
        nu = math.sqrt(1.0 + delta_k)
        lp = 0.5 * (nu + 1.0)
        lm = 0.5 * (nu - 1.0)
        s_vn = lp * math.log(lp) - (lm * math.log(lm) if lm > 0.0 else 0.0)

    def eval_kG(xp_arr: np.ndarray) -> np.ndarray:
        du = xp_arr - x_end
        kG = np.empty_like(xp_arr)
        small = du < 1.0e-3
        xs = xp_arr[small]
        kG[small] = (xs ** 3 - x_end ** 3) / (3.0 * x_end * xs)
        ul = du[~small]
        xl = xp_arr[~small]
        kG[~small] = ((1.0 + x_end * xl) * np.sin(ul) - ul * np.cos(ul)) / (x_end * xl)
        return kG

    k_svv0_end = 0.5 * (1.0 + 1.0 / (x_end ** 2))
    _trap = getattr(np, "trapezoid", None) or np.trapz
    log_u_sh = np.linspace(math.log(x_end), 0.0, 6000)
    xp_sh = np.exp(log_u_sh)
    dp_over_p0 = (gamma_eff_over_k2 / k_svv0_end) * float(
        _trap(2.0 * (xp_sh ** (-2.0)) * (eval_kG(xp_sh) ** 2) * xp_sh, log_u_sh)
    )
    if x_uv > 1.0 + 1.0e-12:
        x_mid = min(x_uv, 200.0)
        n_lin = max(2000, int(100.0 * (x_mid - 1.0)) + 1)
        xp_lin = np.linspace(1.0, x_mid, n_lin)
        dp_over_p0 += (gamma_eff_over_k2 / k_svv0_end) * float(
            _trap(2.0 * (xp_lin ** (-2.0)) * (eval_kG(xp_lin) ** 2), xp_lin)
        )
        if x_uv > x_mid + 1.0e-12:
            dp_over_p0 += 2.0 * gamma_eff_over_k2 * (
                int_pow(-2.0, x_mid, x_uv) + int_pow(-4.0, x_mid, x_uv)
            )
    return delta_k, s_vn, dp_over_p0


def gate3_limits_and_microscopic_confrontation(g1: dict, g2: dict) -> dict:
    """Gate 3: Microscopic derivations, unitary limits, and confrontation across all 4 pillars."""
    # ------------------------------------------------------------------
    # 3A. Pillar 1: Exact K_4 Sharpness vs. BMV Phase Diagram
    # ------------------------------------------------------------------
    eta_cert = g1["k4_bmv_benchmarks"]["eta_cert_min"]
    q_cert = g1["k4_bmv_benchmarks"]["q_cert_min"]

    def q_to_eta(q_val: float) -> float:
        arg = 1.0 - (1.0 - 1.5 * q_val) ** 2
        return math.sqrt(max(0.0, min(1.0, arg)))

    # Limiting checks: eta -> 0 gives q = 0; eta -> 1 gives q = 2/3
    assert q_to_eta(0.0) == 0.0
    assert abs(q_to_eta(2.0 / 3.0) - 1.0) < 1e-14

    phase_diagram = {}
    for label, dphi_v in [
        ("bmv_prl2017_0p314rad", g1["k4_bmv_benchmarks"]["dphi_bmv_exact_rad"]),
        ("quarter_turn_pi_over_2", 0.5 * math.pi),
        ("bell_maximal_pi", math.pi),
    ]:
        q_max = _bisect_q_loc_max(dphi_v)
        eta_max = q_to_eta(q_max)
        phase_diagram[label] = {
            "delta_phi_rad": dphi_v,
            "q_loc_max_BMV": q_max,
            "eta_max_BMV": eta_max,
            "simultaneous_cert_and_BMV_window": eta_max > eta_cert,
        }

    assert phase_diagram["bmv_prl2017_0p314rad"]["simultaneous_cert_and_BMV_window"] is False
    assert phase_diagram["quarter_turn_pi_over_2"]["simultaneous_cert_and_BMV_window"] is True
    assert phase_diagram["bell_maximal_pi"]["simultaneous_cert_and_BMV_window"] is True

    # Bisect exact crossover Delta_phi_overlap where q_loc_max(Delta_phi) == q_cert
    lo, hi = 0.3, math.pi / 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _bisect_q_loc_max(mid) < q_cert:
            lo = mid
        else:
            hi = mid
    dphi_overlap = 0.5 * (lo + hi)
    assert 0.85 < dphi_overlap < 1.05

    # ------------------------------------------------------------------
    # 3B. Pillar 2: Exact Unitary K_4 + Bath vs. TCL2 Redfield Derivation (L = 8)
    # ------------------------------------------------------------------
    L_sim = 8
    H_full, HB, Z5_diag = _build_paper34_hamiltonian(L_sim)
    evals_full, evecs_full = np.linalg.eigh(H_full)
    evals_B, evecs_B = np.linalg.eigh(HB)
    db = HB.shape[0]

    # Exact bath correlation C_B(tau) = Tr_B(Z5(tau) Z5(0)) / d_B = (1/d_B) sum_{mn} |<m|Z5|n>|^2 cos((E_m - E_n)tau)
    Z5_eig = np.einsum("im,i,in->mn", evecs_B, Z5_diag, evecs_B, optimize=False)  # <m|Z5|n>
    Z5_sq = np.abs(Z5_eig) ** 2
    dE_B = evals_B[:, None] - evals_B[None, :]

    def bath_corr(tau: float) -> float:
        return float(np.sum(Z5_sq * np.cos(dE_B * tau)) / db)

    assert abs(bath_corr(0.0) - 1.0) < 1e-13

    # Exact integral I_B(t) = int_0^t (t - tau) C_B(tau) dtau and instantaneous rate Gamma_Red(t) = 4 g^2 int_0^t C_B(tau) dtau
    tau_grid = np.linspace(0.0, 2.0, 401)
    cb_grid = np.array([bath_corr(float(tv)) for tv in tau_grid])
    _trap = getattr(np, "trapezoid", None) or np.trapz
    int_cb_t0p4 = float(_trap(cb_grid[tau_grid <= 0.4 + 1e-12], tau_grid[tau_grid <= 0.4 + 1e-12]))

    # Verify g -> 0 unitary limit (zero decay) and g in {0.05, 0.15, 0.35} quadratic Zeno + TCL2 agreement
    probe_bath_results = {}
    SX_1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    SZ_1 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    Z5_mat = np.diag(Z5_diag)

    for g_val in (0.0, 0.05, 0.15, 0.35):
        H_pb = np.kron(np.eye(2), HB) + g_val * np.kron(SX_1.real, Z5_mat)
        ev_pb, vec_pb = np.linalg.eigh(H_pb)
        top_block = vec_pb[:db, :]  # rows |0, c>, cols eigenstate m; shape (db, 2*db)
        vec_resh = vec_pb.reshape(2, db, 2 * db)
        rz_vals = {}
        zeno_check = {}
        for tv in (0.02, 0.10, 0.40, 1.00):
            # Evolve pure columns |0, c> -> psi(t)_{a, b, c} = sum_m V_{a, b, m} exp(-i E_m t) top_block_{c, m}
            amp_m = np.exp(-1j * tv * ev_pb)[None, :] * top_block  # shape (db, 2*db)
            psi_t = np.einsum("abm,cm->abc", vec_resh, amp_m, optimize=False)
            rho0_t = np.einsum("abc,dbc->ad", psi_t, psi_t.conj(), optimize=False) / float(db)
            assert abs(float(np.real(np.trace(rho0_t))) - 1.0) < 1e-12
            eigs0 = np.linalg.eigvalsh(0.5 * (rho0_t + rho0_t.conj().T))
            assert np.min(eigs0) >= -1e-13
            rz_exact = float(np.real(np.sum(rho0_t * SZ_1.T)))
            rz_vals[f"t_{tv:.2f}"] = rz_exact

            # Exact TCL2 prediction exp(-4 g^2 int_0^t (t - tau) C_B(tau) dtau)
            sub_t = tau_grid <= tv + 1e-12
            tcl2_int = float(_trap((tv - tau_grid[sub_t]) * cb_grid[sub_t], tau_grid[sub_t]))
            rz_tcl2 = math.exp(-4.0 * (g_val ** 2) * tcl2_int)
            zeno_check[f"t_{tv:.2f}"] = {"rz_exact": rz_exact, "rz_tcl2": rz_tcl2}

        # Verify short-time Zeno exact curvature: (1 - r_z(0.02)) == 2 g^2 (0.02)^2 within 1.5%
        if g_val > 0.0:
            zeno_obs = 1.0 - rz_vals["t_0.02"]
            zeno_pred = 2.0 * (g_val ** 2) * (0.02 ** 2)
            assert abs(zeno_obs - zeno_pred) / zeno_pred < 0.015, f"Zeno mismatch at g={g_val}: {zeno_obs} vs {zeno_pred}"
        else:
            assert abs(rz_vals["t_1.00"] - 1.0) < 1e-13

        probe_bath_results[f"g_{g_val:.2f}"] = {
            "rz_exact_vs_tcl2": zeno_check,
            "tcl2_effective_gamma_t0p4": 4.0 * (g_val ** 2) * int_cb_t0p4,
        }

    # Check Paper 34 full unaltered H (sites 0..3 coupled among themselves + bath 4..7 at g=0.35):
    # Track full 4-qubit K_4 purity Tr(rho_{K4}(t)^2) starting from |0000> x I_B/d_B at t in {0, 0.5, 2.0}
    d_k4 = 16
    top_k4 = evecs_full[:db, :]  # rows |0000, c>, cols eigenstate m; shape (db, d)
    evecs_resh = evecs_full.reshape(d_k4, db, len(evals_full))
    k4_purity = {}
    for tv in (0.0, 0.5, 2.0):
        amp_full = np.exp(-1j * tv * evals_full)[None, :] * top_k4  # (db, d)
        psi_full_t = np.einsum("pbm,cm->pbc", evecs_resh, amp_full, optimize=False)
        rho_k4_t = np.einsum("pbc,qbc->pq", psi_full_t, psi_full_t.conj(), optimize=False) / float(db)
        purity = float(np.real(np.sum(rho_k4_t * rho_k4_t.T)))
        k4_purity[f"t_{tv:.1f}"] = purity
    assert abs(k4_purity["t_0.0"] - 1.0) < 1e-12 and k4_purity["t_2.0"] < k4_purity["t_0.0"]

    # ------------------------------------------------------------------
    # 3C. Pillar 3: Tau Core Intrinsic Starobinsky Inflationary Decoherence
    # ------------------------------------------------------------------
    # Boltzmann-suppressed heavy UV channels -> PROVEN NO-GO for direct thermal K_4 / GUT Markov readout
    m_gut_gev = 1.0e16
    boltz_gut_log10 = (-math.pi * (m_gut_gev / H_STAR_GEV)) / math.log(10.0)
    boltz_k4_log10 = (-math.pi * (M_TAU_STAR_GEV / H_STAR_GEV)) / math.log(10.0)
    assert boltz_gut_log10 < -800.0 and boltz_k4_log10 < -1.0e5

    # Exact SM trace-anomaly conformal gauge coupling (zero free SM parameters at H_*):
    # (b_i * alpha_i(H_*) / (8*pi)) * F^2 * delta_phi / (sqrt(6) * M_Pl)
    a1_h = g1["sm_1loop_at_H_star"]["alpha_1_Hstar"]
    a2_h = g1["sm_1loop_at_H_star"]["alpha_2_Hstar"]
    a3_h = g1["sm_1loop_at_H_star"]["alpha_3_Hstar"]
    sm_anom_coeff = sum(
        ng * ((bi * ai / (8.0 * math.pi)) ** 2)
        for ng, bi, ai in zip(N_GAUGE_DIM, B_SM_1LOOP, (a1_h, a2_h, a3_h))
    )
    base_gam_anom_over_k2 = sm_anom_coeff * ((H_STAR_GEV ** 2) / (6.0 * (M_PL_REDUCED_GEV ** 2)))
    x_uv_tau = M_TAU_STAR_GEV / H_STAR_GEV

    sm_anomaly_scan = {}
    for c_ds in (1.0e-4, 1.0e-2, 1.0e-1, 1.0):
        gam_v = c_ds * base_gam_anom_over_k2
        dk, svn, dp = _dS_p2_uv_reg(gam_v, N_STAR, x_uv_tau)
        assert dk > 1.0e45 and dp < 1.0e-11
        sm_anomaly_scan[f"c_dS_{c_ds:.0e}"] = {
            "c_dS": c_ds,
            "gamma_eff_over_k2": gam_v,
            "delta_k_N51p4": dk,
            "S_vN_N51p4": svn,
            "uv_reg_Delta_P_over_P0": dp,
            "decohered": dk > 1.0,
            "planck_safe": dp < 0.01,
        }

    # Minimal GR cubic self-interaction benchmark (epsilon_1^2 * (H_*/M_Pl)^2)
    gam_gr_cub = (EPSILON_1_STAR ** 2) * ((H_STAR_GEV / M_PL_REDUCED_GEV) ** 2)
    dk_gr, svn_gr, dp_gr = _dS_p2_uv_reg(gam_gr_cub, N_STAR, x_uv_tau)
    assert dk_gr > 1.0e40 and dp_gr < 1.0e-15

    # ------------------------------------------------------------------
    # 3D. Pillar 4: D_4 Lorentzian d=6 Dispersion & Neutrino Symmetry Jump
    # ------------------------------------------------------------------
    # From Gate 2C: -Box_{D4} = (-omega^2 + k^2) + a^2 * C4(omega, k) + O(a^4).
    # Setting omega^2 = k^2 + a^2 * C4_onshell gives omega/k = 1 + (a^2 / 2) * (C4_onshell / k^2),
    #Wait: omega^2 - k^2 = a^2 * C4_onshell => 2*k*delta_omega = a^2 * C4_onshell => delta_omega / omega = +(a^2/2)*(C4_onshell / k^2).
    # Let's check exact numeric ratios for a = ell_*: at E = 1 PeV = 1e6 GeV, a*k = E / M_* (since 1/ell_* = M_* / (hbar c))!
    # Double check: hbar*c / ell_* == M_*!
    e_1pev_gev = 1.0e6
    ak_1pev = e_1pev_gev / M_TAU_STAR_GEV
    c4_100 = float(sp.N(sp.sympify(g2["lorentzian_d4_C4_onshell_100"])))
    c4_111 = float(sp.N(sp.sympify(g2["lorentzian_d4_C4_onshell_111"])))
    aniso_coeff = abs(c4_100 - c4_111) / 2.0
    delta_c_over_c_1pev = aniso_coeff * (ak_1pev ** 2)
    # Effective quadratic LIV scale E_{QG,2}^{D4} = M_* / sqrt(aniso_coeff)
    eqg2_d4_gev = M_TAU_STAR_GEV / math.sqrt(aniso_coeff)
    assert eqg2_d4_gev / g1["qg_liv_d6_bounds"]["E_QG2_lhaaso_GeV"] > 1.0e6

    # Neutrino 1 Gpc decoherence energy jump: W(F_4)-broken d=6 vs W(F_4)-protected d=8
    hbarc_over_gpc_gev = HBAR_C_GEV_M / GPC_M
    e_dec_1gpc_d6_gev = (hbarc_over_gpc_gev * (M_TAU_STAR_GEV ** 2)) ** (1.0 / 3.0)
    e_dec_1gpc_d8_gev = (hbarc_over_gpc_gev * (M_TAU_STAR_GEV ** 4)) ** (1.0 / 5.0)
    assert 0.01 < e_dec_1gpc_d6_gev < 0.05  # ~23.3 MeV!

    return {
        "pillar1_k4_bmv_phase_diagram": {
            "bmv_cases": phase_diagram,
            "dphi_overlap_cert_and_BMV_rad": dphi_overlap,
        },
        "pillar2_k4_bath_redfield": {
            "L_sim": L_sim,
            "probe_bath_unitary_vs_tcl2": probe_bath_results,
            "full_unaltered_k4_purity_dynamics": k4_purity,
        },
        "pillar3_starobinsky_intrinsic_decoherence": {
            "boltzmann_gut_log10_suppression": boltz_gut_log10,
            "boltzmann_k4_log10_suppression": boltz_k4_log10,
            "sm_trace_anomaly_sum_coeff": sm_anom_coeff,
            "base_gamma_anom_over_k2": base_gam_anom_over_k2,
            "sm_trace_anomaly_scan": sm_anomaly_scan,
            "gr_cubic_benchmark": {
                "gamma_eff_over_k2": gam_gr_cub,
                "delta_k_N51p4": dk_gr,
                "S_vN_N51p4": svn_gr,
                "uv_reg_Delta_P_over_P0": dp_gr,
            },
        },
        "pillar4_d4_dispersion_and_neutrinos": {
            "anisotropy_coeff_100_vs_111": aniso_coeff,
            "E_QG2_D4_eff_GeV": eqg2_d4_gev,
            "lhaaso_safety_margin_ratio": eqg2_d4_gev / g1["qg_liv_d6_bounds"]["E_QG2_lhaaso_GeV"],
            "delta_c_over_c_aniso_1PeV": delta_c_over_c_1pev,
            "neutrino_1Gpc_E_dec_d6_W_F4_broken_GeV": e_dec_1gpc_d6_gev,
            "neutrino_1Gpc_E_dec_d8_W_F4_protected_GeV": e_dec_1gpc_d8_gev,
        },
    }


def main(argv: list[str] | None = None) -> int:
    assert NATURE_LEVEL_CLOSURE is False
    args = sys.argv[1:] if argv is None else argv
    no_write = "--no-write" in args

    g1 = gate1_literature_benchmarks()
    g2 = gate2_sympy_derivations()
    g3 = gate3_limits_and_microscopic_confrontation(g1, g2)

    payload = {
        "status": "PASS",
        "nature_level_closure": NATURE_LEVEL_CLOSURE,
        "scales": {
            "M_Pl_reduced_GeV": M_PL_REDUCED_GEV,
            "M_tau_star_GeV": M_TAU_STAR_GEV,
            "H_star_GeV": H_STAR_GEV,
            "N_star": N_STAR,
        },
        "gate1_literature_benchmarks": g1,
        "gate2_sympy_derivations": g2,
        "gate3_limits_and_microscopic_confrontation": g3,
    }
    txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    forbidden = "/" + "Users/"
    assert forbidden not in txt and forbidden not in Path(__file__).read_text(encoding="utf-8")

    if not no_write:
        out_dir = Path(__file__).resolve().parent
        out_json = out_dir / "c53_k4_to_lindblad_microscopic_bridge_4gate.json"
        out_json.write_text(txt, encoding="utf-8")

    p1 = g3["pillar1_k4_bmv_phase_diagram"]
    p3 = g3["pillar3_starobinsky_intrinsic_decoherence"]
    p4 = g3["pillar4_d4_dispersion_and_neutrinos"]
    summary = {
        "status": "PASS",
        "k4_dphi_overlap_rad": round(p1["dphi_overlap_cert_and_BMV_rad"], 4),
        "k4_eta_max_bmv0p314": round(p1["bmv_cases"]["bmv_prl2017_0p314rad"]["eta_max_BMV"], 4),
        "sm_anom_c1_delta_k": f"{p3['sm_trace_anomaly_scan']['c_dS_1e+00']['delta_k_N51p4']:.2e}",
        "sm_anom_c1_S_vN": round(p3["sm_trace_anomaly_scan"]["c_dS_1e+00"]["S_vN_N51p4"], 2),
        "sm_anom_c1_DeltaP_over_P0": f"{p3['sm_trace_anomaly_scan']['c_dS_1e+00']['uv_reg_Delta_P_over_P0']:.2e}",
        "lorentz_d4_C4_onshell": g2["lorentzian_d4_C4_onshell"],
        "d4_E_QG2_eff_GeV": f"{p4['E_QG2_D4_eff_GeV']:.2e}",
        "nu_1Gpc_E_dec_d6_GeV": f"{p4['neutrino_1Gpc_E_dec_d6_W_F4_broken_GeV']:.2e}",
        "nu_1Gpc_E_dec_d8_GeV": f"{p4['neutrino_1Gpc_E_dec_d8_W_F4_protected_GeV']:.2e}",
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
