#!/usr/bin/env python3
"""
Generate publication-grade bilingual (EN / HU) Figure 2 for Tau Core Paper 34:
  Panel (a): Extension 3A — Bias-corrected minimum shot count N_min(p) for 95%
             certification power at 3-sigma and 5-sigma (K4 SIC-POVM, d=2).
  Panel (b): Extension 3B — L = 4..12 scaling of M_P(100), h_P(100), 3-time
             quantum interference I_3(100), and 3-time Markov defect Delta_Markov
             for strictly fixed H_{K4} + H_B + H_int.
  Panel (c): Extension 3B — Explicit L = 12 thermodynamic O(1/T) floor scaling
             across T in {25, 50, 100, 200}.

Reads verified Round-2 JSON directly from:
  ../data/paper34_3a_finite_sample_and_3b_scaling_audit.json

Outputs (relative to repository root, zero hardcoded user-home paths):
  ../figures/fig2_paper34_3a_3b_finite_sample_and_scaling_{en,hu}.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figure(data: dict, lang: str, out_dir: Path) -> None:
    is_hu = (lang == "hu")
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.45), dpi=220)
    fig.subplots_adjust(left=0.058, right=0.985, top=0.835, bottom=0.15, wspace=0.28)

    # -------------------------------------------------------------------------
    # Panel (a): Extension 3A — Bias-corrected N_min(p) for 95% power
    # -------------------------------------------------------------------------
    ax = axes[0]
    g3a = data["extension_3a_finite_sample_k4_sicpovm"]["certification_grid"]
    p_keys = ["0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30"]
    p_pct = np.array([float(k) * 100.0 for k in p_keys])
    nmin_3s = np.array([g3a[k]["N_min_3sigma_95pct"] for k in p_keys], dtype=float)
    nmin_5s = np.array([g3a[k]["N_min_5sigma_95pct"] for k in p_keys], dtype=float)

    ax.semilogy(p_pct, nmin_3s, "o-", color="#1f77b4", lw=2.1, ms=5.5,
                label="$3\\sigma$ (95% erő, torzításkorrigált)" if is_hu
                else "$3\\sigma$ (95% power, bias-corrected)")
    ax.semilogy(p_pct, nmin_5s, "s-", color="#d62728", lw=2.1, ms=5.5,
                label="$5\\sigma$ (95% erő, torzításkorrigált)" if is_hu
                else "$5\\sigma$ (95% power, bias-corrected)")
    ax.axhline(1e4, color="#2ca02c", ls="--", lw=1.3,
               label="$N = 10^4$ standard labormérés" if is_hu else "$N = 10^4$ standard lab run")
    ax.axvline(100.0 / 3.0, color="#555555", ls=":", lw=1.2)
    ax.text(32.5, 4.5e5, "33,3%" if is_hu else "33.3%", ha="right", va="top",
            fontsize=8.0, color="#444444", fontweight="bold")

    ax.annotate("8 864" if is_hu else "8,864", xy=(20.0, nmin_3s[4]),
                xytext=(21.5, nmin_3s[4] * 0.42), fontsize=8.0, color="#1f77b4",
                fontweight="bold", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.85))
    ax.set_xlim(-1.0, 34.5)
    ax.set_ylim(7e2, 7e5)
    ax.set_xlabel("Fehérzaj-hányad $p$ (%)" if is_hu else "White-noise fraction $p$ (%)")
    ax.set_ylabel("Minimális mérésszám $N_{\\min}$" if is_hu else "Minimum shots $N_{\\min}$")
    ax.set_title("(a) 3A: $K_4$ véges mintaszámú tanúsítás" if is_hu
                 else "(a) 3A: $K_4$ Finite-Sample Certification", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.20)

    # -------------------------------------------------------------------------
    # Panel (b): Extension 3B — L = 4..12 scaling (fixed H_K4 and H_int)
    # -------------------------------------------------------------------------
    ax = axes[1]
    rows = data["extension_3b_k4_bath_scaling_and_markov"]["by_system_size"]
    L_vals = np.array([4, 6, 8, 10, 12], dtype=float)
    M_vals = np.array([rows[str(int(L))]["M_P_T"] for L in L_vals])
    h_vals = np.array([rows[str(int(L))]["h_P_T"] for L in L_vals])
    I_vals = np.array([rows[str(int(L))]["three_time_norm_interference"] for L in L_vals])
    mk_vals = np.array([rows[str(int(L))]["three_time_markov_defect"] for L in L_vals])

    ax.semilogy(L_vals, M_vals, "o-", color="#1f77b4", lw=2.0, ms=5.5,
                label="$M_P(100)$ ($O(1/T)$ padló)" if is_hu else "$M_P(100)$ ($O(1/T)$ floor)")
    ax.semilogy(L_vals, h_vals, "s-", color="#ff7f0e", lw=2.0, ms=5.5,
                label="$h_P(100)$ ($O(1/T)$ padló)" if is_hu else "$h_P(100)$ ($O(1/T)$ floor)")
    ax.semilogy(L_vals, I_vals, "^-", color="#d62728", lw=2.1, ms=6.0,
                label="$\\mathcal{I}_3(100)$ (117,8x)" if is_hu else "$\\mathcal{I}_3(100)$ (117.8x)")
    ax.semilogy(L_vals, mk_vals, "D--", color="#2ca02c", lw=1.7, ms=5.0,
                label="$\\Delta_{\\mathrm{Markov}}$ (24,8x)" if is_hu else "$\\Delta_{\\mathrm{Markov}}$ (24.8x)")

    ax.set_xticks([4, 6, 8, 10, 12])
    ax.set_xlim(3.6, 12.4)
    ax.set_ylim(3e-4, 1.0)
    ax.set_xlabel("Összes qubit $L$ ($H_{K_4}, H_{\\mathrm{int}}$ rögzítve)" if is_hu
                  else "Total qubits $L$ ($H_{K_4}, H_{\\mathrm{int}}$ fixed)")
    ax.set_ylabel("Érték $T=100$-nál (log skála)" if is_hu else "Value at $T=100$ (log scale)")
    ax.set_title("(b) 3B: $K_4$ + fürdő skálázás ($L=4\\text{--}12$)" if is_hu
                 else "(b) 3B: $K_4$ + Bath Scaling ($L=4\\text{--}12$)", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.20)

    # -------------------------------------------------------------------------
    # Panel (c): Extension 3B — L = 12 explicit 1/T thermodynamic-floor check
    # -------------------------------------------------------------------------
    ax = axes[2]
    tscan = rows["12"]["T_scan_thermodynamic_1_over_T_check"]
    T_vals = np.array([25.0, 50.0, 100.0, 200.0])
    MT_vals = np.array([tscan[str(int(t))]["M_P_T"] for t in T_vals])
    hT_vals = np.array([tscan[str(int(t))]["h_P_T"] for t in T_vals])
    slopes = data["extension_3b_k4_bath_scaling_and_markov"]["L12_thermodynamic_T_scaling_T25_to_T200"]

    sM = f"{slopes['slope_log_M_vs_log_T']:.2f}".replace(".", "," if is_hu else ".")
    sh = f"{slopes['slope_log_h_vs_log_T']:.2f}".replace(".", "," if is_hu else ".")

    ax.loglog(T_vals, MT_vals, "o-", color="#1f77b4", lw=2.1, ms=6.0,
              label=f"$M_P(T) \\propto T^{{{sM}}}$")
    ax.loglog(T_vals, hT_vals, "s-", color="#ff7f0e", lw=2.1, ms=6.0,
              label=f"$h_P(T) \\propto T^{{{sh}}}$")
    # Reference 1/T guide line anchored at T=50
    ref_line = hT_vals[1] * (50.0 / T_vals) * 1.35
    ax.loglog(T_vals, ref_line, "k:", lw=1.3, label="$\\propto T^{-1}$ referencia" if is_hu else "$\\propto T^{-1}$ guide")

    ax.set_xticks([25, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(21, 235)
    ax.set_ylim(2e-4, 2.5e-2)
    ax.set_xlabel("Időablak $T$" if is_hu else "Time window $T$")
    ax.set_ylabel("$M_P(T),\\; h_P(T)$ ($L=12, d=4\\,096$)" if is_hu
                  else "$M_P(T),\\; h_P(T)$ ($L=12, d=4{,}096$)")
    ax.set_title("(c) 3B: Termodinamikai $O(1/T)$ lecsengés" if is_hu
                 else "(c) 3B: Thermodynamic $O(1/T)$ Decay", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.20)

    suptitle = (
        "Paper 34 (3A + 3B): Véges mintaszámú K4 tanúsítás, L=4--12 skálázás és O(1/T) dekoherencia"
        if is_hu else
        "Paper 34 (3A + 3B): Finite-Sample K4 Certification, L=4--12 Scaling, and O(1/T) Dephasing"
    )
    fig.suptitle(suptitle, fontsize=11.2, fontweight="bold", y=0.965)

    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig2_paper34_3a_3b_finite_sample_and_scaling_{lang}.{ext}"
        fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_path = repo_root / "data" / "paper34_3a_finite_sample_and_3b_scaling_audit.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    out_dir = repo_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "hu"):
        make_figure(data, lang, out_dir)
    print("PAPER34_FIG2_GENERATED_OK")


if __name__ == "__main__":
    main()
