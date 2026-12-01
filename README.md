# Tau Core Paper 34 (`v1.1.0` — Hostile-Referee Audited)

**Input-Free $K_4$ Tetrahedral SIC-POVM Certification, $D_4$ Long-Range Light-Cone Stability, and Local Spectral Dephasing (Claims `C38–C39`)**

- **Zenodo Version DOI (`v1.1.0`):** [`10.5281/zenodo.24729121`](https://doi.org/10.5281/zenodo.24729121) ([record](https://zenodo.org/record/24729121))
- **Zenodo Version DOI (`v1.0.0`):** [`10.5281/zenodo.24724134`](https://doi.org/10.5281/zenodo.24724134) ([record](https://zenodo.org/record/24724134))
- **Zenodo Concept DOI:** [`10.5281/zenodo.24724133`](https://doi.org/10.5281/zenodo.24724133)
- **GitHub Release (`v1.1.0`):** [`v1.1.0`](https://github.com/tau-core-research/tau-core-k4-sicpovm-causality-dephasing-paper34/releases/tag/v1.1.0)
- **English PDF (`7 pages`, `0 Overfull / 0 Undefined`):** `Tau_Core_Paper_34_K4_SICPOVM_D4_Causality_Spectral_Dephasing_EN.pdf`
- **Hungarian PDF (`7 pages`, `0 Overfull / 0 Undefined`):** `Tau_Core_Paper_34_K4_SICPOVM_D4_Causality_Spectral_Dephasing_HU.pdf`
- **Epistemic Status:** Four-Gate + Multi-Round Hostile-Referee Audited (`v1.1.0`, exact $O(n)$ converse proof + composite null audit, `0 CRITICAL`, `0 MAJOR`, `0 MINOR`, `NATURE_LEVEL_CLOSURE = false`).

## Independent Reproduction

```bash
python3 -W error -B scripts/verify_paper34_3a_finite_sample_and_3b_scaling_audit.py
python3 -W error -B scripts/generate_paper34_figures.py
```

All paths are relative to the repository root (`zero` hardcoded user paths).
