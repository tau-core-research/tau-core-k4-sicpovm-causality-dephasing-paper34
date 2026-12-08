# Tau Core Paper 34 (`v1.3.0` — Hostile-Referee Audited)

**Input-Free $K_4$ Tetrahedral SIC-POVM Certification, $D_4$ Long-Range Light-Cone Stability, Local Spectral Dephasing, and Lossy Gravitational Readout (Claims `C38–C39, C51–C53`)**

- **Target Zenodo Concept DOI (`v1.3.0` pending upload):** [`10.5281/zenodo.24724133`](https://doi.org/10.5281/zenodo.24724133)
- **Prior Zenodo Version DOI (`v1.1.0`):** [`10.5281/zenodo.24729121`](https://doi.org/10.5281/zenodo.24729121) ([record](https://zenodo.org/record/24729121))
- **Prior Zenodo Version DOI (`v1.0.0`):** [`10.5281/zenodo.24724134`](https://doi.org/10.5281/zenodo.24724134) ([record](https://zenodo.org/record/24724134))
- **GitHub Release (`v1.1.0`):** [`v1.1.0`](https://github.com/tau-core-research/tau-core-k4-sicpovm-causality-dephasing-paper34/releases/tag/v1.1.0)
- **English PDF (`v1.3.0`, `0 Overfull / 0 Undefined`):** `Tau_Core_Paper_34_K4_SICPOVM_D4_Causality_Spectral_Dephasing_EN.pdf`
- **Hungarian PDF (`v1.3.0`, `0 Overfull / 0 Undefined`):** `Tau_Core_Paper_34_K4_SICPOVM_D4_Causality_Spectral_Dephasing_HU.pdf`
- **Epistemic Status:** Four-Gate + Multi-Round Hostile-Referee Audited (`v1.3.0` incl. `C51` CQ/BMV, `C52` Cosmic/IR bounds, & `C53` microscopic $K_4$/$D_4$/Starobinsky derivation; `0 CRITICAL`, `0 MAJOR`, `NATURE_LEVEL_CLOSURE = false`).

## Independent Reproduction

```bash
python3 -W error -B scripts/verify_paper34_3a_finite_sample_and_3b_scaling_audit.py
python3 -W error -B scripts/verify_c51_lossy_readout_cq_gravity_bmv_4gate.py --no-write
python3 -W error -B scripts/verify_c52_cosmic_ir_lossy_readout_4gate.py --no-write
python3 -W error -B scripts/verify_c53_k4_to_lindblad_microscopic_bridge_4gate.py --no-write
python3 -W error -B scripts/generate_paper34_figures.py
```

All paths are relative to the repository root (`zero` hardcoded user paths).
