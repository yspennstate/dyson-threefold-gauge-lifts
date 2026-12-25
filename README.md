# The Dyson threefold way (Sine_1, Sine_2, Sine_4) and gauge quantum chaos for fixed-degree sparse gauge random N-lifts

Zenodo: [doi:10.5281/zenodo.25597984](https://doi.org/10.5281/zenodo.25597984) (all versions).

Does the Dyson threefold classification of bulk spectral and eigenvector universality (GOE/Sine_1 for beta = 1, GUE/Sine_2 for beta = 2, GSE/Sine_4 for beta = 4) hold for fixed-degree sparse gauge random N-lifts of an arbitrary finite connected simple base graph H with minimum degree at least 3, including non-regular and bipartite graphs?

Conditional on three unrefereed 2026 preprints (Huang-Xu, He-Huang-Wang, and Bourgade-Huang) together with a gauge-covariant adaptation of the Huang-Xu resampling local-law scheme for beta in {2, 4}, this paper proves five results in the regular bulk spectrum S of the universal cover of H across all three Dyson classes beta in {1, 2, 4} (compact gauge groups G_1 = {1}, G_2 = U(1), G_4 = Sp(1) = SU(2)):

1. Gauge-covariant local laws and complete sup-norm eigenvector delocalization down to the optimal scale (log N)^b / N.
2. Quantitative F_beta Fiber Quantum Unique Ergodicity and energy-unrestricted magnetic charge-current (beta = 2) and SU(2) spin-current (beta = 4) QUE.
3. Quantitative F_beta Fiber Eigenstate Thermalization away from an explicit closed algebraic resonance locus.
4. Individual-eigenvector arbitrary-radius W_2 F_beta-Gaussian wave limits on finite balls of the universal cover.
5. Bulk Sine_1, Sine_2, and Sine_4 local eigenvalue universality via gauge-covariant block switching and exact Wick loop equations.

Work done while in research partnership with Axia (BRAG Research Partnership).

## Contents

- `manuscript/main.pdf`: Compiled preprint (39 pages, including linked Table of Notation).
- `manuscript/main.tex`: LaTeX source.
- `figures/fig1_dyson_threefold.pdf`, `figures/fig2_holonomy_switch.pdf`: Vector figures.
- `manuscript/make_figures.py`: Reproducible figure-generation script.
- `verify_dyson_gauge_lifts.py`: Companion numerical and symbolic sanity verification script (not used by the proofs).

## Reproduction

```bash
python verify_dyson_gauge_lifts.py
cd manuscript && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```
