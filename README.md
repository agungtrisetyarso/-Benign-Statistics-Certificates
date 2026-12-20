# Code for "Monitoring-Dependent Information-Theoretic Security Limits in CV-QKD" (v5)

Dependencies (tested): Python 3.13.18; python-flint, numpy, scipy, matplotlib = 0.9.0 2.5.3 1.18.1 3.11.2

- core.py   floating-point GG02 model; used only to choose the estimation budget m
- tails.py  Lugannani-Rice saddlepoint tails (independent cross-check)
- cert.py   certified layer: Arb ball arithmetic, chi-squared tail enclosures (Lemma S1),
            conservative quantiles, mean-value branch-and-bound for K_wc (model A),
            1-D reduction for model B (Remark "One-dimensional reduction")
- run5.py   Table 2, calibration slopes, budget/penalty numbers, detection-cost brackets -> run5.json
- phase5.py Table 3, joint vs separate worst case, phase-diagram fill and certified
            zero-key boundaries, cap check -> phase5.json
- figs5.py  Figures 8-10, ToC image, frontier fit and design example -> figs5.json

Run:  python3 run5.py && python3 phase5.py && python3 figs5.py   (about 5 min on 2 cores)
