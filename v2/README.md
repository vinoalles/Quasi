# Version 2: Revised discrete-time quasi-stationary analysis

This revision uses the original, unchanged simulated dataset in `../data/promo_data.csv`. The Version 1 source and output files remain in the repository for transparency. Use this directory for the revised numerical analysis. It is not a new real-world study.

## Reproduce

From the repository root:

```bash
python -m pip install -r v2/requirements.txt
python v2/src/estimate_qsd_v2.py --data data/promo_data.csv --out v2/outputs --no-plots
```

The revised estimator retains transitions to the absorbing End state in the denominator and computes the quasi-stationary distribution from the substochastic active-state matrix. The weekly survival eigenvalue is 0.842293; the equivalent exponential decay rate is 0.171627 per week; expected active duration under a quasi-stationary start is 6.340893 weeks. Uncertainty is estimated by resampling complete simulated histories (5,000 replicates).

The results are simulated, not retailer measurements or estimates of causal sales lift or ROI. This code revision accompanies the ongoing revision of F1000Research article 14:1457 (https://doi.org/10.12688/f1000research.175696.1); it does not imply that Version 2 of the manuscript has been published or approved by reviewers.

The Version 1 dataset-and-code DOI (https://doi.org/10.5281/zenodo.17925573) now resolves to a tombstone indicating removal as a duplicate. The original simulation CSV is preserved in this repository. The revised dataset and code archive (Version 2.0.0) is publicly available at https://doi.org/10.5281/zenodo.25697197 (published December 27, 2026).
