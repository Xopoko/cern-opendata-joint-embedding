# Final anomaly-scoring snapshot (round10)

## Data
- Source: `data/higgs_sample.parquet` (20k events, 29 base cols)
- Derived features used: meta + detector + theory + deltas (det-gen) + ratios.

## Best-performing scorer (stacked)
- Train/val split: 80/20 stratified, seed 42.
- StandardScaler fit on train.
- Teacher: logistic regression, class_weight=balanced, max_iter=500 → AUC(val)=1.0; 5-fold CV AUC=1.0±0.0.
- Flow: MAF (5 layers, hidden=64, 8 epochs) used as auxiliary component.
- Physics residual: |ht-gen_ht| + |met-gen_met|.
- Stacker: logistic regression on [p_teacher, z(NLL), z(phys_resid)] → AUC(val)=1.0.

## Key artifacts
- Stacked scores: `artifacts/round8/stack_scores.parquet` (sha256 622ed8da9e95404bb882b12a999910b104765c7b6cb5cd014aa350b1bae9ea59).
- Stacked map: `artifacts/round8/stack_pca_scatter.png` (sha256 30d3f9f517d0c7c9d0a109023c019779c0d0dc3393471c324227082a896c4cec).
- Teacher feature importances: `artifacts/round10/teacher_feature_importance.json` (sha256 59cee870f9f4a8c755de2b0e76bb332b7783a7becc53cc76e750b22a251a8be4).
- Teacher CV metrics: `artifacts/round10/teacher_cv.json` (sha256 46c95eac257cd23a84ad0c7d698f7de41bcd952a5f3e6d2eed40ac936c15965b).
- Top-50 anomalies (stack_prob desc): `artifacts/round10/top_anomalies_round8.csv` (sha256 e5abf9fd8ef5116d248c46409951d3a9ee7ce86819718617c026c56a521092b8).

## Top contributing features (teacher |coef|)
1) n_btag (7.75)
2) met (-0.086)
3) gen_jet1_pt (0.031)
4) jet1_pt (0.029)
5) d_ht (-0.021)

## Repro commands
```
python3 scripts/round5_supervised_ceiling.py          # teacher ceiling
python3 scripts/round8_stacking_blend.py              # stacked scores/map
# If flow package missing:
python3 -m pip install --user --break-system-packages nflows
```

## Negative results (do not reuse as-is)
- PCA+IF, UMAP+kNN, VAE ELBO, GMM: AUC ~0.45–0.47.
- MAF NLL alone: AUC ~0.51.
- Naive blended z-sum (teacher+flow+phys): AUC ~0.08.
- Simple physics residual (ht/met/jet): AUC ~0.495.

## Next
- Robustness: k-fold on stacker, stress-test on subsamples.
- Interpretability: inspect n_btag/met/jet1_pt/d_ht distributions for top anomalies from stack_scores.
- Distillation: train lighter semi-supervised scorer to mimic stacker using physics residuals.
