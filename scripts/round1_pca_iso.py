"""Baseline PCA + Isolation Forest anomaly scoring on Higgs sample.

This script builds a tiny joint embedding from combined metadata, detector,
and generator-level features, then scores anomalies with IsolationForest.
Artifacts:
  - artifacts/round1/pca_iso_scores.parquet
  - artifacts/round1/pca_iso_scatter.png
Run time: < 1 min on 20k rows.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


META_COLS = [
    "beam_energy",
    "pileup",
    "run_number",
    "trigger_ht",
    "trigger_met",
    "trigger_singlemu",
]

DETECTOR_COLS = [
    "jet1_pt",
    "jet1_eta",
    "jet1_phi",
    "jet1_m",
    "jet2_pt",
    "jet2_eta",
    "jet2_phi",
    "jet2_m",
    "met",
    "met_phi",
    "ht",
    "n_lep",
    "n_btag",
    "n_jets",
]

THEORY_COLS = [
    "gen_jet1_pt",
    "gen_jet1_eta",
    "gen_jet1_phi",
    "gen_jet1_m",
    "gen_met",
    "gen_met_phi",
    "gen_ht",
    "gen_n_lep",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round1"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    feature_cols = META_COLS + DETECTOR_COLS + THEORY_COLS
    missing = [c for c in feature_cols + ["label"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    X = df[feature_cols].copy()
    y = df["label"].astype(int).to_numpy()

    # Robustness: fill potential gaps with medians.
    X = X.fillna(X.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    embedding = pca.fit_transform(X_scaled)

    iso = IsolationForest(
        n_estimators=200,
        max_samples=0.8,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_scaled)
    # Flip sign so higher = more anomalous.
    iso_scores = -iso.decision_function(X_scaled)

    auc = roc_auc_score(y, iso_scores)
    quantiles = np.percentile(iso_scores, [50, 90, 95, 99])

    out_df = pd.DataFrame(
        {
            "pca1": embedding[:, 0],
            "pca2": embedding[:, 1],
            "iso_score": iso_scores,
            "label": y,
            "run_number": df["run_number"],
        }
    )

    scores_path = artifacts_dir / "pca_iso_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["pca1"],
        out_df["pca2"],
        c=out_df["iso_score"],
        s=6,
        cmap="plasma",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="IsolationForest score (higher = more anomalous)")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Joint PCA embedding + anomaly score")
    plt.tight_layout()
    plot_path = artifacts_dir / "pca_iso_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", quantiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
