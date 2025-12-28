"""Distilled physics-residual anomaly score.

Use a minimal, interpretable score from top physics discrepancies:
  score = z(|ht - gen_ht|) + z(|met - gen_met|) + z(|jet1_pt - gen_jet1_pt| / (gen_jet1_pt+1e-3)).

No training; just compute and evaluate ROC-AUC. Runtime: <1s.
Artifacts:
  - artifacts/round9/resid_scores.parquet
  - artifacts/round9/resid_pca_scatter.png
  - artifacts/round9/resid_importance.json (store relative weights)
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def zscore(x: np.ndarray) -> np.ndarray:
    mu, std = x.mean(), x.std() + 1e-6
    return (x - mu) / std


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round9"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    for col in ["ht", "gen_ht", "met", "gen_met", "jet1_pt", "gen_jet1_pt", "label"]:
        if col not in df.columns:
            raise ValueError(f"Missing column {col}")

    resid_ht = np.abs(df["ht"].to_numpy() - df["gen_ht"].to_numpy())
    resid_met = np.abs(df["met"].to_numpy() - df["gen_met"].to_numpy())
    resid_jet1 = np.abs(df["jet1_pt"].to_numpy() - df["gen_jet1_pt"].to_numpy()) / (df["gen_jet1_pt"].to_numpy() + 1e-3)

    score = zscore(resid_ht) + zscore(resid_met) + zscore(resid_jet1)
    y = df["label"].astype(int).to_numpy()

    auc = roc_auc_score(y, score)
    qtiles = np.percentile(score, [50, 90, 95, 99])

    # For visualization, project core features.
    core = df[["ht", "gen_ht", "met", "gen_met", "jet1_pt", "gen_jet1_pt"]].fillna(0.0)
    core_scaled = StandardScaler().fit_transform(core)
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(core_scaled)

    out_df = pd.DataFrame(
        {
            "pca1": pca_xy[:, 0],
            "pca2": pca_xy[:, 1],
            "resid_score": score,
            "label": y,
            "run_number": df["run_number"],
        }
    )

    scores_path = artifacts_dir / "resid_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    importance = [
        {"feature": "|ht - gen_ht|", "weight": 1.0},
        {"feature": "|met - gen_met|", "weight": 1.0},
        {"feature": "|jet1_pt - gen_jet1_pt| / gen_jet1_pt", "weight": 1.0},
    ]
    (artifacts_dir / "resid_importance.json").write_text(json.dumps(importance, indent=2), encoding="utf-8")

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["pca1"],
        out_df["pca2"],
        c=out_df["resid_score"],
        s=6,
        cmap="inferno",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="Residual score (higher = more anomalous)")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Physics residual score map")
    plt.tight_layout()
    plot_path = artifacts_dir / "resid_pca_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", qtiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
