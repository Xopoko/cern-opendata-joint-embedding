"""UMAP joint embedding + kNN density score for LHC Higgs sample.

This round augments detector/theory mismatch features, builds a 2D UMAP
embedding, and scores anomalies via mean distance to k nearest neighbors.
Artifacts (<1 min runtime on 20k rows):
  - artifacts/round2/umap_knn_scores.parquet
  - artifacts/round2/umap_knn_scatter.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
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


def _angle_diff(phi_det: pd.Series, phi_gen: pd.Series) -> pd.Series:
    """Wrapped angle difference in [-pi, pi]."""
    diff = phi_det - phi_gen
    return (diff + np.pi) % (2 * np.pi) - np.pi


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    # Detector–theory mismatch features.
    deltas = {
        "d_jet1_pt": df["jet1_pt"] - df["gen_jet1_pt"],
        "d_jet1_eta": df["jet1_eta"] - df["gen_jet1_eta"],
        "d_jet1_phi": _angle_diff(df["jet1_phi"], df["gen_jet1_phi"]),
        "d_jet1_m": df["jet1_m"] - df["gen_jet1_m"],
        "d_met": df["met"] - df["gen_met"],
        "d_met_phi": _angle_diff(df["met_phi"], df["gen_met_phi"]),
        "d_ht": df["ht"] - df["gen_ht"],
        "d_n_lep": df["n_lep"] - df["gen_n_lep"],
    }
    ratios = {
        "r_jet1_pt": df["jet1_pt"] / (df["gen_jet1_pt"] + 1e-3),
        "r_met": df["met"] / (df["gen_met"] + 1e-3),
        "r_ht": df["ht"] / (df["gen_ht"] + 1e-3),
    }

    feature_df = pd.concat(
        [df[META_COLS], df[DETECTOR_COLS], df[THEORY_COLS], pd.DataFrame(deltas), pd.DataFrame(ratios)],
        axis=1,
    )
    return feature_df


def knn_density_scores(embedding: np.ndarray, k: int = 20) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(embedding)
    dists, _ = nn.kneighbors(embedding)
    # Skip self-distance at position 0.
    mean_dist = dists[:, 1:].mean(axis=1)
    return mean_dist


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round2"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    needed_cols = META_COLS + DETECTOR_COLS + THEORY_COLS + ["label"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    feat_df = build_feature_frame(df)
    feat_df = feat_df.fillna(feat_df.median())
    scaler = StandardScaler()
    X = scaler.fit_transform(feat_df)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
    )
    embedding = reducer.fit_transform(X)

    scores = knn_density_scores(embedding, k=20)
    y = df["label"].astype(int).to_numpy()
    auc = roc_auc_score(y, scores)
    qtiles = np.percentile(scores, [50, 90, 95, 99])

    out_df = pd.DataFrame(
        {
            "umap1": embedding[:, 0],
            "umap2": embedding[:, 1],
            "knn_score": scores,
            "label": y,
            "run_number": df["run_number"],
        }
    )

    scores_path = artifacts_dir / "umap_knn_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["umap1"],
        out_df["umap2"],
        c=out_df["knn_score"],
        s=6,
        cmap="viridis",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="kNN mean distance (higher = rarer)")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.title("UMAP joint embedding + kNN rarity score")
    plt.tight_layout()
    plot_path = artifacts_dir / "umap_knn_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", qtiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
