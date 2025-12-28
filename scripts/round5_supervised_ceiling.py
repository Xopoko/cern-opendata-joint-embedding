"""Supervised ceiling: logistic regression on joint LHC features.

Features: meta + detector + theory + detector-theory deltas/ratios.
Pipeline: stratified train/val split, StandardScaler, LogisticRegression with
class_weight='balanced'. Evaluate ROC-AUC on held-out validation. Also produce
PCA scatter colored by predicted prob (model trained on train, applied to all).
Artifacts (<10s CPU):
  - artifacts/round5/supervised_scores.parquet
  - artifacts/round5/supervised_pca_scatter.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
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
    diff = phi_det - phi_gen
    return (diff + np.pi) % (2 * np.pi) - np.pi


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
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
    return pd.concat(
        [df[META_COLS], df[DETECTOR_COLS], df[THEORY_COLS], pd.DataFrame(deltas), pd.DataFrame(ratios)],
        axis=1,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round5"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    needed_cols = META_COLS + DETECTOR_COLS + THEORY_COLS + ["label"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    feat_df = build_feature_frame(df)
    feat_df = feat_df.fillna(feat_df.median())
    X = feat_df.to_numpy()
    y = df["label"].astype(int).to_numpy()

    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=-1,
    )
    clf.fit(X_train_s, y_train)

    val_probs = clf.predict_proba(X_val_s)[:, 1]
    auc = roc_auc_score(y_val, val_probs)

    # For visualization, project all standardized features (fit scaler on train, transform all).
    X_all_s = scaler.transform(X)
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(X_all_s)
    all_probs = clf.predict_proba(X_all_s)[:, 1]

    split = np.array(["train"] * len(y), dtype=object)
    split[val_idx] = "val"

    out_df = pd.DataFrame(
        {
            "pca1": pca_xy[:, 0],
            "pca2": pca_xy[:, 1],
            "prob": all_probs,
            "label": y,
            "split": split,
            "run_number": df["run_number"],
        }
    )

    scores_path = artifacts_dir / "supervised_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["pca1"],
        out_df["pca2"],
        c=out_df["prob"],
        s=6,
        cmap="coolwarm",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="P(label=1) from logistic reg")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Supervised ceiling: logistic regression prob map")
    plt.tight_layout()
    plot_path = artifacts_dir / "supervised_pca_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("Saved scores to", scores_path)
    print("Saved plot to", plot_path)


if __name__ == "__main__":
    main()
