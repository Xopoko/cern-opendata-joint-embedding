"""Masked Autoregressive Flow density on Higgs sample (semi-supervised guided).

Steps:
- Build meta/detector/theory + delta/ratio features.
- Compute logistic-regression coefficients to identify top features (for inspection).
- Train MAF (5 layers AffineAutoregressive, hidden=64) by MLE.
- Score anomalies via negative log-likelihood; higher = rarer.
Artifacts (<3 min CPU/GPU):
  - artifacts/round6/maf_scores.parquet
  - artifacts/round6/maf_pca_scatter.png
  - artifacts/round6/top_features.json
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from nflows.distributions import StandardNormal
from nflows.flows import Flow
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from nflows.transforms.base import CompositeTransform
from nflows.transforms.permutations import RandomPermutation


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


def top_logreg_features(X: np.ndarray, y: np.ndarray, feature_names) -> list:
    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=-1,
    )
    clf.fit(X, y)
    coefs = clf.coef_[0]
    order = np.argsort(-np.abs(coefs))
    top = []
    for idx in order[:15]:
        top.append({"feature": feature_names[idx], "coef": float(coefs[idx])})
    return top


def build_maf(input_dim: int, hidden_features: int = 64, num_flows: int = 5) -> Flow:
    transforms = []
    for _ in range(num_flows):
        transforms.append(MaskedAffineAutoregressiveTransform(features=input_dim, hidden_features=hidden_features))
        transforms.append(RandomPermutation(features=input_dim))
    transform = CompositeTransform(transforms)
    base = StandardNormal(shape=[input_dim])
    return Flow(transform, base)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round6"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    needed_cols = META_COLS + DETECTOR_COLS + THEORY_COLS + ["label"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    feat_df = build_feature_frame(df)
    feat_df = feat_df.fillna(feat_df.median())
    feature_names = feat_df.columns.tolist()
    X = feat_df.to_numpy()
    y = df["label"].astype(int).to_numpy()

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X).astype(np.float32)

    # Supervised inspection of top features (from full data fit, to guide flow).
    top_feats = top_logreg_features(X_s, y, feature_names)
    top_path = artifacts_dir / "top_features.json"
    top_path.write_text(json.dumps(top_feats, indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    tensor_x = torch.from_numpy(X_s)
    dataset = TensorDataset(tensor_x)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)

    flow = build_maf(input_dim=X_s.shape[1]).to(device)
    optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

    epochs = 10
    flow.train()
    for epoch in range(epochs):
        total = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            # Negative log-likelihood
            nll = -flow.log_prob(batch_x).mean()
            nll.backward()
            optimizer.step()
            total += nll.item() * batch_x.size(0)
        if (epoch + 1) % 5 == 0:
            avg = total / len(dataset)
            print(f"epoch {epoch+1}/{epochs} nll {avg:.4f}")

    flow.eval()
    with torch.no_grad():
        full_x = tensor_x.to(device)
        nll = -flow.log_prob(full_x).cpu().numpy()

    auc = roc_auc_score(y, nll)
    qtiles = np.percentile(nll, [50, 90, 95, 99])

    # PCA for scatter only.
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(X_s)

    out_df = pd.DataFrame(
        {
            "pca1": pca_xy[:, 0],
            "pca2": pca_xy[:, 1],
            "maf_score": nll,
            "label": y,
            "run_number": df["run_number"],
        }
    )

    scores_path = artifacts_dir / "maf_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["pca1"],
        out_df["pca2"],
        c=out_df["maf_score"],
        s=6,
        cmap="viridis",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="MAF negative log-likelihood (higher = rarer)")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("MAF density anomaly score")
    plt.tight_layout()
    plot_path = artifacts_dir / "maf_pca_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", qtiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")
    print(f"Saved top features to {top_path}")


if __name__ == "__main__":
    main()
