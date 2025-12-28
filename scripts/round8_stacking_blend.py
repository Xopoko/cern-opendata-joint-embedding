"""Stacked anomaly score: logistic regression on teacher prob, flow NLL, physics residual.

Pipeline:
- Features: meta + detector + theory + delta/ratio.
- Split 80/20 stratified train/val.
- StandardScaler fit on train.
- Teacher: logistic regression on train (class_weight=balanced) -> p_teacher.
- Flow: MAF (5x64, 8 epochs) trained on train standardized X -> NLL.
- Physics residual: |ht - gen_ht| + |met - gen_met|.
- Stacker: logistic regression on train components [p_teacher, z(NLL), z(phys_resid)] predicts label; evaluated on val.
Artifacts (<3 min CPU):
  - artifacts/round8/stack_scores.parquet
  - artifacts/round8/stack_pca_scatter.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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


def build_maf(input_dim: int, hidden_features: int = 64, num_flows: int = 5) -> Flow:
    transforms = []
    for _ in range(num_flows):
        transforms.append(MaskedAffineAutoregressiveTransform(features=input_dim, hidden_features=hidden_features))
        transforms.append(RandomPermutation(features=input_dim))
    transform = CompositeTransform(transforms)
    base = StandardNormal(shape=[input_dim])
    return Flow(transform, base)


def zscore(x: np.ndarray) -> np.ndarray:
    mu, std = x.mean(), x.std() + 1e-6
    return (x - mu) / std


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round8"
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

    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])

    # Teacher on train.
    teacher = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", n_jobs=-1)
    teacher.fit(X_train, y[train_idx])
    p_train = teacher.predict_proba(X_train)[:, 1]
    p_val = teacher.predict_proba(X_val)[:, 1]

    # Flow on train.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    tensor_train = torch.from_numpy(X_train.astype(np.float32))
    loader = DataLoader(TensorDataset(tensor_train), batch_size=512, shuffle=True)
    flow = build_maf(input_dim=X_train.shape[1]).to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    epochs = 8
    flow.train()
    for epoch in range(epochs):
        total = 0.0
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            nll = -flow.log_prob(bx).mean()
            nll.backward()
            opt.step()
            total += nll.item() * bx.size(0)
        if (epoch + 1) % 4 == 0:
            print(f"epoch {epoch+1}/{epochs} nll {total/len(loader.dataset):.4f}")

    flow.eval()
    with torch.no_grad():
        nll_train = -flow.log_prob(torch.from_numpy(X_train.astype(np.float32)).to(device)).cpu().numpy()
        nll_val = -flow.log_prob(torch.from_numpy(X_val.astype(np.float32)).to(device)).cpu().numpy()

    # Physics residuals.
    phys = np.abs(df["ht"].to_numpy() - df["gen_ht"].to_numpy()) + np.abs(df["met"].to_numpy() - df["gen_met"].to_numpy())
    phys_train = phys[train_idx]
    phys_val = phys[val_idx]

    # Compose stacking features.
    train_feats = np.stack([p_train, zscore(nll_train), zscore(phys_train)], axis=1)
    val_feats = np.stack([p_val, zscore(nll_val), zscore(phys_val)], axis=1)

    stacker = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs")
    stacker.fit(train_feats, y[train_idx])
    val_probs = stacker.predict_proba(val_feats)[:, 1]

    auc = roc_auc_score(y[val_idx], val_probs)
    qtiles = np.percentile(val_probs, [50, 90, 95, 99])

    # PCA for scatter (fit on all standardized X for visualization only).
    pca = PCA(n_components=2, random_state=42)
    X_all_s = scaler.transform(X)
    pca_xy = pca.fit_transform(X_all_s)

    # Build outputs for all events (stacker applied to all features using same z from val? Use train stats for z). Use train_stats for zscore.
    nll_all = np.concatenate([nll_train, nll_val])
    phys_all = phys
    p_all = np.concatenate([p_train, p_val])
    # z using train stats for consistency.
    nll_z_all = (nll_all - nll_train.mean()) / (nll_train.std() + 1e-6)
    phys_z_all = (phys_all - phys_train.mean()) / (phys_train.std() + 1e-6)
    all_feats = np.stack([p_all, nll_z_all, phys_z_all], axis=1)
    all_probs = stacker.predict_proba(all_feats)[:, 1]

    split = np.array(["train"] * len(y), dtype=object)
    split[val_idx] = "val"

    out_df = pd.DataFrame(
        {
            "pca1": pca_xy[:, 0],
            "pca2": pca_xy[:, 1],
            "stack_prob": all_probs,
            "teacher_p": p_all,
            "nll": nll_z_all,
            "phys_resid": phys_z_all,
            "label": y,
            "split": split,
            "run_number": df["run_number"],
        }
    )

    scores_path = artifacts_dir / "stack_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["pca1"],
        out_df["pca2"],
        c=out_df["stack_prob"],
        s=6,
        cmap="coolwarm",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="Stacked probability")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Stacked teacher + flow + physics score")
    plt.tight_layout()
    plot_path = artifacts_dir / "stack_pca_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", qtiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
