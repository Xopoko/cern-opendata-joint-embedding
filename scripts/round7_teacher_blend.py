"""Teacher-blended anomaly score: flow NLL + logreg residual + physics delta.

Components:
- Teacher: logistic regression probability on full feature set (meta/detector/theory/delta/ratio).
- Flow: masked autoregressive flow NLL on standardized features.
- Physics residual: |ht - gen_ht| + |met - gen_met|.

Final score = z(NLL) + z(1 - p_teacher) + z(physics_resid).
Higher = more anomalous. Runtime: ~1-2 min CPU.
Artifacts:
  - artifacts/round7/blend_scores.parquet
  - artifacts/round7/blend_pca_scatter.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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
    artifacts_dir = root / "artifacts" / "round7"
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

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    # Teacher prob on full data (logreg, balanced).
    clf = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", n_jobs=-1)
    clf.fit(X_s, y)
    p_teacher = clf.predict_proba(X_s)[:, 1]

    # Flow model.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    tensor_x = torch.from_numpy(X_s.astype(np.float32))
    loader = DataLoader(TensorDataset(tensor_x), batch_size=512, shuffle=True)
    flow = build_maf(input_dim=X_s.shape[1]).to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    epochs = 8
    flow.train()
    for epoch in range(epochs):
        total = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            opt.zero_grad()
            nll = -flow.log_prob(batch_x).mean()
            nll.backward()
            opt.step()
            total += nll.item() * batch_x.size(0)
        if (epoch + 1) % 4 == 0:
            print(f"epoch {epoch+1}/{epochs} nll {total/len(loader.dataset):.4f}")

    flow.eval()
    with torch.no_grad():
        nll = -flow.log_prob(tensor_x.to(device)).cpu().numpy()

    # Physics residual channel.
    phys_resid = np.abs(df["ht"].to_numpy() - df["gen_ht"].to_numpy()) + np.abs(df["met"].to_numpy() - df["gen_met"].to_numpy())

    score = zscore(nll) + zscore(1 - p_teacher) + zscore(phys_resid)

    auc = roc_auc_score(y, score)
    qtiles = np.percentile(score, [50, 90, 95, 99])

    # PCA for scatter only.
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(X_s)

    out_df = pd.DataFrame(
        {
            "pca1": pca_xy[:, 0],
            "pca2": pca_xy[:, 1],
            "blend_score": score,
            "label": y,
            "run_number": df["run_number"],
            "teacher_p": p_teacher,
            "nll": nll,
            "phys_resid": phys_resid,
        }
    )

    scores_path = artifacts_dir / "blend_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["pca1"],
        out_df["pca2"],
        c=out_df["blend_score"],
        s=6,
        cmap="plasma",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="Blend score (higher = more anomalous)")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Teacher + flow + physics blended score")
    plt.tight_layout()
    plot_path = artifacts_dir / "blend_pca_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", qtiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
