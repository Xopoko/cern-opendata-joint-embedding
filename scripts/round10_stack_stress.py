"""Stack-level feature shuffle stress-test (teacher + flow + physics stacker).

Trains stacker (as in round8) on original data, then shuffles key features
at inference and measures stability of top-N anomaly ranking.

Outputs:
- artifacts/round10/stack_stress_summary.json

Metrics: val AUC of stacker; overlap/jaccard of top-50 and top-10
between baseline and perturbed rankings.

Runtime: ~3-4s CPU (flow 8 epochs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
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


def top_overlap(base_scores: np.ndarray, pert_scores: np.ndarray, top_n: int = 50) -> Dict[str, float]:
    base_idx = np.argsort(-base_scores)[:top_n]
    pert_idx = np.argsort(-pert_scores)[:top_n]
    base_set = set(base_idx.tolist())
    pert_set = set(pert_idx.tolist())
    inter = len(base_set & pert_set)
    union = len(base_set | pert_set)
    return {
        "overlap": inter,
        "jaccard": inter / union if union else 0.0,
    }


def perturb(df: pd.DataFrame, cols: List[str], rng: np.random.Generator) -> pd.DataFrame:
    pert = df.copy()
    for col in cols:
        perm = pert[col].to_numpy().copy()
        rng.shuffle(perm)
        pert[col] = perm
    return pert


def compute_stack_probs(
    feat_df: pd.DataFrame,
    scaler: StandardScaler,
    teacher: LogisticRegression,
    flow: Flow,
    train_idx: np.ndarray,
    phys_train: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    X_all_s = scaler.transform(feat_df.to_numpy())
    device = next(flow.parameters()).device
    with torch.no_grad():
        nll_all = -flow.log_prob(torch.from_numpy(X_all_s.astype(np.float32)).to(device)).cpu().numpy()

    phys = np.abs(feat_df["ht"].to_numpy() - feat_df["gen_ht"].to_numpy()) + np.abs(
        feat_df["met"].to_numpy() - feat_df["gen_met"].to_numpy()
    )
    # z using train stats
    phys_z = (phys - phys_train.mean()) / (phys_train.std() + 1e-6)
    # teacher probs
    p_all = teacher.predict_proba(X_all_s)[:, 1]
    nll_z = zscore(nll_all)  # full-sample z
    feats = np.stack([p_all, nll_z, phys_z], axis=1)
    stacker = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs")
    stacker.fit(feats[train_idx], labels[train_idx])
    return stacker.predict_proba(feats)[:, 1], stacker


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round10"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    needed_cols = META_COLS + DETECTOR_COLS + THEORY_COLS + ["label"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    feat_df = build_feature_frame(df)
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True))
    labels = df["label"].astype(int).to_numpy()

    idx = np.arange(len(labels))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(feat_df.to_numpy()[train_idx])
    X_val = scaler.transform(feat_df.to_numpy()[val_idx])

    teacher = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", n_jobs=-1)
    teacher.fit(X_train, labels[train_idx])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    flow = build_maf(input_dim=X_train.shape[1]).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train.astype(np.float32))), batch_size=512, shuffle=True)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    epochs = 8
    flow.train()
    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            nll = -flow.log_prob(bx).mean()
            nll.backward()
            opt.step()
    flow.eval()

    # Baseline stack probs
    phys_train = np.abs(df.loc[train_idx, "ht"].to_numpy() - df.loc[train_idx, "gen_ht"].to_numpy()) + np.abs(
        df.loc[train_idx, "met"].to_numpy() - df.loc[train_idx, "gen_met"].to_numpy()
    )
    base_probs, stacker = compute_stack_probs(feat_df, scaler, teacher, flow, train_idx, phys_train, labels)
    val_probs = base_probs[val_idx]
    val_auc = roc_auc_score(labels[val_idx], val_probs)

    rng = np.random.default_rng(42)
    scenarios = {
        "shuffle_n_btag": ["n_btag"],
        "shuffle_n_btag_met": ["n_btag", "met"],
        "shuffle_top4": ["n_btag", "met", "jet1_pt", "d_ht"],
    }

    results = {
        "val_auc": float(val_auc),
        "top_n": 50,
        "top10": {},
        "top50": {},
    }

    for name, cols in scenarios.items():
        pert_df = perturb(feat_df, cols, rng)
        pert_probs, _ = compute_stack_probs(pert_df, scaler, teacher, flow, train_idx, phys_train, labels)
        results["top50"][name] = top_overlap(base_probs, pert_probs, top_n=50)
        results["top10"][name] = top_overlap(base_probs, pert_probs, top_n=10)

    out_path = artifacts_dir / "stack_stress_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Val AUC stacker: {val_auc:.4f}")
    for name in scenarios:
        o50 = results["top50"][name]
        print(name, "top50 overlap", o50["overlap"], "jaccard", f"{o50['jaccard']:.3f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
