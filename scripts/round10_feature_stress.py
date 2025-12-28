"""Feature permutation stress-test for teacher scorer.

Trains logistic regression (teacher) on full feature set, then perturbs
key features by shuffling and measures top-N stability.

Outputs:
- artifacts/round10/feature_stress_summary.json
- metrics: val_auc, overlap/jaccard for top-50 and top-10 under perturbations.

Runtime: ~2s CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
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


def perturb_features(feat_df: pd.DataFrame, cols: List[str], rng: np.random.Generator) -> pd.DataFrame:
    perturbed = feat_df.copy()
    for col in cols:
        perm = perturbed[col].to_numpy().copy()
        rng.shuffle(perm)
        perturbed[col] = perm
    return perturbed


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


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round10"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    needed = META_COLS + DETECTOR_COLS + THEORY_COLS + ["label"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    feat_df = build_feature_frame(df).fillna(0.0)
    X = feat_df.to_numpy()
    y = df["label"].astype(int).to_numpy()

    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])

    teacher = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", n_jobs=-1)
    teacher.fit(X_train, y[train_idx])
    val_probs = teacher.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y[val_idx], val_probs)

    base_probs = teacher.predict_proba(scaler.transform(X))[:, 1]

    rng = np.random.default_rng(42)
    scenarios = {
        "shuffle_n_btag": ["n_btag"],
        "shuffle_n_btag_met": ["n_btag", "met"],
        "shuffle_top4": ["n_btag", "met", "jet1_pt", "d_ht"],
    }

    results = {
        "val_auc": val_auc,
        "top_n": 50,
        "top10": {},
        "top50": {},
    }

    for name, cols in scenarios.items():
        perturbed_df = perturb_features(feat_df, cols, rng)
        pert_probs = teacher.predict_proba(scaler.transform(perturbed_df.to_numpy()))[:, 1]
        res50 = top_overlap(base_probs, pert_probs, top_n=50)
        res10 = top_overlap(base_probs, pert_probs, top_n=10)
        results["top50"][name] = res50
        results["top10"][name] = res10

    out_path = artifacts_dir / "feature_stress_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Validation AUC: {val_auc:.4f}")
    for name in scenarios:
        print(
            name,
            "top50 overlap",
            results["top50"][name]["overlap"],
            "jaccard",
            f"{results['top50'][name]['jaccard']:.3f}",
        )
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
