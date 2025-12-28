"""Bootstrap robustness of IsolationForest top-N anomalies on ATLAS 3lep data.

Inputs:
- root://eospublic.cern.ch//eos/opendata/atlas/OutreachDatasets/2020-08-19/3lep/Data/data_A.3lep.root

Outputs:
- artifacts/round20/atlas_data_iforest_bootstrap_summary.json (stability metrics)
- artifacts/round20/atlas_data_iforest_bootstrap_freq.csv (event frequency in top-N across bootstraps)
- artifacts/round20/atlas_data_iforest_bootstrap_jaccard.csv (per-run Jaccard vs baseline top-N)

Runtime: ~2–3 min CPU (xrootd streaming, no local download).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import awkward as ak
import numpy as np
import pandas as pd
import uproot
from sklearn.ensemble import IsolationForest


URL = (
    "root://eospublic.cern.ch//eos/opendata/atlas/OutreachDatasets/2020-08-19/"
    "3lep/Data/data_A.3lep.root"
)
BRANCHES = [
    "lep_pt",
    "lep_eta",
    "lep_phi",
    "lep_E",
    "lep_charge",
    "jet_n",
    "jet_pt",
    "met_et",
    "met_phi",
]


def _pad(arr: ak.Array, n: int, fill: float = 0.0) -> ak.Array:
    return ak.fill_none(ak.pad_none(arr, n, clip=True), fill)


def delta_phi(phi1: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    dphi = phi1 - phi2
    return (dphi + np.pi) % (2 * np.pi) - np.pi


def dilepton_mass(
    pt1: np.ndarray,
    eta1: np.ndarray,
    phi1: np.ndarray,
    pt2: np.ndarray,
    eta2: np.ndarray,
    phi2: np.ndarray,
) -> np.ndarray:
    dphi = delta_phi(phi1, phi2)
    deta = eta1 - eta2
    return np.sqrt(2 * pt1 * pt2 * (np.cosh(deta) - np.cos(dphi)))


def build_frame(url: str = URL) -> pd.DataFrame:
    with uproot.open(url) as f:
        arrs = f["mini"].arrays(BRANCHES, library="ak")

    lep_pt = _pad(arrs["lep_pt"], 3)
    lep_eta = _pad(arrs["lep_eta"], 3)
    lep_phi = _pad(arrs["lep_phi"], 3)
    lep_E = _pad(arrs["lep_E"], 3)
    lep_q = _pad(arrs["lep_charge"], 3)
    jet_pt = _pad(arrs["jet_pt"], 2)

    df = pd.DataFrame(
        {
            "lep1_pt": np.asarray(lep_pt[:, 0]),
            "lep2_pt": np.asarray(lep_pt[:, 1]),
            "lep3_pt": np.asarray(lep_pt[:, 2]),
            "lep1_eta": np.asarray(lep_eta[:, 0]),
            "lep2_eta": np.asarray(lep_eta[:, 1]),
            "lep3_eta": np.asarray(lep_eta[:, 2]),
            "lep1_phi": np.asarray(lep_phi[:, 0]),
            "lep2_phi": np.asarray(lep_phi[:, 1]),
            "lep3_phi": np.asarray(lep_phi[:, 2]),
            "lep1_E": np.asarray(lep_E[:, 0]),
            "lep2_E": np.asarray(lep_E[:, 1]),
            "lep3_E": np.asarray(lep_E[:, 2]),
            "lep1_q": np.asarray(lep_q[:, 0]),
            "lep2_q": np.asarray(lep_q[:, 1]),
            "lep3_q": np.asarray(lep_q[:, 2]),
            "jet_n": np.asarray(arrs["jet_n"]),
            "jet1_pt": np.asarray(jet_pt[:, 0]),
            "jet2_pt": np.asarray(jet_pt[:, 1]),
            "met_et": np.asarray(arrs["met_et"]),
            "met_phi": np.asarray(arrs["met_phi"]),
        }
    )

    df["lep_pt_sum"] = df["lep1_pt"] + df["lep2_pt"] + df["lep3_pt"]
    df["jet_pt_sum"] = df["jet1_pt"] + df["jet2_pt"]
    df["lep_E_sum"] = df["lep1_E"] + df["lep2_E"] + df["lep3_E"]
    df["m_ll12"] = dilepton_mass(
        df["lep1_pt"],
        df["lep1_eta"],
        df["lep1_phi"],
        df["lep2_pt"],
        df["lep2_eta"],
        df["lep2_phi"],
    )
    df["m_ll13"] = dilepton_mass(
        df["lep1_pt"],
        df["lep1_eta"],
        df["lep1_phi"],
        df["lep3_pt"],
        df["lep3_eta"],
        df["lep3_phi"],
    )
    df["m_ll23"] = dilepton_mass(
        df["lep2_pt"],
        df["lep2_eta"],
        df["lep2_phi"],
        df["lep3_pt"],
        df["lep3_eta"],
        df["lep3_phi"],
    )
    return df


def compute_quantiles(df: pd.DataFrame, fields: Iterable[str]) -> Dict[str, Dict[str, float]]:
    probs = [0.5, 0.9, 0.99, 0.999]
    out: Dict[str, Dict[str, float]] = {}
    for field in fields:
        q = df[field].quantile(probs)
        out[field] = {
            ("99.9" if p == 0.999 else str(int(p * 100))): float(qp)
            for p, qp in zip(probs, q)
        }
    return out


def tag_event(row: pd.Series, q99: Dict[str, float]) -> Tuple[str, str]:
    ratios = {
        "lep_pt_sum_r99": row["lep_pt_sum"] / q99["lep_pt_sum"],
        "jet1_pt_r99": row["jet1_pt"] / q99["jet1_pt"],
        "met_et_r99": row["met_et"] / q99["met_et"],
        "m_ll12_r99": row["m_ll12"] / q99["m_ll12"],
    }
    if any(not np.isfinite(v) for v in ratios.values()):
        return "artifact_suspect", "nonfinite ratios"
    if any(v > 10 for v in ratios.values()):
        return "artifact_suspect", ">10× q99"
    if sum(v > 2 for v in ratios.values()) >= 2:
        return "kinematic_tail", "multi-feature >2× q99"
    return "moderate_outlier", "localized density drop"


def fit_iforest(
    feats: np.ndarray,
    contamination: float,
    n_estimators: int,
    random_state: int,
) -> IsolationForest:
    clf = IsolationForest(
        random_state=random_state,
        n_estimators=n_estimators,
        contamination=contamination,
    )
    clf.fit(feats)
    return clf


def main(top_n: int = 10, n_runs: int = 15) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round20"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)
    full_q99 = {
        "lep_pt_sum": float(df["lep_pt_sum"].quantile(0.99)),
        "met_et": float(df["met_et"].quantile(0.99)),
    }

    mask = (df["lep_pt_sum"] <= 10 * full_q99["lep_pt_sum"]) & (
        df["met_et"] <= 10 * full_q99["met_et"]
    )
    df_trim = df.loc[mask].reset_index().rename(columns={"index": "event_idx"})

    feat_cols = [
        "lep1_pt",
        "lep2_pt",
        "lep3_pt",
        "lep1_eta",
        "lep2_eta",
        "lep3_eta",
        "lep1_q",
        "lep2_q",
        "lep3_q",
        "jet_n",
        "jet1_pt",
        "jet2_pt",
        "met_et",
        "lep_pt_sum",
        "jet_pt_sum",
        "lep_E_sum",
        "m_ll12",
        "m_ll13",
        "m_ll23",
    ]
    feat_array = df_trim[feat_cols].to_numpy()

    quant_fields = [
        "lep1_pt",
        "lep2_pt",
        "lep3_pt",
        "lep_pt_sum",
        "jet1_pt",
        "jet2_pt",
        "met_et",
        "m_ll12",
        "m_ll23",
    ]
    quantiles_trim = compute_quantiles(df_trim, quant_fields)
    q99_trim = {k: v["99"] for k, v in quantiles_trim.items()}

    # Baseline fit for reference top-N.
    base_clf = fit_iforest(
        feat_array, contamination=0.05, n_estimators=200, random_state=42
    )
    base_scores = -base_clf.score_samples(feat_array)
    base_order = np.argsort(base_scores)[::-1][:top_n]
    base_top = df_trim.iloc[base_order].copy()
    base_top_event_idx = base_top["event_idx"].tolist()
    base_rank_map = {evt: rank + 1 for rank, evt in enumerate(base_top_event_idx)}
    base_score_map = {int(evt): float(score) for evt, score in zip(base_top_event_idx, base_top["anomaly_score"] if "anomaly_score" in base_top else base_scores[base_order])}

    rng = np.random.default_rng(123)
    jaccards: List[float] = []
    freq: Counter[int] = Counter()
    rank_sum: defaultdict[int, float] = defaultdict(float)
    score_sum: defaultdict[int, float] = defaultdict(float)
    tag_counter: Counter[str] = Counter()
    jaccard_rows = []

    for run in range(n_runs):
        sample_idx = rng.integers(0, len(df_trim), size=len(df_trim))
        feats_sample = feat_array[sample_idx]
        clf = fit_iforest(
            feats_sample, contamination=0.05, n_estimators=150, random_state=202 + run
        )
        scores = -clf.score_samples(feat_array)
        order = np.argsort(scores)[::-1][:top_n]
        top_rows = df_trim.iloc[order]
        top_event_idx = top_rows["event_idx"].tolist()

        inter = len(set(top_event_idx) & set(base_top_event_idx))
        union = len(set(top_event_idx) | set(base_top_event_idx))
        jaccard = inter / union if union else 0.0
        jaccards.append(jaccard)
        jaccard_rows.append({"run": run, "jaccard": jaccard})

        for rank, (row_idx, score) in enumerate(zip(order, scores[order]), start=1):
            evt = int(df_trim.iloc[row_idx]["event_idx"])
            freq[evt] += 1
            rank_sum[evt] += rank
            score_sum[evt] += float(score)
            tag, _ = tag_event(df_trim.iloc[row_idx], q99_trim)
            tag_counter[tag] += 1

    freq_records = []
    for evt, count in freq.most_common():
        freq_records.append(
            {
                "event_idx": evt,
                "freq": count,
                "mean_rank": rank_sum[evt] / count,
                "mean_score": score_sum[evt] / count,
                "baseline_rank": base_rank_map.get(evt),
                "baseline_score": base_score_map.get(evt),
            }
        )

    freq_df = pd.DataFrame(freq_records)
    freq_df = freq_df.sort_values(["freq", "mean_rank"], ascending=[False, True])

    freq_path = artifacts_dir / "atlas_data_iforest_bootstrap_freq.csv"
    freq_df.to_csv(freq_path, index=False)

    jaccard_df = pd.DataFrame(jaccard_rows)
    jaccard_path = artifacts_dir / "atlas_data_iforest_bootstrap_jaccard.csv"
    jaccard_df.to_csv(jaccard_path, index=False)

    summary = {
        "url": URL,
        "n_events_trim": int(len(df_trim)),
        "removed": int(len(df) - len(df_trim)),
        "n_runs": n_runs,
        "top_n": top_n,
        "contamination": 0.05,
        "n_estimators_baseline": 200,
        "n_estimators_bootstrap": 150,
        "baseline_top_event_idx": [int(x) for x in base_top_event_idx],
        "jaccard": {
            "mean": float(np.mean(jaccards)),
            "min": float(np.min(jaccards)),
            "max": float(np.max(jaccards)),
        },
        "tag_counts_top10_total": dict(tag_counter),
        "quantiles_trim": quantiles_trim,
    }
    summary_path = artifacts_dir / "atlas_data_iforest_bootstrap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Saved {freq_path}, {jaccard_path}, {summary_path}; "
        f"mean Jaccard vs baseline={summary['jaccard']['mean']:.3f}"
    )


if __name__ == "__main__":
    main()
