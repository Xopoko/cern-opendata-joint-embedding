"""IsolationForest with tail trimming on ATLAS 3lep data.

Idea: remove extreme tail events (>10× q99 on lep_pt_sum or MET) as reconstruction artifacts,
refit IF, and inspect top anomalies + tag composition.

Inputs:
- root://eospublic.cern.ch//eos/opendata/atlas/OutreachDatasets/2020-08-19/3lep/Data/data_A.3lep.root

Outputs:
- artifacts/round19/atlas_data_iforest_trim_top10.csv
- artifacts/round19/atlas_data_iforest_trim_summary.json

Runtime: <2 min CPU (xrootd streaming).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable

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


def dilepton_mass(pt1: np.ndarray, eta1: np.ndarray, phi1: np.ndarray, pt2: np.ndarray, eta2: np.ndarray, phi2: np.ndarray) -> np.ndarray:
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
    df["m_ll12"] = dilepton_mass(df["lep1_pt"], df["lep1_eta"], df["lep1_phi"], df["lep2_pt"], df["lep2_eta"], df["lep2_phi"])
    df["m_ll13"] = dilepton_mass(df["lep1_pt"], df["lep1_eta"], df["lep1_phi"], df["lep3_pt"], df["lep3_eta"], df["lep3_phi"])
    df["m_ll23"] = dilepton_mass(df["lep2_pt"], df["lep2_eta"], df["lep2_phi"], df["lep3_pt"], df["lep3_eta"], df["lep3_phi"])
    return df


def compute_quantiles(df: pd.DataFrame, fields: Iterable[str]) -> Dict[str, Dict[str, float]]:
    probs = [0.5, 0.9, 0.99, 0.999]
    out: Dict[str, Dict[str, float]] = {}
    for field in fields:
        q = df[field].quantile(probs)
        out[field] = {("99.9" if p == 0.999 else str(int(p * 100))): float(qp) for p, qp in zip(probs, q)}
    return out


def tag_event(row: pd.Series, q99: Dict[str, float]) -> tuple[str, str]:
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


def main(top_n: int = 10) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round19"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)
    full_q99 = {
        "lep_pt_sum": float(df["lep_pt_sum"].quantile(0.99)),
        "met_et": float(df["met_et"].quantile(0.99)),
    }

    mask = (df["lep_pt_sum"] <= 10 * full_q99["lep_pt_sum"]) & (df["met_et"] <= 10 * full_q99["met_et"])
    df_trim = df.loc[mask].reset_index(drop=True)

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

    clf = IsolationForest(random_state=42, n_estimators=200, contamination=0.05)
    clf.fit(df_trim[feat_cols].to_numpy())
    scores = -clf.score_samples(df_trim[feat_cols].to_numpy())

    df_trim = df_trim.copy()
    df_trim["anomaly_score"] = scores
    df_trim = df_trim.reset_index().rename(columns={"index": "event_idx"})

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

    top = df_trim.sort_values("anomaly_score", ascending=False).head(top_n).copy()
    tags, reasons = [], []
    for _, row in top.iterrows():
        tag, reason = tag_event(row, q99_trim)
        tags.append(tag)
        reasons.append(reason)
    top["tag"] = tags
    top["tag_reason"] = reasons

    out_cols = [
        "event_idx",
        "anomaly_score",
        "tag",
        "tag_reason",
        "lep_pt_sum",
        "jet1_pt",
        "met_et",
        "m_ll12",
        "m_ll23",
    ]
    out_csv = artifacts_dir / "atlas_data_iforest_trim_top10.csv"
    top[out_cols].to_csv(out_csv, index=False)

    summary = {
        "url": URL,
        "n_events_full": int(len(df)),
        "n_events_trim": int(len(df_trim)),
        "removed": int(len(df) - len(df_trim)),
        "full_q99": full_q99,
        "tag_counts": top["tag"].value_counts().to_dict(),
        "max_lep_pt_sum_r99": float((top["lep_pt_sum"] / q99_trim["lep_pt_sum"]).max()),
        "max_met_et_r99": float((top["met_et"] / q99_trim["met_et"]).max()),
        "quantiles_trim": quantiles_trim,
    }
    summary_path = artifacts_dir / "atlas_data_iforest_trim_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved {out_csv} and {summary_path}; removed {summary['removed']} tail events")


if __name__ == "__main__":
    main()
