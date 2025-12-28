"""Interpret top IsolationForest anomalies on ATLAS 3lep data.

Inputs:
- root://eospublic.cern.ch//eos/opendata/atlas/OutreachDatasets/2020-08-19/3lep/Data/data_A.3lep.root

Outputs:
- artifacts/round18/atlas_data_iforest_top10_interpret.csv (top-N with tags)
- artifacts/round18/atlas_data_iforest_top10_summary.json (baseline quantiles + tag counts)

Runtime: <2 min CPU, streaming via xrootd (no local download).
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


def tag_event(row: pd.Series, q99: Dict[str, float]) -> tuple[str, str, Dict[str, float]]:
    ratios = {
        "lep_pt_sum_r99": row["lep_pt_sum"] / q99["lep_pt_sum"],
        "jet1_pt_r99": row["jet1_pt"] / q99["jet1_pt"],
        "met_et_r99": row["met_et"] / q99["met_et"],
        "m_ll12_r99": row["m_ll12"] / q99["m_ll12"],
    }

    if any(not np.isfinite(v) for v in ratios.values()):
        tag = "artifact_suspect"
        reason = "nonfinite ratios"
    elif any(v > 10 for v in ratios.values()):
        tag = "artifact_suspect"
        reason = ">10× q99 on kinematics"
    elif sum(v > 2 for v in ratios.values()) >= 2:
        tag = "kinematic_tail"
        reason = "multi-feature >2× q99"
    else:
        tag = "moderate_outlier"
        reason = "localized density drop"

    drivers = sorted(ratios.items(), key=lambda kv: kv[1], reverse=True)[:2]
    driver_txt = ", ".join(f"{k}:{v:.1f}×" for k, v in drivers)
    return tag, f"{reason}; drivers {driver_txt}", ratios


def main(top_n: int = 10) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round18"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)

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
    clf.fit(df[feat_cols].to_numpy())
    scores = -clf.score_samples(df[feat_cols].to_numpy())

    df_scored = df.copy()
    df_scored["anomaly_score"] = scores
    df_scored = df_scored.reset_index().rename(columns={"index": "event_idx"})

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
    quantiles = compute_quantiles(df_scored, quant_fields)
    q99 = {k: v["99"] for k, v in quantiles.items()}

    top = df_scored.sort_values("anomaly_score", ascending=False).head(top_n).copy()
    tags, reasons, ratios_list = [], [], []
    for _, row in top.iterrows():
        tag, reason, ratios = tag_event(row, q99)
        tags.append(tag)
        reasons.append(reason)
        ratios_list.append(ratios)

    top["tag"] = tags
    top["tag_reason"] = reasons
    ratio_df = pd.DataFrame(ratios_list)
    top = pd.concat([top, ratio_df], axis=1)

    def to_gev(series: pd.Series) -> pd.Series:
        return series / 1e3

    top_out = top[
        [
            "event_idx",
            "anomaly_score",
            "tag",
            "tag_reason",
            "lep1_pt",
            "lep2_pt",
            "lep3_pt",
            "lep_pt_sum",
            "jet_n",
            "jet1_pt",
            "met_et",
            "m_ll12",
            "m_ll23",
            "lep_pt_sum_r99",
            "jet1_pt_r99",
            "met_et_r99",
            "m_ll12_r99",
        ]
    ].copy()

    # Add GeV-scaled helper columns for readability.
    top_out["lep1_pt_gev"] = to_gev(top_out["lep1_pt"])
    top_out["lep2_pt_gev"] = to_gev(top_out["lep2_pt"])
    top_out["lep3_pt_gev"] = to_gev(top_out["lep3_pt"])
    top_out["lep_pt_sum_gev"] = to_gev(top_out["lep_pt_sum"])
    top_out["jet1_pt_gev"] = to_gev(top_out["jet1_pt"])
    top_out["met_et_gev"] = to_gev(top_out["met_et"])
    top_out["m_ll12_gev"] = to_gev(top_out["m_ll12"])
    top_out["m_ll23_gev"] = to_gev(top_out["m_ll23"])

    out_csv = artifacts_dir / "atlas_data_iforest_top10_interpret.csv"
    top_out.to_csv(out_csv, index=False)

    tag_counts = top_out["tag"].value_counts().to_dict()
    summary = {
        "url": URL,
        "top_n": top_n,
        "tag_counts": tag_counts,
        "baseline_quantiles": quantiles,
        "notes": "Ratios computed vs dataset 99th percentile; artifact_suspect if any driver >10× q99.",
    }

    summary_path = artifacts_dir / "atlas_data_iforest_top10_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved {out_csv} and {summary_path}")


if __name__ == "__main__":
    main()
