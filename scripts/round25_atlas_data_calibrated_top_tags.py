"""Tag calibrated IsolationForest top anomalies (jet_n-CDF score) on ATLAS 3lep data.

Steps:
- Stream data via xrootd, trim lep_pt_sum/MET >10×q99 (artifact removal).
- Fit IF (same features), compute raw and jet_n-conditional calibrated scores.
- Rank by calibrated score, take top-N (50), tag events by quantile ratios of key kinematics.

Outputs:
- artifacts/round25/atlas_data_iforest_cal_top_tags.csv (top-N with tags/ratios)
- artifacts/round25/atlas_data_iforest_cal_top_tags_summary.json (quantiles, tag counts)

Runtime: <3 min CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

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


def compute_quantiles(df: pd.DataFrame, fields: Iterable[str], probs: Iterable[float]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for f in fields:
        q = df[f].quantile(probs)
        out[f] = {str(int(p * 100)): float(v) for p, v in zip(probs, q)}
    return out


def tag_event(row: pd.Series, q99: Dict[str, float]) -> Tuple[str, str, Dict[str, float]]:
    ratios = {
        "lep_pt_sum_r99": row["lep_pt_sum"] / q99["lep_pt_sum"],
        "jet1_pt_r99": row["jet1_pt"] / q99["jet1_pt"],
        "met_et_r99": row["met_et"] / q99["met_et"],
        "m_ll12_r99": row["m_ll12"] / q99["m_ll12"],
    }
    if any(not np.isfinite(v) for v in ratios.values()):
        return "artifact_suspect", "nonfinite ratios", ratios
    if any(v > 10 for v in ratios.values()):
        return "artifact_suspect", ">10× q99 on kinematics", ratios
    if sum(v > 2 for v in ratios.values()) >= 2:
        return "kinematic_tail", "multi-feature >2× q99", ratios
    return "moderate_outlier", "localized density drop", ratios


def main(top_n: int = 50) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round25"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)
    full_q99 = {
        "lep_pt_sum": float(df["lep_pt_sum"].quantile(0.99)),
        "met_et": float(df["met_et"].quantile(0.99)),
    }
    mask = (df["lep_pt_sum"] <= 10 * full_q99["lep_pt_sum"]) & (
        df["met_et"] <= 10 * full_q99["met_et"]
    )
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
    raw_scores = pd.Series(-clf.score_samples(df_trim[feat_cols].to_numpy()), index=df_trim.index)
    df_trim["cal_score"] = 1.0 - raw_scores.groupby(df_trim["jet_n"]).rank(pct=True, method="average")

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
    quantiles = compute_quantiles(df_trim, quant_fields, [0.5, 0.9, 0.99])
    q99 = {k: v["99"] for k, v in quantiles.items()}

    top = df_trim.sort_values("cal_score", ascending=False).head(top_n).copy()
    tags, reasons, ratios_list = [], [], []
    for _, row in top.iterrows():
        tag, reason, ratios = tag_event(row, q99)
        tags.append(tag)
        reasons.append(reason)
        ratios_list.append(ratios)

    top["tag"] = tags
    top["tag_reason"] = reasons
    top = pd.concat([top, pd.DataFrame(ratios_list)], axis=1)

    out_cols = [
        "cal_score",
        "tag",
        "tag_reason",
        "jet_n",
        "lep1_pt",
        "lep2_pt",
        "lep3_pt",
        "lep_pt_sum",
        "jet1_pt",
        "jet2_pt",
        "met_et",
        "m_ll12",
        "m_ll23",
        "lep_pt_sum_r99",
        "jet1_pt_r99",
        "met_et_r99",
        "m_ll12_r99",
    ]
    out_csv = artifacts_dir / "atlas_data_iforest_cal_top_tags.csv"
    top[out_cols].to_csv(out_csv, index=False)

    tag_counts = top["tag"].value_counts().to_dict()
    summary = {
        "url": URL,
        "n_events_trim": int(len(df_trim)),
        "removed": int(len(df) - len(df_trim)),
        "top_n": top_n,
        "tag_counts": tag_counts,
        "quantiles": quantiles,
        "q99": q99,
    }
    summary_path = artifacts_dir / "atlas_data_iforest_cal_top_tags_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved {out_csv} and {summary_path}; tags {tag_counts}")


if __name__ == "__main__":
    main()
