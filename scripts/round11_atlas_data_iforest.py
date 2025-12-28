"""IsolationForest on ATLAS 3lep Data (2020 outreach).

Input:
- root://eospublic.cern.ch//eos/opendata/atlas/OutreachDatasets/2020-08-19/3lep/Data/data_A.3lep.root

Outputs:
- artifacts/round11/atlas_data_iforest_scores.csv (top anomalies)
- artifacts/round11/atlas_data_iforest_summary.json

Runtime: <1 min CPU. No local download needed (xrootd streaming).
"""

from __future__ import annotations

import json
from pathlib import Path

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


def build_frame(url: str) -> pd.DataFrame:
    with uproot.open(url) as f:
        tree = f["mini"]
        arrs = tree.arrays(BRANCHES, library="ak")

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


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round11"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)
    feats = df[
        [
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
    ].to_numpy()

    clf = IsolationForest(random_state=42, n_estimators=200, contamination=0.05)
    clf.fit(feats)
    scores = -clf.score_samples(feats)

    out = df.copy()
    out["anomaly_score"] = scores
    out = out.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    out_csv = artifacts_dir / "atlas_data_iforest_scores.csv"
    out.head(100).to_csv(out_csv, index=False)

    summary = {
        "url": URL,
        "n_events": len(df),
        "score_p99": float(np.percentile(scores, 99)),
        "score_max": float(scores.max()),
        "contamination": 0.05,
    }
    (artifacts_dir / "atlas_data_iforest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Events", len(df))
    print("Top score", summary["score_max"])
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
