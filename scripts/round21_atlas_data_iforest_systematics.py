"""Run/trigger systematics check for IsolationForest anomalies on ATLAS 3lep data.

Procedure:
- Stream data via xrootd, trim events with lep_pt_sum or MET >10×q99 (to drop obvious artifacts).
- Fit IsolationForest (same features as earlier rounds).
- Take top-N anomalies and measure concentration by runNumber and triggers (trigE/M/P) vs baseline.

Outputs:
- artifacts/round21/atlas_data_iforest_run_systematics_summary.json
- artifacts/round21/atlas_data_iforest_run_counts.csv (top-N vs all runs)
- artifacts/round21/atlas_data_iforest_top50_runs.csv (top-N table with run/trigger info)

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
    "runNumber",
    "eventNumber",
    "trigE",
    "trigM",
    "trigP",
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
            "runNumber": np.asarray(arrs["runNumber"]),
            "eventNumber": np.asarray(arrs["eventNumber"]),
            "trigE": np.asarray(arrs["trigE"]).astype(int),
            "trigM": np.asarray(arrs["trigM"]).astype(int),
            "trigP": np.asarray(arrs["trigP"]).astype(int),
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


def compute_run_counts(top: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    top_counts = top["runNumber"].value_counts().rename("count_top")
    full_counts = full["runNumber"].value_counts().rename("count_all")
    df = pd.concat([top_counts, full_counts], axis=1).fillna(0).astype(int)
    df["frac_top"] = df["count_top"] / len(top)
    df["frac_all"] = df["count_all"] / len(full)
    df = df.reset_index().rename(columns={"index": "runNumber"})
    return df.sort_values("count_top", ascending=False)


def main(top_n: int = 50) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round21"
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
    scores = -clf.score_samples(df_trim[feat_cols].to_numpy())

    df_trim = df_trim.copy()
    df_trim["anomaly_score"] = scores
    df_trim = df_trim.reset_index().rename(columns={"index": "row_idx"})
    top = df_trim.sort_values("anomaly_score", ascending=False).head(top_n).copy()

    run_counts = compute_run_counts(top, df_trim)
    run_counts_path = artifacts_dir / "atlas_data_iforest_run_counts.csv"
    run_counts.to_csv(run_counts_path, index=False)

    trig_cols = ["trigE", "trigM", "trigP"]
    trig_frac_top = {c: float(top[c].mean()) for c in trig_cols}
    trig_frac_all = {c: float(df_trim[c].mean()) for c in trig_cols}

    max_run_row = run_counts.iloc[0]
    baseline_max_run_frac = float(
        df_trim["runNumber"].value_counts().iloc[0] / len(df_trim)
    )

    top_out_cols = [
        "row_idx",
        "runNumber",
        "eventNumber",
        "anomaly_score",
        "trigE",
        "trigM",
        "trigP",
        "lep_pt_sum",
        "met_et",
        "jet1_pt",
        "m_ll12",
    ]
    top_path = artifacts_dir / "atlas_data_iforest_top50_runs.csv"
    top[top_out_cols].to_csv(top_path, index=False)

    summary = {
        "url": URL,
        "n_events_full": int(len(df)),
        "n_events_trim": int(len(df_trim)),
        "removed": int(len(df) - len(df_trim)),
        "top_n": top_n,
        "max_run_top": int(max_run_row["runNumber"]),
        "max_run_top_frac": float(max_run_row["frac_top"]),
        "baseline_max_run_frac": baseline_max_run_frac,
        "trig_frac_top": trig_frac_top,
        "trig_frac_all": trig_frac_all,
        "run_counts_path": str(run_counts_path),
        "top_path": str(top_path),
    }
    summary_path = artifacts_dir / "atlas_data_iforest_run_systematics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Saved {summary_path}, {run_counts_path}, {top_path}; "
        f"max run frac top={summary['max_run_top_frac']:.3f} vs baseline {baseline_max_run_frac:.3f}"
    )


if __name__ == "__main__":
    main()
