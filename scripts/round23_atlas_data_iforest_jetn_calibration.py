"""On-top jet_n calibration of IsolationForest scores for ATLAS 3lep data.

Goal: reduce jet multiplicity bias by mapping raw scores to within-bin empirical
CDF (per jet_n) and re-check bias metrics.

Outputs:
- artifacts/round23/atlas_data_iforest_jetn_cal_summary.json
- artifacts/round23/atlas_data_iforest_jetn_cal_bins.csv (bin shares raw vs calibrated)

Runtime: <3 min CPU (xrootd streaming).
"""

from __future__ import annotations

import json
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd
import uproot
from scipy.stats import spearmanr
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


def bin_shares(df: pd.DataFrame, mask_top: pd.Series) -> pd.DataFrame:
    bins = {
        "jet_n==0": df["jet_n"] == 0,
        "jet_n==1": df["jet_n"] == 1,
        "jet_n>=2": df["jet_n"] >= 2,
    }
    records = []
    for name, bmask in bins.items():
        frac_all = float(bmask.mean())
        frac_top = float((bmask & mask_top).mean())
        records.append({"bin": name, "frac_top": frac_top, "frac_all": frac_all})
    return pd.DataFrame(records)


def main(top_n: int = 50) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round23"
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
    df_trim["anomaly_score_raw"] = scores
    # Calibrated score: 1 - within-jet_n empirical CDF (higher = rarer within bin).
    df_trim["anomaly_score_cal"] = 1.0 - df_trim.groupby("jet_n")[
        "anomaly_score_raw"
    ].rank(pct=True, method="average")

    # Bias metrics.
    rho_raw, _ = spearmanr(df_trim["jet_n"], df_trim["anomaly_score_raw"])
    rho_cal, _ = spearmanr(df_trim["jet_n"], df_trim["anomaly_score_cal"])

    df_trim = df_trim.reset_index().rename(columns={"index": "row_idx"})

    top_raw = df_trim.sort_values("anomaly_score_raw", ascending=False).head(top_n)
    top_cal = df_trim.sort_values("anomaly_score_cal", ascending=False).head(top_n)

    top_mask_raw = df_trim.index.isin(top_raw.index)
    top_mask_cal = df_trim.index.isin(top_cal.index)

    bins_raw = bin_shares(df_trim, top_mask_raw).rename(
        columns={"frac_top": "frac_top_raw"}
    )
    bins_cal = bin_shares(df_trim, top_mask_cal).rename(
        columns={"frac_top": "frac_top_cal"}
    )
    bins = pd.merge(bins_raw, bins_cal, on=["bin", "frac_all"], how="outer")
    bins_path = artifacts_dir / "atlas_data_iforest_jetn_cal_bins.csv"
    bins.to_csv(bins_path, index=False)

    summary = {
        "url": URL,
        "n_events_trim": int(len(df_trim)),
        "removed": int(len(df) - len(df_trim)),
        "top_n": top_n,
        "spearman_score_jet_n_raw": float(rho_raw),
        "spearman_score_jet_n_cal": float(rho_cal),
        "bin_shares": bins.to_dict(orient="records"),
        "bins_path": str(bins_path),
    }
    summary_path = artifacts_dir / "atlas_data_iforest_jetn_cal_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Saved {summary_path} and {bins_path}; "
        f"rho_raw={rho_raw:.3f}, rho_cal={rho_cal:.3f}"
    )


if __name__ == "__main__":
    main()
