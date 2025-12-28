"""Check pileup/multiplicity bias of IsolationForest anomalies on ATLAS 3lep data.

Idea: IF currently ignores pileup explicitly. Test whether anomaly scores/top-N
are concentrated at high jet/lepton multiplicity (pileup proxy) after trimming
extreme lep_pt_sum/MET tails.

Outputs:
- artifacts/round22/atlas_data_iforest_pileup_summary.json
- artifacts/round22/atlas_data_iforest_pileup_bins.csv (jet_n & lep_n bin shares for top vs all)

Runtime: <2 min CPU (xrootd streaming).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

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
    "lep_n",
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
            "lep_n": np.asarray(arrs["lep_n"]),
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


def bin_share(series: pd.Series, mask_top: pd.Series, bins: Dict[str, pd.Series]) -> pd.DataFrame:
    records = []
    for name, bin_mask in bins.items():
        frac_all = float((bin_mask).mean())
        frac_top = float((bin_mask & mask_top).mean())
        records.append({"bin": name, "frac_top": frac_top, "frac_all": frac_all})
    return pd.DataFrame(records)


def main(top_n: int = 50) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round22"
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
    top_mask = df_trim.index.isin(top.index)

    # Spearman correlations with multiplicity proxies.
    corr_jet_n, _ = spearmanr(df_trim["jet_n"], scores)
    corr_lep_n, _ = spearmanr(df_trim["lep_n"], scores)

    bins = {
        "jet_n==0": df_trim["jet_n"] == 0,
        "jet_n==1": df_trim["jet_n"] == 1,
        "jet_n>=2": df_trim["jet_n"] >= 2,
        "lep_n==3": df_trim["lep_n"] == 3,
        "lep_n>3": df_trim["lep_n"] > 3,
    }
    bin_df = bin_share(df_trim["jet_n"], top_mask, bins)
    bin_path = artifacts_dir / "atlas_data_iforest_pileup_bins.csv"
    bin_df.to_csv(bin_path, index=False)

    summary = {
        "url": URL,
        "n_events_full": int(len(df)),
        "n_events_trim": int(len(df_trim)),
        "removed": int(len(df) - len(df_trim)),
        "top_n": top_n,
        "spearman_score_jet_n": float(corr_jet_n),
        "spearman_score_lep_n": float(corr_lep_n),
        "bin_path": str(bin_path),
        "bin_shares": bin_df.to_dict(orient="records"),
    }
    summary_path = artifacts_dir / "atlas_data_iforest_pileup_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Saved {summary_path} and {bin_path}; "
        f"rho(score, jet_n)={corr_jet_n:.3f}, rho(score, lep_n)={corr_lep_n:.3f}"
    )


if __name__ == "__main__":
    main()
