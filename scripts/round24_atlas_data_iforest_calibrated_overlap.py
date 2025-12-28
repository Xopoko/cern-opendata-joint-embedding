"""Compare raw vs jet_n-calibrated IsolationForest scores and stratified IF baselines.

Actions:
- Fit IF on trimmed ATLAS 3lep data (same features as previous rounds).
- Compute raw score and jet_n-conditional calibrated score (1 - within-bin CDF).
- Build top-N lists (50/100/200) for raw, calibrated, stratified IF (per jet_n).
- Measure overlaps, jet_n composition changes, trigger fractions, and key feature quantiles.

Outputs:
- artifacts/round24/atlas_data_iforest_cal_overlap_summary.json (metrics/overlaps)
- artifacts/round24/atlas_data_iforest_cal_top_compare.csv (flags for membership in top lists)
- artifacts/round24/atlas_data_iforest_cal_quantiles.json (feature quantiles raw vs cal)

Runtime: <4 min CPU (xrootd streaming).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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


def fit_if(feats: np.ndarray, contamination: float = 0.05, n_estimators: int = 200, seed: int = 42) -> IsolationForest:
    clf = IsolationForest(
        random_state=seed, n_estimators=n_estimators, contamination=contamination
    )
    clf.fit(feats)
    return clf


def quantiles_for(df: pd.DataFrame, cols: Iterable[str], probs: Iterable[float]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for c in cols:
        q = df[c].quantile(probs)
        out[c] = {str(int(p * 100)): float(v) for p, v in zip(probs, q)}
    return out


def stratified_if_scores(df: pd.DataFrame, feat_cols: List[str]) -> pd.Series:
    """Train IF separately per jet_n bin and return combined percentile score (higher=rarer)."""
    scores = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    for bin_name, mask in {
        "jet_n==0": df["jet_n"] == 0,
        "jet_n==1": df["jet_n"] == 1,
        "jet_n>=2": df["jet_n"] >= 2,
    }.items():
        if mask.sum() == 0:
            continue
        feats_bin = df.loc[mask, feat_cols].to_numpy()
        clf = fit_if(feats_bin, seed=100 + hash(bin_name) % 1000)
        raw = -clf.score_samples(feats_bin)
        ranks = pd.Series(raw, index=df.index[mask]).rank(pct=True, method="average")
        scores.loc[mask] = 1.0 - ranks
    return scores


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round24"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)
    full_q99 = {
        "lep_pt_sum": float(df["lep_pt_sum"].quantile(0.99)),
        "met_et": float(df["met_et"].quantile(0.99)),
    }
    mask = (df["lep_pt_sum"] <= 10 * full_q99["lep_pt_sum"]) & (
        df["met_et"] <= 10 * full_q99["met_et"]
    )
    df = df.loc[mask].reset_index(drop=True)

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

    clf = fit_if(df[feat_cols].to_numpy())
    raw_score = -clf.score_samples(df[feat_cols].to_numpy())
    df["raw_score"] = raw_score
    df["cal_score"] = 1.0 - df.groupby("jet_n")["raw_score"].rank(pct=True, method="average")

    rho_raw, _ = spearmanr(df["jet_n"], df["raw_score"])
    rho_cal, _ = spearmanr(df["jet_n"], df["cal_score"])

    df["strat_score"] = stratified_if_scores(df, feat_cols)

    sizes = [50, 100, 200]
    overlaps = {}
    jet_bins = {"jet_n==0": df["jet_n"] == 0, "jet_n==1": df["jet_n"] == 1, "jet_n>=2": df["jet_n"] >= 2}

    top_flags = pd.DataFrame(index=df.index)
    for label, score_col in [("raw", "raw_score"), ("cal", "cal_score"), ("strat", "strat_score")]:
        for n in sizes:
            sel = df.nlargest(n, score_col).index
            top_flags[f"{label}_top{n}"] = top_flags.index.isin(sel)

    for n in sizes:
        raw_set = set(df.nlargest(n, "raw_score").index)
        cal_set = set(df.nlargest(n, "cal_score").index)
        strat_set = set(df.nlargest(n, "strat_score").index)
        overlaps[f"raw_vs_cal_top{n}"] = len(raw_set & cal_set) / len(cal_set)
        overlaps[f"cal_vs_strat_top{n}"] = len(cal_set & strat_set) / len(cal_set)
        overlaps[f"raw_vs_strat_top{n}"] = len(raw_set & strat_set) / len(strat_set)
        for bin_name, bin_mask in jet_bins.items():
            bin_idx = set(df.index[bin_mask])
            overlaps[f"raw_vs_cal_{bin_name}_top{n}"] = len(raw_set & cal_set & bin_idx) / max(1, len(cal_set & bin_idx))

    def trig_frac(sub: pd.DataFrame) -> Dict[str, float]:
        return {"trigE": float(sub["trigE"].mean()), "trigM": float(sub["trigM"].mean()), "trigP": float(sub["trigP"].mean())}

    trig_raw50 = trig_frac(df.nlargest(50, "raw_score"))
    trig_cal50 = trig_frac(df.nlargest(50, "cal_score"))

    quant_cols = ["lep_pt_sum", "met_et", "m_ll12", "m_ll23", "jet1_pt"]
    probs = [0.5, 0.9, 0.99]
    quant_raw = quantiles_for(df.nlargest(50, "raw_score"), quant_cols, probs)
    quant_cal = quantiles_for(df.nlargest(50, "cal_score"), quant_cols, probs)
    quantiles_path = artifacts_dir / "atlas_data_iforest_cal_quantiles.json"
    quantiles_path.write_text(
        json.dumps({"raw_top50": quant_raw, "cal_top50": quant_cal}, indent=2),
        encoding="utf-8",
    )

    compare_df = df[
        [
            "runNumber",
            "eventNumber",
            "jet_n",
            "trigE",
            "trigM",
            "trigP",
            "raw_score",
            "cal_score",
            "strat_score",
            "lep_pt_sum",
            "met_et",
            "m_ll12",
            "m_ll23",
        ]
    ].copy()
    compare_df = pd.concat([compare_df, top_flags], axis=1)
    compare_path = artifacts_dir / "atlas_data_iforest_cal_top_compare.csv"
    compare_df.to_csv(compare_path, index=False)

    summary = {
        "url": URL,
        "n_events_trim": int(len(df)),
        "removed": int(len(build_frame(URL)) - len(df)),
        "rho_raw": float(rho_raw),
        "rho_cal": float(rho_cal),
        "overlaps": overlaps,
        "trig_raw_top50": trig_raw50,
        "trig_cal_top50": trig_cal50,
        "quantiles_path": str(quantiles_path),
        "compare_path": str(compare_path),
    }
    summary_path = artifacts_dir / "atlas_data_iforest_cal_overlap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Saved {summary_path}, {compare_path}, {quantiles_path}; "
        f"rho_raw={rho_raw:.3f}, rho_cal={rho_cal:.3f}"
    )


if __name__ == "__main__":
    main()
