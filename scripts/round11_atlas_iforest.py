"""Quick anomaly sweep on ATLAS 2lep MC sample using IsolationForest.

Data source (1 MB): https://opendata.cern.ch/record/15003
file: root://eospublic.cern.ch//eos/opendata/atlas/OutreachDatasets/2020-08-19/2lep/MC/mc_303334.RS_G_ZZ_llll_c10_m2000.2lep.root

Outputs:
- artifacts/round11/atlas_iforest_scores.csv (top anomalies sorted by score)
- artifacts/round11/atlas_iforest_summary.json (metadata + thresholds)

Runtime: <1 min CPU.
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
    "2lep/MC/mc_303334.RS_G_ZZ_llll_c10_m2000.2lep.root"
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


def _pad_to(arr: ak.Array, n: int, fill: float = 0.0) -> ak.Array:
    return ak.fill_none(ak.pad_none(arr, n, clip=True), fill)


def build_frame(url: str) -> pd.DataFrame:
    with uproot.open(url) as f:
        tree = f["mini"]
        arrs = tree.arrays(BRANCHES, library="ak")

    # Pad variable-length lep/jet to fixed size (2 leptons, 2 jets).
    lep_pt = _pad_to(arrs["lep_pt"], 2)
    lep_eta = _pad_to(arrs["lep_eta"], 2)
    lep_phi = _pad_to(arrs["lep_phi"], 2)
    lep_E = _pad_to(arrs["lep_E"], 2)
    lep_q = _pad_to(arrs["lep_charge"], 2)
    jet_pt = _pad_to(arrs["jet_pt"], 2)

    df = pd.DataFrame(
        {
            "lep1_pt": np.asarray(lep_pt[:, 0]),
            "lep2_pt": np.asarray(lep_pt[:, 1]),
            "lep1_eta": np.asarray(lep_eta[:, 0]),
            "lep2_eta": np.asarray(lep_eta[:, 1]),
            "lep1_phi": np.asarray(lep_phi[:, 0]),
            "lep2_phi": np.asarray(lep_phi[:, 1]),
            "lep1_E": np.asarray(lep_E[:, 0]),
            "lep2_E": np.asarray(lep_E[:, 1]),
            "lep1_q": np.asarray(lep_q[:, 0]),
            "lep2_q": np.asarray(lep_q[:, 1]),
            "jet_n": np.asarray(arrs["jet_n"]),
            "jet1_pt": np.asarray(jet_pt[:, 0]),
            "jet2_pt": np.asarray(jet_pt[:, 1]),
            "met_et": np.asarray(arrs["met_et"]),
            "met_phi": np.asarray(arrs["met_phi"]),
        }
    )
    # Derived features: total lep pt sum, dilepton mass proxy (E-sum), jet sum.
    df["lep_pt_sum"] = df["lep1_pt"] + df["lep2_pt"]
    df["jet_pt_sum"] = df["jet1_pt"] + df["jet2_pt"]
    df["lep_E_sum"] = df["lep1_E"] + df["lep2_E"]
    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts_dir = root / "artifacts" / "round11"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = build_frame(URL)
    features = df[
        [
            "lep1_pt",
            "lep2_pt",
            "lep1_eta",
            "lep2_eta",
            "lep1_q",
            "lep2_q",
            "jet_n",
            "jet1_pt",
            "jet2_pt",
            "met_et",
            "lep_pt_sum",
            "jet_pt_sum",
            "lep_E_sum",
        ]
    ].to_numpy()

    clf = IsolationForest(random_state=42, n_estimators=200, contamination=0.05)
    clf.fit(features)
    scores = -clf.score_samples(features)  # higher = more anomalous

    df_out = df.copy()
    df_out["anomaly_score"] = scores
    df_out = df_out.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

    out_csv = artifacts_dir / "atlas_iforest_scores.csv"
    df_out.head(100).to_csv(out_csv, index=False)

    summary = {
        "url": URL,
        "n_events": len(df),
        "score_p99": float(np.percentile(scores, 99)),
        "score_max": float(scores.max()),
        "contamination": 0.05,
    }
    (artifacts_dir / "atlas_iforest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Events", len(df))
    print("Top score", summary["score_max"])
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
