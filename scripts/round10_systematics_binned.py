"""Systematics check with coarse run bins for top-N stacker anomalies.

Creates quantile bins over run_number to avoid single-event inflation.

Outputs:
- artifacts/round10/systematics_enrichment_binned.csv
- artifacts/round10/systematics_summary_binned.json

Runtime: <1s CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


FACTORS: List[str] = ["run_bin", "trigger_ht", "trigger_met", "trigger_singlemu"]


def compute_enrichment(
    series: pd.Series, top_idx: Iterable[int], top_n: int, total_n: int, factor: str
) -> List[dict]:
    base_counts = series.value_counts()
    top_counts = series.loc[top_idx].value_counts()
    levels = sorted(base_counts.index.tolist())

    rows = []
    for level in levels:
        base = int(base_counts.get(level, 0))
        top = int(top_counts.get(level, 0))
        base_share = base / total_n
        top_share = top / top_n
        enrichment = top_share / base_share if base_share > 0 else np.nan
        rows.append(
            {
                "factor": factor,
                "level": level,
                "top_count": top,
                "all_count": base,
                "top_share": top_share,
                "all_share": base_share,
                "enrichment": enrichment,
            }
        )
    return rows


def cohen_d(top: np.ndarray, rest: np.ndarray) -> float:
    top_var = np.var(top, ddof=1)
    rest_var = np.var(rest, ddof=1)
    pooled = np.sqrt(((len(top) - 1) * top_var + (len(rest) - 1) * rest_var) / (len(top) + len(rest) - 2))
    return float((top.mean() - rest.mean()) / (pooled + 1e-12))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    scores_path = root / "artifacts" / "round8" / "stack_scores.parquet"
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round10"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_parquet(scores_path)
    data = pd.read_parquet(data_path)
    if len(scores) != len(data):
        raise ValueError("Scores and data row counts differ.")

    top_n = 50
    total_n = len(scores)
    top_idx = scores["stack_prob"].nlargest(top_n).index

    missing = [f for f in ["run_number", "pileup", "trigger_ht", "trigger_met", "trigger_singlemu"] if f not in data.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    # Coarse bins to avoid single-event inflation.
    # Use 20-quantile bins (adjust if unique < 20).
    n_bins = min(20, data["run_number"].nunique())
    data = data.copy()
    data["run_bin"] = pd.qcut(data["run_number"], q=n_bins, labels=False, duplicates="drop")

    rows: List[dict] = []
    for factor in FACTORS:
        rows.extend(compute_enrichment(data[factor], top_idx, top_n, total_n, factor))

    enrich_df = pd.DataFrame(rows)
    enrich_df.to_csv(artifacts_dir / "systematics_enrichment_binned.csv", index=False)

    bin_enrich = (
        enrich_df[enrich_df["factor"] == "run_bin"]
        .sort_values("enrichment", ascending=False)
        .head(3)
        .to_dict(orient="records")
    )
    trig_enrich = (
        enrich_df[enrich_df["factor"] != "run_bin"]
        .sort_values("enrichment", ascending=False)
        .head(3)
        .to_dict(orient="records")
    )

    pileup_top = data.loc[top_idx, "pileup"].to_numpy()
    pileup_rest = data.drop(index=top_idx)["pileup"].to_numpy()

    summary = {
        "top_n": top_n,
        "n_events": total_n,
        "run_bin_enrichment_max": bin_enrich,
        "trigger_enrichment_max": trig_enrich,
        "pileup": {
            "top_mean": float(pileup_top.mean()),
            "all_mean": float(data["pileup"].mean()),
            "effect_size_d": cohen_d(pileup_top, pileup_rest),
            "top_median": float(np.median(pileup_top)),
            "all_median": float(np.median(data["pileup"])),
        },
        "n_bins": n_bins,
    }

    (artifacts_dir / "systematics_summary_binned.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Top-{top_n} binned systematics written to {artifacts_dir}")
    print("Max run-bin enrichment:", bin_enrich[:1])
    print("Pileup effect size d:", summary["pileup"]["effect_size_d"])


if __name__ == "__main__":
    main()
