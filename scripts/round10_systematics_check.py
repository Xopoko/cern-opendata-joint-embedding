"""Systematics check for top-N stacker anomalies.

Outputs:
- artifacts/round10/systematics_enrichment.csv
- artifacts/round10/systematics_summary.json

Measures enrichment of top-N anomalies across run_number and trigger flags,
plus pileup shift effect size. Runtime: <1s on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


FACTORS: List[str] = ["run_number", "trigger_ht", "trigger_met", "trigger_singlemu"]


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

    missing = [f for f in FACTORS + ["pileup"] if f not in data.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    rows: List[dict] = []
    for factor in FACTORS:
        rows.extend(compute_enrichment(data[factor], top_idx, top_n, total_n, factor))

    enrich_df = pd.DataFrame(rows)
    enrich_df.to_csv(artifacts_dir / "systematics_enrichment.csv", index=False)

    run_enrich = enrich_df[enrich_df["factor"] == "run_number"].sort_values("enrichment", ascending=False)
    trig_enrich = enrich_df[enrich_df["factor"] != "run_number"].sort_values("enrichment", ascending=False)

    pileup_top = data.loc[top_idx, "pileup"].to_numpy()
    pileup_rest = data.drop(index=top_idx)["pileup"].to_numpy()

    summary = {
        "top_n": top_n,
        "n_events": total_n,
        "run_enrichment_max": run_enrich.head(3).to_dict(orient="records"),
        "trigger_enrichment_max": trig_enrich.head(3).to_dict(orient="records"),
        "pileup": {
            "top_mean": float(pileup_top.mean()),
            "all_mean": float(data["pileup"].mean()),
            "effect_size_d": cohen_d(pileup_top, pileup_rest),
            "top_median": float(np.median(pileup_top)),
            "all_median": float(np.median(data["pileup"])),
        },
    }

    (artifacts_dir / "systematics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Top-{top_n} systematics written to {artifacts_dir}")
    print("Max run enrichment:", run_enrich.head(1).to_dict(orient="records"))
    print("Max trigger enrichment:", trig_enrich.head(1).to_dict(orient="records"))
    print("Pileup effect size d:", summary["pileup"]["effect_size_d"])


if __name__ == "__main__":
    main()
