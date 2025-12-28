# Task for the Team

Goal: perform follow-up analysis of detected anomalies using the existing search system and prepare verifiable conclusions about the nature of outliers.

Deliverables (what must be produced):

1) Top-N anomalies with interpretation: for each event, list key features or detector-theory gaps, a hypothesis of "reconstruction/calibration artifact" vs "potentially interesting", and links to raw values.
2) Robustness: repeated runs or subsamples (k-fold or bootstraps) and stress tests (trigger shuffling, feature masking), with a report on how the top-N ranking changes.
3) Systematics: check biases by run/trigger/pileup; identify correlations of anomalies with technical tags; record whether outliers concentrate in specific intervals.
4) Visualization: 2D/3D maps highlighting top anomalies, distributions of key features for top vs background, and feature-importance charts.
5) Artifacts and reproducibility: updated top-anomaly table, report with conclusions and checksums, and scripts to run stress tests.

Acceptance criteria:

- A report with interpretation of top-N and clear "artifact/candidate" labels, supported by plots and numbers.
- A robustness/systematics protocol (test results, what changes and by how much).
- All artifacts (tables, plots, reports) are reproducible via instructions on 1-2 GPUs.

## Notes
- The files `data/cern_opendata_raw.jsonl` and `data/cern_opendata_slim.jsonl` contain raw and slimmed data, respectively, which can be used for analysis and for loading CERN Open Data for particle physics experiments.
