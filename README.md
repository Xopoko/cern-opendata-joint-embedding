# CERN Open Data Joint Embedding Demo

A runnable demo that learns a joint latent space from three views of a CERN
Open Data event (meta, detector, theory) and ranks anomalies by density and
cross-view gaps.

## Highlights
- Full CERN Open Data catalog crawler (sitemap + recid search).
- Multi-view encoders with joint embedding and anomaly scoring.
- Example datasets: HIGGS proxy and LHCb JetTagging slice.

## Tech Stack
- Python
- torch, scikit-learn, pandas, pyarrow, uproot

## Run
```bash
pip install -r requirements.txt
python notebooks/joint_embedding_demo.py
```

## Project Layout
- `fetch_cern_opendata.py`: catalog crawler and JSONL writer.
- `notebooks/joint_embedding_demo.py`: training/inference demo.
- `reports/img/`: latest plot from the demo run.

## Data Notes
Large raw datasets are not included. Place your data under `data/` as described
in the scripts and README.

## Status
End-to-end demo ready; extend by adding new views or anomaly metrics.

## License
MIT
