# Task for the Research Group

Goal: build and demonstrate a working anomaly search system on LHC events using a joint latent space that merges three views of each event: (1) metadata (run/trigger/conditions), (2) detector features (jets/leptons/MET/global sums), (3) theoretical/MC features (generator-level or simulator expectations). The system must:

- train a shared latent model on GPU;
- output an embedding, density estimate, and detector-theory mismatch metric per event;
- rank events by a combined score and visualize the latent space structure (2D projection) with outliers highlighted;
- operate on real CERN Open Data (ROOT/ntuple to tabular format) with enough volume for meaningful evaluation;
- save results in analysis-friendly formats (tables with scores/embeddings, plots).

Success criteria: a reproducible run on a real event sample, on GPU, that produces:

1) a trained model with reasonable validation metrics and stable losses,
2) a table of events with embeddings and scores (density, detector-theory gap, combined),
3) a top-N list of anomalies,
4) a 2D map of the latent space with outliers highlighted,
5) a brief report interpreting the outliers (separating reconstruction/calibration artifacts from potentially interesting events).
