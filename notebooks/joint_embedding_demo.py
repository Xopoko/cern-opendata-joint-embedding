"""
Joint embedding demo for CERN-like events (synthetic by default; real loader supported).

What it does:
- Builds three encoders for meta, detector, and theory features.
- Trains with pairwise InfoNCE + small auxiliary regressions.
- Computes outlier scores via kNN density and detector–theory gap (gap weighted higher by default).
- Projects the latent space to 2D (UMAP if available, else PCA) and saves a plot.

How to run (synthetic):
    python notebooks/joint_embedding_demo.py --epochs 15 --latent-dim 48

How to run (real events, CSV/Parquet with columns):
    python notebooks/joint_embedding_demo.py --data-path events.parquet \\
        --meta-cols beam_energy pileup run_number trigger_ht trigger_met trigger_singlemu \\
        --det-cols jet1_pt jet1_eta jet1_phi jet1_m jet2_pt jet2_eta jet2_phi jet2_m met met_phi ht n_lep n_btag \\
        --theory-cols gen_jet1_pt gen_jet1_eta gen_jet1_phi gen_jet1_m gen_met gen_met_phi gen_ht gen_n_lep

Outputs:
- Prints training/validation losses and top outliers (with kNN/gap contributions).
- Saves a scatter plot to reports/img/joint_embedding_demo.png.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm


# --------------------
# Synthetic dataset
# --------------------


@dataclass
class EventBatch:
    x_meta: torch.Tensor
    x_det: torch.Tensor
    x_theory: torch.Tensor
    jet_count: torch.Tensor
    met: torch.Tensor
    anomaly: torch.Tensor


class SyntheticHEP(Dataset):
    """Toy HEP-like events with correlated meta/det/theory views and injected anomalies."""

    def __init__(self, n_events: int = 6000, seed: int = 0):
        rng = np.random.default_rng(seed)

        # Meta: beam energy, pileup, run bucket, triggers (6 bits)
        run_bucket = rng.integers(0, 4, size=n_events)  # maps loosely to years/runs
        beam_energy = 13.0 + 0.15 * run_bucket + rng.normal(0, 0.05, size=n_events)
        pileup = rng.gamma(shape=2.8, scale=8.0, size=n_events)  # mean ~22
        triggers = rng.binomial(1, p=0.15 + 0.05 * run_bucket[:, None], size=(n_events, 6))
        x_meta = np.column_stack(
            [
                beam_energy / 14.0,  # ~[0.9, 1.0]
                pileup / 60.0,  # normalize for stability
                run_bucket / 4.0,
                triggers,
            ]
        )

        # Detector: 4 jets (pt, eta, phi, mass), MET (mag, phi), HT, lepton counts
        jet_mult = rng.poisson(lam=3.5, size=n_events).clip(0, 6)
        jet_pt = np.abs(rng.normal(loc=90, scale=40, size=(n_events, 4)))  # GeV
        jet_eta = rng.normal(loc=0.0, scale=1.1, size=(n_events, 4))
        jet_phi = rng.uniform(-np.pi, np.pi, size=(n_events, 4))
        jet_mass = np.abs(rng.normal(loc=15, scale=6, size=(n_events, 4)))

        ht = jet_pt.sum(axis=1, keepdims=True)
        met_mag = np.abs(
            rng.normal(loc=40 + 0.4 * ht.squeeze(), scale=25)
        )  # correlated with HT
        met_phi = rng.uniform(-np.pi, np.pi, size=n_events)
        lep_count = rng.poisson(lam=0.8, size=n_events).clip(0, 3)

        # Flatten detector features: 4 jets * 4 + MET(2) + HT + lep_count
        x_det = np.concatenate(
            [
                jet_pt,
                jet_eta,
                jet_phi,
                jet_mass,
                met_mag[:, None],
                met_phi[:, None],
                ht,
                lep_count[:, None],
            ],
            axis=1,
        )

        # Theory: generator-level approximations of the detector features with mild noise
        theory_scale = rng.normal(loc=0.96, scale=0.04, size=(n_events, 1))
        jet_pt_gen = jet_pt * theory_scale * rng.normal(loc=1.0, scale=0.05, size=jet_pt.shape)
        jet_mass_gen = jet_mass * theory_scale * rng.normal(loc=1.0, scale=0.05, size=jet_mass.shape)
        met_gen = met_mag * theory_scale.squeeze() + rng.normal(loc=0, scale=8, size=n_events)
        x_theory = np.concatenate(
            [
                jet_pt_gen,
                jet_eta,  # assume eta/phi largely preserved
                jet_phi,
                jet_mass_gen,
                met_gen[:, None],
                met_phi[:, None],
                ht * theory_scale,
                (lep_count + rng.normal(0, 0.1, size=n_events))[:, None],
            ],
            axis=1,
        )

        # Inject anomalies: exaggerated detector responses and mismatched theory
        n_anom = max(6, n_events // 80)  # ~1–1.5%
        anomaly_idx = rng.choice(n_events, size=n_anom, replace=False)
        jet_pt[anomaly_idx, 0] *= 3.0
        met_mag[anomaly_idx] *= 2.5
        x_det[anomaly_idx, -2] = met_mag[anomaly_idx]  # update MET magnitude
        x_theory[anomaly_idx, :4] *= 0.4  # theory misses the high-pt jet
        x_theory[anomaly_idx, -2] = met_gen[anomaly_idx] * 0.4

        self.x_meta = torch.tensor(x_meta, dtype=torch.float32)
        self.x_det = torch.tensor(x_det, dtype=torch.float32)
        self.x_theory = torch.tensor(x_theory, dtype=torch.float32)
        self.jet_count = torch.tensor(jet_mult, dtype=torch.float32)
        self.met = torch.tensor(met_mag, dtype=torch.float32)
        self.anomaly = torch.zeros(n_events, dtype=torch.bool)
        self.anomaly[anomaly_idx] = True

    def __len__(self) -> int:
        return self.x_meta.shape[0]

    def __getitem__(self, idx: int) -> EventBatch:
        return EventBatch(
            x_meta=self.x_meta[idx],
            x_det=self.x_det[idx],
            x_theory=self.x_theory[idx],
            jet_count=self.jet_count[idx],
            met=self.met[idx],
            anomaly=self.anomaly[idx],
        )


# --------------------
# Real dataset loader
# --------------------

DEFAULT_META_COLS = [
    "beam_energy",
    "pileup",
    "run_number",
    "trigger_ht",
    "trigger_met",
    "trigger_singlemu",
]

DEFAULT_DET_COLS = [
    "jet1_pt",
    "jet1_eta",
    "jet1_phi",
    "jet1_m",
    "jet2_pt",
    "jet2_eta",
    "jet2_phi",
    "jet2_m",
    "met",
    "met_phi",
    "ht",
    "n_lep",
    "n_btag",
]

DEFAULT_THEORY_COLS = [
    "gen_jet1_pt",
    "gen_jet1_eta",
    "gen_jet1_phi",
    "gen_jet1_m",
    "gen_met",
    "gen_met_phi",
    "gen_ht",
    "gen_n_lep",
]


def _standardize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0, keepdims=True)
    sigma = x.std(axis=0, keepdims=True) + 1e-6
    return (x - mu) / sigma, mu, sigma


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _infer_jet_count(df: pd.DataFrame, det_cols, pt_threshold: float = 30.0) -> np.ndarray:
    """Count jets per event using any det_cols that look like jet pT."""
    pt_cols = [c for c in det_cols if "jet" in c.lower() and "pt" in c.lower() and c in df.columns]
    if not pt_cols:
        return np.zeros(len(df), dtype=np.float32)
    vals = df[pt_cols].to_numpy(dtype=np.float32)
    counts = (vals > pt_threshold).sum(axis=1)
    if counts.sum() == 0:
        # Fallback to a data-driven threshold if nothing passes the nominal cut
        fallback = float(np.percentile(vals, 60.0))
        counts = (vals > fallback).sum(axis=1)
    return counts.astype(np.float32)


class RealEventDataset(Dataset):
    """Load pre-featured events from CSV/Parquet into meta/det/theory tensors."""

    def __init__(
        self,
        path: str,
        meta_cols=DEFAULT_META_COLS,
        det_cols=DEFAULT_DET_COLS,
        theory_cols=DEFAULT_THEORY_COLS,
        normalize: bool = True,
    ):
        table_path = Path(path)
        df = _load_table(table_path)
        required = set(meta_cols) | set(det_cols) | set(theory_cols)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {table_path}: {missing}")

        meta = df[meta_cols].to_numpy(dtype=np.float32)
        det = df[det_cols].to_numpy(dtype=np.float32)
        theory = df[theory_cols].to_numpy(dtype=np.float32)

        if normalize:
            meta, self.meta_mu, self.meta_sigma = _standardize(meta)
            det, self.det_mu, self.det_sigma = _standardize(det)
            theory, self.theory_mu, self.theory_sigma = _standardize(theory)
        else:
            self.meta_mu = self.meta_sigma = None
            self.det_mu = self.det_sigma = None
            self.theory_mu = self.theory_sigma = None

        self.x_meta = torch.tensor(meta, dtype=torch.float32)
        self.x_det = torch.tensor(det, dtype=torch.float32)
        self.x_theory = torch.tensor(theory, dtype=torch.float32)
        jet_count = (
            df["n_jets"].to_numpy(dtype=np.float32)
            if "n_jets" in df.columns
            else _infer_jet_count(df, det_cols=det_cols)
        )
        self.jet_count = torch.tensor(jet_count, dtype=torch.float32)
        self.met = torch.tensor(
            df["met"].to_numpy(dtype=np.float32) if "met" in df.columns else np.zeros(len(df), dtype=np.float32)
        )
        self.anomaly = torch.zeros(len(df), dtype=torch.bool)  # unknown labels

    def __len__(self) -> int:
        return self.x_meta.shape[0]

    def __getitem__(self, idx: int) -> EventBatch:
        return EventBatch(
            x_meta=self.x_meta[idx],
            x_det=self.x_det[idx],
            x_theory=self.x_theory[idx],
            jet_count=self.jet_count[idx],
            met=self.met[idx],
            anomaly=self.anomaly[idx],
        )


# --------------------
# Model
# --------------------


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(depth):
            layers += [nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class JointEmbedder(nn.Module):
    def __init__(self, meta_dim: int, det_dim: int, theory_dim: int, latent_dim: int = 32):
        super().__init__()
        self.meta_enc = MLP(meta_dim, latent_dim)
        self.det_enc = MLP(det_dim, latent_dim)
        self.theory_enc = MLP(theory_dim, latent_dim)

        # Small auxiliary heads for stability / physics sanity
        self.jet_head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 1))
        self.met_head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 1))

    def forward(self, batch: EventBatch) -> Dict[str, torch.Tensor]:
        z_m = F.normalize(self.meta_enc(batch.x_meta), dim=-1)
        z_d = F.normalize(self.det_enc(batch.x_det), dim=-1)
        z_t = F.normalize(self.theory_enc(batch.x_theory), dim=-1)

        # Use detector branch for auxiliary heads
        jet_pred = self.jet_head(z_d).squeeze(-1)
        met_pred = self.met_head(z_d).squeeze(-1)

        z_fused = F.normalize((z_m + z_d + z_t) / 3.0, dim=-1)
        return {"z_m": z_m, "z_d": z_d, "z_t": z_t, "z": z_fused, "jet_pred": jet_pred, "met_pred": met_pred}


# --------------------
# Training + losses
# --------------------


def info_nce(pair_a: torch.Tensor, pair_b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    # pair_a, pair_b: [B, D]
    sim = pair_a @ pair_b.T  # [B, B]
    sim = sim / temperature
    labels = torch.arange(sim.size(0), device=sim.device)
    return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2


def train(
    model: JointEmbedder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 3e-4,
    temperature: float = 0.1,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = to_device(batch, device)
            out = model(batch)
            loss = (
                info_nce(out["z_m"], out["z_d"], temperature)
                + info_nce(out["z_m"], out["z_t"], temperature)
                + info_nce(out["z_d"], out["z_t"], temperature)
            )
            # Auxiliary MSE losses (scaled down)
            loss = loss + 0.05 * F.mse_loss(out["jet_pred"], batch.jet_count) + 0.05 * F.mse_loss(
                out["met_pred"], batch.met
            )

            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * batch.x_meta.size(0)

        scheduler.step()
        avg_train = train_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = to_device(batch, device)
                out = model(batch)
                loss = (
                    info_nce(out["z_m"], out["z_d"], temperature)
                    + info_nce(out["z_m"], out["z_t"], temperature)
                    + info_nce(out["z_d"], out["z_t"], temperature)
                )
                loss = loss + 0.05 * F.mse_loss(out["jet_pred"], batch.jet_count) + 0.05 * F.mse_loss(
                    out["met_pred"], batch.met
                )
                val_loss += loss.item() * batch.x_meta.size(0)
        avg_val = val_loss / len(val_loader.dataset)
        print(f"[epoch {epoch:02d}] train={avg_train:.4f}  val={avg_val:.4f}")


def to_device(batch: EventBatch, device: torch.device) -> EventBatch:
    return EventBatch(
        x_meta=batch.x_meta.to(device),
        x_det=batch.x_det.to(device),
        x_theory=batch.x_theory.to(device),
        jet_count=batch.jet_count.to(device),
        met=batch.met.to(device),
        anomaly=batch.anomaly.to(device),
    )


def collate_event_batches(batch_list):
    return EventBatch(
        x_meta=torch.stack([b.x_meta for b in batch_list]),
        x_det=torch.stack([b.x_det for b in batch_list]),
        x_theory=torch.stack([b.x_theory for b in batch_list]),
        jet_count=torch.stack([b.jet_count for b in batch_list]),
        met=torch.stack([b.met for b in batch_list]),
        anomaly=torch.stack([b.anomaly for b in batch_list]),
    )


# --------------------
# Scoring + visualization
# --------------------


def compute_embeddings(model: JointEmbedder, loader: DataLoader, device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    zs, zs_d, zs_t, jet_count, met, anomaly = [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model(batch)
            zs.append(out["z"].cpu().numpy())
            zs_d.append(out["z_d"].cpu().numpy())
            zs_t.append(out["z_t"].cpu().numpy())
            jet_count.append(batch.jet_count.cpu().numpy())
            met.append(batch.met.cpu().numpy())
            anomaly.append(batch.anomaly.cpu().numpy())

    return {
        "z": np.vstack(zs),
        "z_d": np.vstack(zs_d),
        "z_t": np.vstack(zs_t),
        "jet_count": np.concatenate(jet_count),
        "met": np.concatenate(met),
        "anomaly": np.concatenate(anomaly),
    }


def knn_outlier_scores(z: np.ndarray, k: int = 30) -> np.ndarray:
    neigh = NearestNeighbors(n_neighbors=min(k, len(z) - 1), metric="euclidean")
    neigh.fit(z)
    distances, _ = neigh.kneighbors(z)
    # Exclude distance to self (0) if present
    return distances[:, 1:].mean(axis=1)


def project_2d(z: np.ndarray, random_state: int = 0) -> np.ndarray:
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=2, n_neighbors=40, min_dist=0.1, random_state=random_state)
        return reducer.fit_transform(z)
    except Exception:
        # Fallback to PCA if UMAP is unavailable
        return PCA(n_components=2, random_state=random_state).fit_transform(z)


def plot_latent(z2d: np.ndarray, scores: np.ndarray, anomaly: np.ndarray, save_path: Path) -> None:
    import matplotlib.pyplot as plt

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(z2d[:, 0], z2d[:, 1], c=scores, cmap="viridis", s=8, alpha=0.8)
    if anomaly.any():
        plt.scatter(
            z2d[anomaly, 0],
            z2d[anomaly, 1],
            facecolors="none",
            edgecolors="red",
            s=40,
            linewidths=1.2,
            label="Injected anomalies",
        )
        plt.legend(loc="upper right")
    plt.colorbar(sc, label="combined outlier score")
    plt.title("Joint embedding space")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# --------------------
# Main entry
# --------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--data-path", type=str, help="Path to CSV/Parquet with meta/det/theory features.")
    parser.add_argument(
        "--meta-cols",
        nargs="+",
        default=DEFAULT_META_COLS,
        help="Column names for metadata view (used if --data-path is set).",
    )
    parser.add_argument(
        "--det-cols",
        nargs="+",
        default=DEFAULT_DET_COLS,
        help="Column names for detector view (used if --data-path is set).",
    )
    parser.add_argument(
        "--theory-cols",
        nargs="+",
        default=DEFAULT_THEORY_COLS,
        help="Column names for theory view (used if --data-path is set).",
    )
    parser.add_argument("--synthetic-n", type=int, default=6000, help="Synthetic event count (if no data-path).")
    parser.add_argument("--density-weight", type=float, default=0.4, help="Weight for kNN density score.")
    parser.add_argument("--gap-weight", type=float, default=1.2, help="Weight for detector-theory gap score.")
    parser.add_argument("--knn-k", type=int, default=30, help="Neighbors for kNN density score.")
    args = parser.parse_args()

    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.data_path:
        dataset = RealEventDataset(
            args.data_path,
            meta_cols=args.meta_cols,
            det_cols=args.det_cols,
            theory_cols=args.theory_cols,
            normalize=True,
        )
        dataset_label = f"real ({len(dataset)} events from {args.data_path})"
    else:
        dataset = SyntheticHEP(n_events=args.synthetic_n, seed=args.seed)
        dataset_label = f"synthetic ({len(dataset)} events)"

    # 80/20 train/val split
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))

    def make_loader(ds, shuffle):
        return DataLoader(
            ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate_event_batches
        )

    train_loader = make_loader(train_ds, shuffle=True)
    val_loader = make_loader(val_ds, shuffle=False)
    full_loader = make_loader(dataset, shuffle=False)

    model = JointEmbedder(
        meta_dim=dataset.x_meta.shape[1],
        det_dim=dataset.x_det.shape[1],
        theory_dim=dataset.x_theory.shape[1],
        latent_dim=args.latent_dim,
    ).to(device)

    print(
        f"Device: {device} | Dataset: {dataset_label} | Train size: {n_train} | Val size: {n_val} | "
        f"density_w={args.density_weight} gap_w={args.gap_weight}"
    )
    train(model, train_loader, val_loader, device=device, epochs=args.epochs)

    # Embeddings + scores
    emb = compute_embeddings(model, full_loader, device)
    knn_scores = knn_outlier_scores(emb["z"], k=args.knn_k)
    gap_scores = np.linalg.norm(emb["z_d"] - emb["z_t"], axis=1)
    combined = args.density_weight * knn_scores + args.gap_weight * gap_scores

    # Report top outliers
    top_idx = np.argsort(combined)[-10:][::-1]
    print("\nTop-10 outliers (combined | kNN | gap | jet_count | MET | anomaly_flag):")
    for i in top_idx:
        print(
            f"{combined[i]:7.3f} | {knn_scores[i]:7.3f} | {gap_scores[i]:7.3f} | "
            f"jets={emb['jet_count'][i]:.1f} | MET={emb['met'][i]:.1f} | injected={bool(emb['anomaly'][i])}"
        )

    # Visualization
    z2d = project_2d(emb["z"], random_state=args.seed)
    plot_path = Path("reports/img/joint_embedding_demo.png")
    plot_latent(z2d, combined, emb["anomaly"], plot_path)
    print(f"\nSaved latent plot to {plot_path}")


if __name__ == "__main__":
    main()
