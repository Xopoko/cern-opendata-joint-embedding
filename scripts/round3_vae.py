"""Feedforward VAE anomaly scoring on Higgs sample.

Features: meta + detector + theory + detector-theory deltas/ratios.
Score: per-event negative ELBO (reconstruction MSE + KL). Higher = more anomalous.
Artifacts (~2-3 min on CPU, faster on GPU):
  - artifacts/round3/vae_scores.parquet
  - artifacts/round3/vae_latent_scatter.png
"""

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


META_COLS = [
    "beam_energy",
    "pileup",
    "run_number",
    "trigger_ht",
    "trigger_met",
    "trigger_singlemu",
]

DETECTOR_COLS = [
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
    "n_jets",
]

THEORY_COLS = [
    "gen_jet1_pt",
    "gen_jet1_eta",
    "gen_jet1_phi",
    "gen_jet1_m",
    "gen_met",
    "gen_met_phi",
    "gen_ht",
    "gen_n_lep",
]


def _angle_diff(phi_det: pd.Series, phi_gen: pd.Series) -> pd.Series:
    diff = phi_det - phi_gen
    return (diff + np.pi) % (2 * np.pi) - np.pi


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    deltas = {
        "d_jet1_pt": df["jet1_pt"] - df["gen_jet1_pt"],
        "d_jet1_eta": df["jet1_eta"] - df["gen_jet1_eta"],
        "d_jet1_phi": _angle_diff(df["jet1_phi"], df["gen_jet1_phi"]),
        "d_jet1_m": df["jet1_m"] - df["gen_jet1_m"],
        "d_met": df["met"] - df["gen_met"],
        "d_met_phi": _angle_diff(df["met_phi"], df["gen_met_phi"]),
        "d_ht": df["ht"] - df["gen_ht"],
        "d_n_lep": df["n_lep"] - df["gen_n_lep"],
    }
    ratios = {
        "r_jet1_pt": df["jet1_pt"] / (df["gen_jet1_pt"] + 1e-3),
        "r_met": df["met"] / (df["gen_met"] + 1e-3),
        "r_ht": df["ht"] / (df["gen_ht"] + 1e-3),
    }
    return pd.concat(
        [df[META_COLS], df[DETECTOR_COLS], df[THEORY_COLS], pd.DataFrame(deltas), pd.DataFrame(ratios)],
        axis=1,
    )


class VAE(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, in_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def elbo_loss(x: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    recon_loss = nn.functional.mse_loss(recon, x, reduction="none").sum(dim=1)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return (recon_loss + kl).mean()


def per_sample_score(x: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    recon_loss = nn.functional.mse_loss(recon, x, reduction="none").sum(dim=1)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return recon_loss + kl


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "higgs_sample.parquet"
    artifacts_dir = root / "artifacts" / "round3"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    needed_cols = META_COLS + DETECTOR_COLS + THEORY_COLS + ["label"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    feat_df = build_feature_frame(df)
    feat_df = feat_df.fillna(feat_df.median())
    scaler = StandardScaler()
    X = scaler.fit_transform(feat_df).astype(np.float32)
    y = df["label"].astype(int).to_numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    tensor_x = torch.from_numpy(X)
    dataset = TensorDataset(tensor_x)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = VAE(in_dim=X.shape[1], latent_dim=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch_x)
            loss = elbo_loss(batch_x, recon, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.size(0)
        if (epoch + 1) % 5 == 0:
            avg = total_loss / len(dataset)
            print(f"epoch {epoch+1}/{epochs} loss {avg:.4f}")

    model.eval()
    with torch.no_grad():
        full_x = tensor_x.to(device)
        recon, mu, logvar = model(full_x)
        scores = per_sample_score(full_x, recon, mu, logvar).cpu().numpy()
        latents = mu.cpu().numpy()

    auc = roc_auc_score(y, scores)
    qtiles = np.percentile(scores, [50, 90, 95, 99])

    out_df = pd.DataFrame(latents, columns=[f"z{i+1}" for i in range(latents.shape[1])])
    out_df["vae_score"] = scores
    out_df["label"] = y
    out_df["run_number"] = df["run_number"]

    scores_path = artifacts_dir / "vae_scores.parquet"
    out_df.to_parquet(scores_path, index=False)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        out_df["z1"],
        out_df["z2"],
        c=out_df["vae_score"],
        s=6,
        cmap="magma",
        alpha=0.7,
        linewidths=0,
    )
    plt.colorbar(scatter, label="VAE negative ELBO (higher = more anomalous)")
    plt.xlabel("z1")
    plt.ylabel("z2")
    plt.title("VAE latent space + anomaly score")
    plt.tight_layout()
    plot_path = artifacts_dir / "vae_latent_scatter.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("AUC", auc)
    print("quantiles_50_90_95_99", qtiles.tolist())
    print(f"Saved scores to {scores_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
