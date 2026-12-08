"""Current-frame autoencoder used before trajectory attention.

Prepared descriptors → encoder → latent vector → decoder → reconstruction.
The structural representation has 104 inputs: 28 distances, 68 circular (sin/cos)
torsion features, and 8 bend angles. Energy-aware runs append potential energy;
feature ablations select a subset. This AE reconstructs a frame, not motion.

Circular conversion and training-derived standardization happen outside this
model. Inputs and reconstructions are in that standardized representation.
"""
from torch import nn
from torch import Tensor


class FrameAutoencoder(nn.Module):
    """Compress each frame independently; leading batch dimensions are preserved."""

    def __init__(self, features: int, latent_dim: int = 8):
        super().__init__()
        # Compress: descriptors → 256 → 128 → latent_dim.
        self.encoder = nn.Sequential(
            nn.Linear(features, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )
        # Reconstruct: latent_dim → 128 → 256 → descriptors.
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, features),
        )

    def encode(self, frames: Tensor) -> Tensor:
        """Return the latent vectors supplied to the DeltaG model after AE fitting."""
        return self.encoder(frames)

    def decode(self, latents: Tensor) -> Tensor:
        """Reconstruct standardized descriptors from latent vectors."""
        return self.decoder(latents)

    def forward(self, frames: Tensor) -> Tensor:
        """Reconstruct the input frames; used to train the AE."""
        latents = self.encode(frames)
        return self.decode(latents)
