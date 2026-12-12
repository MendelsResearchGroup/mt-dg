"""MT-dG trajectory predictor. Input coordinates come from the frozen frame encoder."""
import torch
from torch import nn


class MomentPredictor(nn.Module):
    def __init__(self, config, source_t):
        super().__init__()
        width = config["width"]
        dropout = config["dropout"]
        self.register_buffer("source_t", source_t.clone())
        self.frame = nn.Sequential(
            nn.Linear(config["latent_dim"] + 1, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.state = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.token = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width + 1, 2 * width), nn.SiLU(),
            nn.Linear(2 * width, width), nn.SiLU(),
        )
        self.key = nn.Linear(width, width)
        self.query = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width + 1, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width), nn.SiLU(),
            nn.Linear(width, 1),
        )

    def summarize_pair(self, frames, temperature):
        """Combine all frames from a folded/extended pair into one vector."""
        frame_t = temperature.expand(*frames.shape[:-1], 1)
        features = self.frame(torch.cat((frames, frame_t), dim=-1))
        variance, mean = torch.var_mean(features, dim=1, unbiased=False)
        summary = self.state(torch.cat((mean, variance.log1p()), dim=-1))
        return self.token(torch.cat((summary, temperature.expand(len(summary), 1)), dim=-1))

    def forward(self, latents, query_t):
        """latents: [sequence, pair, start, frame, coordinate]. query_t: [sequence, target]."""
        pairs = torch.stack([
            self.summarize_pair(pair.flatten(1, 2), temp)
            for pair, temp in zip(latents.unbind(dim=1), self.source_t, strict=True)
        ], dim=1)
        target = query_t.unsqueeze(-1)
        scores = self.query(target) @ self.key(pairs).transpose(1, 2)
        attention = (scores / pairs.shape[-1] ** 0.5).softmax(dim=-1)
        pooled = attention @ pairs
        return self.head(torch.cat((pooled, target), dim=-1)).squeeze(-1)
