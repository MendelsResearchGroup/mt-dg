"""Mean-and-variance trajectory encoder with temperature-conditioned attention."""
import torch
from torch import nn


class MomentPredictor(nn.Module):
    def __init__(self, config, source_t):
        super().__init__()
        width = int(config['width'])
        dropout = float(config['dropout'])
        dim = int(config.get('latent_dim', 8))
        self.padding = int(config.get('summary_dim', 0))
        self.register_buffer('source_t', source_t.detach().clone())
        self.frame = nn.Sequential(nn.Linear(dim + 1, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU())
        # Reproduce the archived seed stream and initialization for exact refits.
        # These temporary layers are never registered or used for prediction.
        hidden = max(8, width // 2)
        nn.Linear(width, hidden)
        last = nn.Linear(hidden, 2)
        nn.init.normal_(last.weight, std=.02)
        initial = nn.Linear(2 * width + 1, width)
        self.state = nn.Sequential(initial, nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.token = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * width + 2 + self.padding, 2 * width),
                                   nn.SiLU(), nn.Linear(2 * width, width), nn.SiLU())
        self.key = nn.Linear(width, width)
        self.query = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width + 1, 2 * width), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        layer = nn.Linear(2 * width, width)
        with torch.no_grad():
            layer.weight.copy_(initial.weight[:, :-1])
            layer.bias.copy_(initial.bias + initial.weight[:, -1])
        self.state[0] = layer
        self.token[1] = nn.Linear(width + 1 + self.padding, 2 * width)

    def forward(self, latents, query_t, **unused):
        """latents has axes (sequence, source temperature, start, frame, AE coordinate)."""
        tokens = []
        for index, temp in enumerate(self.source_t):
            frames = latents[:, index].flatten(1, 2)
            features = self.frame(torch.cat((frames, temp.expand(*frames.shape[:-1], 1)), dim=-1))
            variance, mean = torch.var_mean(features, dim=-2, unbiased=False)
            encoded = self.state(torch.cat((mean, variance.log1p()), dim=-1))
            token = torch.cat((encoded, temp.expand(len(mean), 1),
                               mean.new_zeros(len(mean), self.padding)), dim=-1)
            tokens.append(self.token(token))
        tokens = torch.stack(tokens, dim=1)
        score = torch.einsum('nqh,nth->nqt', self.query(query_t[:, :, None]),
                             self.key(tokens)) / self.key.out_features ** .5
        combined = torch.einsum('nqt,nth->nqh', score.softmax(dim=-1), tokens)
        return self.head(torch.cat((combined, query_t[:, :, None]), dim=-1)).squeeze(-1)
