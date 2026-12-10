from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class GRUSessionScorer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[2] != self.input_dim:
            raise ValueError("features must have shape [batch, steps, input_dim]")
        if lengths.ndim != 1 or lengths.shape[0] != features.shape[0]:
            raise ValueError("sequence lengths must have shape [batch]")
        if torch.any(lengths <= 0) or torch.any(lengths > features.shape[1]):
            raise ValueError("sequence lengths must be within padded step bounds")
        packed = pack_padded_sequence(
            features,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return self.output(hidden[-1]).squeeze(-1)
