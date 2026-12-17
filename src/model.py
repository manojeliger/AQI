"""PyTorch Neural Network architecture for tabular AQI regression."""

from __future__ import annotations

import torch
from torch import nn


class AQINeuralNet(nn.Module):
    """MLP with entity embeddings for categorical location features and numeric inputs."""

    def __init__(
        self,
        num_features: int,
        cat_cardinalities: list[int],
        emb_dims: list[int] | None = None,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if emb_dims is None:
            emb_dims = [min(32, max(4, (card + 1) // 2)) for card in cat_cardinalities]
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        self.num_features = num_features
        self.cat_cardinalities = list(cat_cardinalities)
        self.emb_dims = list(emb_dims)
        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(num_embeddings=card, embedding_dim=dim)
                for card, dim in zip(self.cat_cardinalities, self.emb_dims)
            ]
        )

        in_dim = num_features + sum(self.emb_dims)
        layers: list[nn.Module] = []
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Forward pass returning shape (batch_size,) predicted AQI values."""
        embedded = [
            emb(x_cat[:, idx]) for idx, emb in enumerate(self.embeddings)
        ]
        x = torch.cat([x_num, *embedded], dim=1)
        return self.network(x).squeeze(-1)
