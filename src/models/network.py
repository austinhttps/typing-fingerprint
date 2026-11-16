"""Temporal Convolutional Network and Bi-GRU neural biometric embedding model."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TypingFingerprintNet(nn.Module):
    """Deep metric learning architecture for keystroke biometric identity verification.
    
    Combines 1D temporal convolutions (capturing local n-graph flight & hold signatures)
    with a bidirectional GRU (modeling long-range rhythm cadence and inter-word phrasing)
    projected into an L2-normalized 64-dimensional embedding sphere.
    """

    def __init__(self, input_dim: int = 5, embedding_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Temporal 1D Convolutional feature extractors (n-graph receptive fields)
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=48, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(48)

        # Recurrent sequence model (Bidirectional GRU)
        self.gru = nn.GRU(
            input_size=48,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        # Projection head to embedding space
        self.fc1 = nn.Linear(hidden_dim * 2, 96)
        self.fc2 = nn.Linear(96, embedding_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            L2-normalized embeddings of shape (batch_size, embedding_dim)
        """
        # x is (B, L, C) -> transpose to (B, C, L) for Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # Transpose back to (B, L, C) for GRU
        x = x.transpose(1, 2)
        gru_out, _ = self.gru(x)  # (B, L, 2 * hidden_dim)

        # Attention pooling over temporal dimension
        weights = torch.softmax(torch.mean(gru_out, dim=-1, keepdim=True), dim=1)
        pooled = torch.sum(gru_out * weights, dim=1)  # (B, 2 * hidden_dim)

        # Dense projection
        feat = F.relu(self.fc1(pooled))
        feat = self.dropout(feat)
        emb = self.fc2(feat)

        # L2 normalize on unit hypersphere
        return F.normalize(emb, p=2, dim=-1)


class TripletMarginLossCriterion(nn.Module):
    """Cosine Triplet Margin Loss for biometric separation."""

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        # Cosine distance = 1 - cosine_similarity
        pos_dist = 1.0 - F.cosine_similarity(anchor, positive)
        neg_dist = 1.0 - F.cosine_similarity(anchor, negative)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()
