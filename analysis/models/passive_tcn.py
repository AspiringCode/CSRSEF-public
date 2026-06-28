"""
File: passive_tcn.py
Last edited: 2026-03-26
Description: Temporal convolutional passive regressor for session-window sequences
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.act(out)
        out = self.dropout(out)
        if mask is not None:
            out = out * mask
        out = self.conv2(out)
        out = self.act(out)
        out = self.dropout(out)
        if mask is not None:
            out = out * mask
        return out + residual


class PassiveTCN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_channels: int = 64,
        num_blocks: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_proj = nn.Conv1d(input_size, hidden_channels, kernel_size=1)
        dilations = [2**idx for idx in range(num_blocks)]
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden_channels, kernel_size, dilation, dropout) for dilation in dilations]
        )
        self.head = nn.Linear(hidden_channels, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input with shape (batch, time, features), got {tuple(x.shape)}")

        x = x.transpose(1, 2)
        mask = None
        if lengths is not None:
            max_len = x.shape[-1]
            time_idx = torch.arange(max_len, device=x.device).unsqueeze(0)
            valid = (time_idx < lengths.unsqueeze(1)).unsqueeze(1).to(x.dtype)
            mask = valid

        out = self.input_proj(x)
        if mask is not None:
            out = out * mask

        for block in self.blocks:
            out = block(out, mask=mask)

        if mask is None:
            pooled = out.mean(dim=-1)
        else:
            denom = mask.sum(dim=-1).clamp(min=1.0)
            pooled = (out * mask).sum(dim=-1) / denom

        return self.head(pooled).squeeze(-1)
