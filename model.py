from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .datasets import BRAINLAT, DatasetSpec


def standardize_spectrogram(spectrogram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    spread, mean = torch.std_mean(spectrogram, dim=(-2, -1), unbiased=False)
    normalized = (spectrogram - mean[..., None, None]) / (spread[..., None, None] + 1e-6)
    return normalized, torch.stack((mean, spread), dim=-1)


class SpectrogramAugment(nn.Module):
    def __init__(self, time_fraction: float, frequency_fraction: float, channel_dropout: float):
        super().__init__()
        if any(not 0 <= value < 1 for value in (time_fraction, frequency_fraction, channel_dropout)):
            raise ValueError("Augmentation fractions must be in [0, 1).")
        self.time_fraction = time_fraction
        self.frequency_fraction = frequency_fraction
        self.channel_dropout = channel_dropout

    @staticmethod
    def _retained_bins(batch: int, length: int, fraction: float, device: torch.device) -> torch.Tensor:
        width = int(fraction * length)
        widths = torch.randint(width + 1, (batch, 1), device=device)
        starts = (torch.rand(batch, 1, device=device) * (length - widths + 1)).long()
        bins = torch.arange(length, device=device)
        return (bins < starts) | (bins >= starts + widths)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frequencies, times = x.shape
        frequency = self._retained_bins(batch, frequencies, self.frequency_fraction, x.device)
        time = self._retained_bins(batch, times, self.time_fraction, x.device)
        channel = torch.rand(batch, channels, device=x.device) >= self.channel_dropout
        return x * channel[:, :, None, None] * frequency[:, None, :, None] * time[:, None, None, :]


class FrequencyBranch(nn.Module):
    def __init__(self, d_model: int, hidden: int, kernel_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.input_projection = nn.Linear(d_model, 2 * hidden)
        self.depthwise = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2, groups=hidden)
        self.output_projection = nn.Linear(hidden, d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        batch, depth, frequencies, times = z.shape
        sequence = z.permute(0, 3, 2, 1).reshape(batch * times, frequencies, depth)
        spectral, gate = self.input_projection(self.norm(sequence)).chunk(2, dim=-1)
        spectral = self.depthwise(spectral.transpose(1, 2)).transpose(1, 2)
        residual = self.output_projection(spectral * gate.sigmoid())
        return residual.reshape(batch, times, frequencies, depth).permute(0, 3, 2, 1)


class HypergraphConvolution(nn.Module):
    def __init__(self, graph_dim: int):
        super().__init__()
        self.node_projection = nn.Linear(graph_dim, graph_dim)
        self.edge_gate = nn.Sequential(nn.Linear(graph_dim, graph_dim), nn.GELU(), nn.Linear(graph_dim, 1))
        self.dropout = nn.Dropout(0.1)

    def forward(
        self, nodes: torch.Tensor, incidence: torch.Tensor,
        node_scale: torch.Tensor, edge_scale: torch.Tensor,
    ) -> torch.Tensor:
        projected = self.node_projection(nodes) * node_scale
        edges = torch.bmm(incidence.transpose(1, 2), projected) * edge_scale
        gated_edges = edges * self.edge_gate(edges).sigmoid()
        messages = torch.bmm(incidence, gated_edges) * node_scale
        return nodes + self.dropout(F.gelu(messages))


class ChannelHypergraphBranch(nn.Module):
    def __init__(self, in_channels: int, d_model: int, graph_dim: int, neighbors: int):
        super().__init__()
        self.neighbors = min(neighbors, in_channels) - 1
        self.node_input = nn.Linear(2, graph_dim)
        self.layers = nn.ModuleList(HypergraphConvolution(graph_dim) for _ in range(2))
        self.norm = nn.LayerNorm(graph_dim)
        self.channel_gate = nn.Sequential(nn.Linear(graph_dim, graph_dim), nn.GELU(), nn.Linear(graph_dim, 1))
        self.reinject = nn.Sequential(
            nn.Conv2d(in_channels, d_model, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=d_model),
            nn.GELU(),
        )

    def _dynamic_incidence(self, nodes: torch.Tensor) -> torch.Tensor:
        batch, channels, _ = nodes.shape
        centers = torch.eye(channels, device=nodes.device, dtype=torch.bool).expand(batch, -1, -1)
        with torch.no_grad():
            normalized = F.normalize(nodes.float(), dim=-1)
            similarities = torch.bmm(normalized, normalized.transpose(1, 2))
            similarities.masked_fill_(centers, -torch.inf)
            neighbors = similarities.topk(self.neighbors, dim=-1).indices
            memberships = centers.to(dtype=nodes.dtype).scatter(-1, neighbors, 1.0)
        return memberships.transpose(1, 2)

    def forward(
        self, x: torch.Tensor, descriptors: torch.Tensor, fixed_incidence: torch.Tensor,
    ) -> torch.Tensor:
        nodes = self.node_input(descriptors)
        fixed = fixed_incidence.to(dtype=nodes.dtype).expand(nodes.shape[0], -1, -1)
        incidence = torch.cat((fixed, self._dynamic_incidence(nodes)), dim=-1)
        node_scale = (incidence.sum(dim=2, keepdim=True) + 1e-6).rsqrt()
        edge_scale = (incidence.sum(dim=1).unsqueeze(-1) + 1e-6).reciprocal()
        for layer in self.layers:
            nodes = layer(nodes, incidence, node_scale, edge_scale)
        weights = self.channel_gate(self.norm(nodes)).sigmoid()
        return self.reinject(x * weights.unsqueeze(-1))


class DSREBlock(nn.Module):
    def __init__(
        self, channels: int, d_model: int, spectral_hidden: int, spectral_kernel: int,
        graph_dim: int, neighbors: int,
    ):
        super().__init__()
        self.frequency = FrequencyBranch(d_model, spectral_hidden, spectral_kernel)
        self.channel = ChannelHypergraphBranch(channels, d_model, graph_dim, neighbors)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))

    def forward(
        self, z: torch.Tensor, x: torch.Tensor, descriptors: torch.Tensor, fixed_incidence: torch.Tensor,
    ) -> torch.Tensor:
        spectral = self.frequency(z)
        channel = self.channel(x, descriptors, fixed_incidence)
        return z + self.alpha.tanh() * spectral + self.beta.tanh() * channel


class DualStructureResidualEncoder(nn.Module):
    def __init__(
        self, dataset: DatasetSpec, d_model: int, spectral_hidden: int, spectral_kernel: int,
        graph_dim: int, neighbors: int, num_blocks: int,
    ):
        super().__init__()
        channels = len(dataset.channels)
        channel_index = {name: index for index, name in enumerate(dataset.channels)}
        incidence = torch.zeros(channels, len(dataset.groups))
        for edge, members in enumerate(dataset.groups):
            incidence[[channel_index[name] for name in members], edge] = 1
        self.register_buffer("fixed_incidence", incidence)
        self.stem = nn.Sequential(
            nn.Conv2d(channels, d_model, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.GroupNorm(num_groups=8, num_channels=d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            DSREBlock(channels, d_model, spectral_hidden, spectral_kernel, graph_dim, neighbors)
            for _ in range(num_blocks)
        )

    def forward(self, x: torch.Tensor, descriptors: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        for block in self.blocks:
            z = block(z, x, descriptors, self.fixed_incidence)
        return z


class FusionOutput(NamedTuple):
    logits: torch.Tensor
    global_logits: torch.Tensor
    patient_gate: torch.Tensor
    patient_residual: torch.Tensor
    global_evidence: torch.Tensor
    window_evidence: torch.Tensor


class PatientConditionalWindowFusion(nn.Module):
    def __init__(self, d_model: int, window_ratio: float, dropout: float):
        super().__init__()
        if not 0 < window_ratio <= 1:
            raise ValueError("Window ratio must be in (0, 1].")
        self.window_ratio = window_ratio
        self.global_head = nn.Sequential(
            nn.Linear(3 * d_model, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 3),
        )
        self.patient_head = nn.Sequential(
            nn.Linear(3 * d_model, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 2),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(5 * d_model, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 2),
        )

    def forward(self, z: torch.Tensor) -> FusionOutput:
        over_frequency = z.mean(dim=-2)
        global_evidence = torch.cat((
            over_frequency.mean(dim=-1),
            over_frequency.amax(dim=-1),
            z.mean(dim=-1).amax(dim=-1),
        ), dim=-1)
        times = z.shape[-1]
        width = max(1, round(self.window_ratio * times))
        starts = [round(index * (times - width) / 4) for index in range(5)]
        features = torch.stack([over_frequency[..., start:start + width].mean(-1) for start in starts], dim=1)
        spread, mean = torch.std_mean(features, dim=1, unbiased=False)
        window_evidence = torch.cat((mean, spread), dim=-1)
        global_logits = self.global_head(global_evidence)
        patient_gate = self.patient_head(global_evidence).softmax(dim=-1)[:, 1:2]
        correction = self.residual_head(torch.cat((global_evidence, window_evidence), dim=-1))
        refined = global_logits[:, :2] + patient_gate * correction
        logits = torch.cat((refined, global_logits[:, 2:]), dim=-1)
        return FusionOutput(logits, global_logits, patient_gate, correction, global_evidence, window_evidence)


class FSHGNet(nn.Module):
    def __init__(
        self,
        dataset: DatasetSpec = BRAINLAT,
        *,
        d_model: int = 96,
        spectral_hidden: int = 128,
        spectral_kernel: int = 7,
        graph_dim: int = 32,
        neighbors: int = 8,
        num_blocks: int = 4,
        window_ratio: float = 0.25,
        dropout: float = 0.3,
        augment: SpectrogramAugment | None = None,
        unit_batch_size: int = 1,
        checkpoint_encoder: bool = False,
    ):
        super().__init__()
        if min(d_model, spectral_hidden, spectral_kernel, graph_dim, neighbors, num_blocks, unit_batch_size) < 1:
            raise ValueError("Encoder dimensions, block count and unit batch size must be positive.")
        if d_model % 8 != 0:
            raise ValueError("d_model must be divisible by the eight GroupNorm groups.")
        if spectral_kernel % 2 == 0:
            raise ValueError("Spectral kernel size must be odd to preserve frequency resolution.")
        self.dataset = dataset
        self.unit_batch_size = unit_batch_size
        self.checkpoint_encoder = checkpoint_encoder
        self.augment = augment
        self.encoder = DualStructureResidualEncoder(
            dataset, d_model, spectral_hidden, spectral_kernel, graph_dim, neighbors, num_blocks,
        )
        self.fusion = PatientConditionalWindowFusion(d_model, window_ratio, dropout)

    def _encode_sum(self, spectrograms: torch.Tensor) -> torch.Tensor:
        x, descriptors = standardize_spectrogram(spectrograms)
        if self.training and self.augment is not None:
            x = self.augment(x)
        return self.encoder(x, descriptors).sum(dim=0)

    def _encode_chunk(self, units: torch.Tensor) -> torch.Tensor:
        if self.checkpoint_encoder and self.training and torch.is_grad_enabled():
            return checkpoint(self._encode_sum, units, use_reentrant=False)
        return self._encode_sum(units)

    def encode_subjects(self, spectrograms: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
        if isinstance(spectrograms, torch.Tensor):
            if spectrograms.ndim == 4:
                spectrograms = spectrograms.unsqueeze(1)
            if spectrograms.ndim != 5:
                raise ValueError("Expected [subjects, channels, frequency, time] or [subjects, units, channels, frequency, time].")
        if len(spectrograms) == 0:
            raise ValueError("Expected at least one subject.")
        subjects = []
        grid = spectrograms[0].shape[-2:]
        for units in spectrograms:
            if units.ndim != 4 or units.shape[1] != len(self.dataset.channels):
                raise ValueError("Each subject needs a tensor shaped [units, channels, frequency, time].")
            if not 1 <= units.shape[0] <= self.dataset.max_units:
                raise ValueError(f"{self.dataset.name} requires 1 to {self.dataset.max_units} input units per subject.")
            if min(grid) < 1 or units.shape[-2:] != grid:
                raise ValueError("All subjects in a batch must have the same nonempty frequency and time grid.")
            chunks = iter(units.split(self.unit_batch_size, dim=0))
            total = self._encode_chunk(next(chunks))
            for chunk in chunks:
                total = total + self._encode_chunk(chunk)
            subjects.append(total / units.shape[0])
        return torch.stack(subjects)

    def forward(
        self, spectrograms: torch.Tensor | Sequence[torch.Tensor], return_aux: bool = False,
    ) -> torch.Tensor | FusionOutput:
        result = self.fusion(self.encode_subjects(spectrograms))
        return result if return_aux else result.logits
