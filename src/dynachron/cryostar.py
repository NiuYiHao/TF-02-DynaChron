"""CryoSTAR's atom VAE, fixed-pose NP5 projector and per-template fitting.

Adapted from CryoSTAR, Copyright 2023 Bytedance Inc., Apache License 2.0.
See LICENSE-CryoSTAR and notebooks/02_run_analysis.ipynb for upstream file hashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import Tensor, nn

from .matching import WINDOW

if TYPE_CHECKING:
    from .matching import Array


@dataclass(frozen=True)
class RefinementSettings:
    """Fixed-pose optimization parameters shared by every template group."""

    steps: int
    batch: int
    lr: float
    seed: int

    def __post_init__(self) -> None:
        if min(self.steps, self.batch) < 1 or not np.isfinite(self.lr) or self.lr <= 0:
            msg = "Expected positive update count, batch size and finite learning rate"
            raise ValueError(msg)


def _layers(widths: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for left, right in pairwise(widths):
        layers.extend((nn.Linear(left, right), nn.ReLU(inplace=True)))
    return nn.Sequential(*layers)


class AtomVAE(nn.Module):
    """Archive MLP dimensions, initialization order and unrotated C-alpha displacements."""

    def __init__(self, atoms: int) -> None:
        super().__init__()
        self.encoder = _layers((4096, 512, 256, 128, 64, 32))
        self.mean = nn.Linear(32, 8)
        self.logvar = nn.Linear(32, 8)
        self.decoder = _layers((8, 32, 64, 128, 256, 512))
        self.output = nn.Linear(512, atoms * 3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self, images: Tensor, reference: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.encoder(images.flatten(1))
        mean, logvar = self.mean(hidden), self.logvar(hidden)
        z = (
            mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
            if self.training
            else mean
        )
        offset = self.output(self.decoder(z)).reshape(len(images), -1, 3)
        return offset + reference, mean, logvar


class NP5Projector(nn.Module):
    """Differentiable version of the matched NumPy projection."""

    near: Tensor
    far: Tensor
    window: Tensor

    def __init__(self, pixel_a: float) -> None:
        super().__init__()
        self.pixel_a = pixel_a
        eye = np.eye(64)
        blur = gaussian_filter1d(eye, 1.0, axis=0, mode="reflect")
        for name, sigma in (("near", 1.2), ("far", 8.0)):
            filt = gaussian_filter1d(eye, sigma, axis=0, mode="reflect") @ blur
            self.register_buffer(name, torch.tensor(filt, dtype=torch.float32))
        self.register_buffer("window", torch.tensor(WINDOW, dtype=torch.float32))

    def forward(self, xyz: Tensor, rotations: Tensor, shifts: Tensor) -> Tensor:
        xy = (
            (xyz @ rotations.transpose(1, 2))[:, :, :2] / self.pixel_a
            + shifts[:, None, :]
            + 31.5
        )
        base = torch.floor(xy).long()
        fx, fy = (xy - base).unbind(-1)
        raster = xyz.new_zeros((len(xy), 64 * 64))
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            ix, iy = base[..., 0] + dx, base[..., 1] + dy
            inside = (ix >= 0) & (ix < 64) & (iy >= 0) & (iy < 64)
            weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            index = iy.clamp(0, 63) * 64 + ix.clamp(0, 63)
            raster = raster.scatter_add(1, index, weight * inside)
        raster = raster.reshape(-1, 64, 64)
        filtered = (
            self.near @ raster @ self.near.T - self.far @ raster @ self.far.T
        ) * self.window
        centered = filtered - filtered.mean(dim=(1, 2), keepdim=True)
        norm = torch.linalg.vector_norm(centered, dim=(1, 2), keepdim=True)
        return cast("Tensor", centered / (norm + 1e-12))


def geometry_terms(
    ref: Array, chains: Array, numbers: Array, device: torch.device
) -> tuple[Tensor, ...]:
    i, j = np.triu_indices(len(ref), 1)
    same_chain = chains[i] == chains[j]
    bond = same_chain & (np.abs(numbers[i] - numbers[j]) == 1)
    distance = np.linalg.norm(ref[i] - ref[j], axis=1)
    near = same_chain & ~bond & (distance <= 12.0)
    clash = ~bond & (distance >= 4.0) & (distance <= 10.0)

    def pairs(mask: Array) -> Tensor:
        return torch.as_tensor(
            np.stack((i[mask], j[mask])), device=device, dtype=torch.long
        )

    return (
        pairs(bond),
        torch.as_tensor(distance[bond], device=device, dtype=torch.float32),
        pairs(near),
        torch.as_tensor(distance[near], device=device, dtype=torch.float32),
        pairs(clash),
    )


def geometry_loss(xyz: Tensor, edges: tuple[Tensor, ...]) -> Tensor:
    bond, d_bond, near, d_near, clash = edges

    def dists(pair: Tensor) -> Tensor:
        return cast(
            "Tensor",
            torch.linalg.vector_norm(xyz[:, pair[0]] - xyz[:, pair[1]], dim=-1),
        )

    loss = xyz.new_zeros(())
    if bond.shape[1]:
        loss = loss + (dists(bond) - d_bond).square().mean()
    if near.shape[1]:
        errors = (dists(near) - d_near).square()
        variation = errors.detach().var(dim=0, unbiased=False)
        keep = variation < torch.quantile(variation, 0.8)
        loss = loss + (errors[:, keep] if keep.any() else errors).mean()
    if clash.shape[1]:
        distances = dists(clash)
        close = distances[distances < 4.0]
        if close.numel():
            loss = loss + (4.0 - close).square().mean()
    return loss


def fit_group(
    images: Array,
    rotations: Array,
    shifts: Array,
    reference: Array,
    baseline: Array,
    chains: Array,
    numbers: Array,
    projector: NP5Projector,
    settings: RefinementSettings,
) -> tuple[Array, Array, Array]:
    """Return final molecular coordinates and initial/final image CC at fixed poses."""
    device = projector.window.device
    torch.manual_seed(settings.seed)
    obs, rot, shift, ref = (
        torch.as_tensor(a, dtype=torch.float32, device=device)
        for a in (images, rotations, shifts, reference)
    )
    vae = AtomVAE(len(ref)).to(device)
    edges = geometry_terms(reference, chains, numbers, device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=settings.lr)

    @torch.no_grad()
    def evaluate() -> tuple[Array, Array]:
        vae.eval()
        coords, scores = [], []
        for start in range(0, len(obs), settings.batch):
            rows = slice(start, start + settings.batch)
            xyz, _, _ = vae(obs[rows], ref)
            pred = projector(xyz, rot[rows], shift[rows])
            coords.append(xyz.cpu().numpy())
            scores.append((pred * obs[rows]).sum((1, 2)).cpu().numpy())
        return np.concatenate(coords), np.concatenate(scores)

    initial, cc0 = evaluate()
    np.testing.assert_array_equal(
        initial, np.broadcast_to(reference.astype(np.float32), initial.shape)
    )
    np.testing.assert_allclose(cc0, baseline, rtol=0, atol=1e-5)
    vae.train()
    for step in range(settings.steps):
        rows = torch.randperm(len(obs), device=device)[: settings.batch]
        batch = obs[rows]
        xyz, mean, logvar = vae(batch, ref)
        pred = cast("Tensor", projector(xyz, rot[rows], shift[rows])).flatten(1)
        target = batch.flatten(1)
        correlation = (
            -(
                (pred * target).sum(1) / (target.std(1) + 1e-5) / (pred.std(1) + 1e-5)
            ).mean()
            / target.shape[1]
        )
        kl = torch.clamp(
            -0.5 * (1 + logvar - mean.square() - logvar.exp()), min=3.0
        ).mean()
        loss = (
            correlation
            + geometry_loss(xyz, edges)
            + 0.5 * min(step / 10_000, 1.0) * kl / target.shape[1]
        )
        if not torch.isfinite(loss).item():
            msg = f"Nonfinite training loss at update {step + 1}"
            raise FloatingPointError(msg)
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        if step == 0:
            grad = vae.output.weight.grad
            if grad is None or not torch.isfinite(grad).all().item():
                msg = "Check connectivity of the coordinate decoder and projection loss"
                raise FloatingPointError(msg)
        optimizer.step()
    final, cc1 = evaluate()
    return final, cc0, cc1
