# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, List, Optional, Tuple, Any
import json

import torch


class DimensionalityReducer:
    def __init__(self, method: str = "pca", target_dim: int = 3):
        self.method = method
        self.target_dim = target_dim
        self.mean = None
        self.components = None
        self.explained_variance = None
        self._fitted = False

    def fit(self, X: torch.Tensor):
        if self.method == "pca":
            return self._fit_pca(X)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _fit_pca(self, X: torch.Tensor):
        if X.dim() != 2:
            raise ValueError(f"Expected 2D tensor, got {X.dim()}D")

        n_samples = X.shape[0]
        if n_samples < 2:
            raise ValueError(f"Need at least 2 samples for PCA, got {n_samples}")

        self.mean = X.mean(dim=0)
        X_centered = X - self.mean

        U, S, V = torch.svd(X_centered)

        self.components = V[:, :self.target_dim]
        self.explained_variance = (S ** 2) / (n_samples - 1)
        self._fitted = True

        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        if not self._fitted:
            raise ValueError("Reducer not fitted. Call fit() first.")

        if self.method == "pca":
            return self._transform_pca(X)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _transform_pca(self, X: torch.Tensor) -> torch.Tensor:
        X_centered = X - self.mean
        return X_centered @ self.components

    def fit_transform(self, X: torch.Tensor) -> torch.Tensor:
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X_reduced: torch.Tensor) -> torch.Tensor:
        if not self._fitted:
            raise ValueError("Reducer not fitted. Call fit() first.")

        if self.method == "pca":
            return X_reduced @ self.components.T + self.mean
        else:
            raise ValueError(f"Unknown method: {self.method}")


def reduce_sampler_records(
    records: List[Dict[str, Any]],
    method: str = "pca"
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    all_positions = []
    for record in records:
        positions = torch.tensor(record["positions"])
        all_positions.append(positions)

    all_positions = torch.cat(all_positions, dim=0)

    if all_positions.shape[1] == 3:
        reduced_records = []
        for record in records:
            reduced_record = record.copy()
            reduced_record["positions_3d"] = record["positions"]
            reduced_records.append(reduced_record)

        metadata = {
            "method": "none",
            "original_dim": 3,
            "target_dim": 3,
        }
        return reduced_records, metadata

    reducer = DimensionalityReducer(method=method, target_dim=3)

    try:
        reducer.fit(all_positions)
    except ValueError as e:
        reduced_records = []
        for record in records:
            positions = torch.tensor(record["positions"])
            if positions.shape[1] < 3:
                padding = torch.zeros(positions.shape[0], 3 - positions.shape[1])
                positions_3d = torch.cat([positions, padding], dim=1)
            else:
                positions_3d = positions[:, :3]

            reduced_record = record.copy()
            reduced_record["positions_3d"] = positions_3d.numpy().tolist()
            reduced_records.append(reduced_record)

        metadata = {
            "method": "padding",
            "original_dim": all_positions.shape[1],
            "target_dim": 3,
        }
        return reduced_records, metadata

    reduced_records = []
    for record in records:
        positions = torch.tensor(record["positions"])
        positions_3d = reducer.transform(positions)

        reduced_record = record.copy()
        reduced_record["positions_3d"] = positions_3d.numpy().tolist()
        reduced_records.append(reduced_record)

    metadata = {
        "method": method,
        "original_dim": all_positions.shape[1],
        "target_dim": 3,
        "explained_variance": reducer.explained_variance[:3].numpy().tolist() if reducer.explained_variance is not None else None,
    }

    return reduced_records, metadata


def generate_target_distribution_grid(
    log_prob_fn,
    bounds: Tuple[float, float] = (-5.0, 5.0),
    grid_size: int = 30,
    dim: int = 3
) -> Dict[str, Any]:
    if dim == 2:
        x = torch.linspace(bounds[0], bounds[1], grid_size)
        y = torch.linspace(bounds[0], bounds[1], grid_size)
        X, Y = torch.meshgrid(x, y, indexing='ij')

        positions = torch.stack([X.flatten(), Y.flatten()], dim=-1)
        log_probs = log_prob_fn(positions)
        probs = log_probs.exp()

        Z = probs.reshape(grid_size, grid_size)

        return {
            "type": "2d",
            "x": x.numpy().tolist(),
            "y": y.numpy().tolist(),
            "z": Z.numpy().tolist(),
            "bounds": bounds,
            "grid_size": grid_size,
        }

    elif dim == 3:
        x = torch.linspace(bounds[0], bounds[1], grid_size)
        y = torch.linspace(bounds[0], bounds[1], grid_size)
        z = torch.linspace(bounds[0], bounds[1], grid_size)
        X, Y, Z = torch.meshgrid(x, y, z, indexing='ij')

        positions = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)

        try:
            log_probs = log_prob_fn(positions)
            probs = log_probs.exp()
        except:
            probs = torch.ones(positions.shape[0])

        max_prob = probs.max()
        if max_prob > 0:
            probs = probs / max_prob

        threshold = 0.1
        mask = probs > threshold

        return {
            "type": "3d",
            "positions": positions[mask].numpy().tolist(),
            "values": probs[mask].numpy().tolist(),
            "bounds": bounds,
            "grid_size": grid_size,
            "threshold": threshold,
        }

    else:
        raise ValueError(f"Unsupported dimension: {dim}")
