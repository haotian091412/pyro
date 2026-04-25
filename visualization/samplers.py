# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any, Dict, List, Optional

import torch
import pyro
import pyro.distributions as pyro_dist


class ParticleRecord:
    def __init__(
        self,
        iteration: int,
        positions: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        accepted: Optional[torch.Tensor] = None,
        resampled: bool = False,
    ):
        self.iteration = iteration
        self.positions = positions
        self.weights = weights if weights is not None else torch.ones(positions.shape[0])
        self.accepted = accepted
        self.resampled = resampled

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "positions": self.positions.detach().cpu().numpy().tolist(),
            "positions_3d": self.positions.detach().cpu().numpy().tolist(),
            "weights": self.weights.detach().cpu().numpy().tolist(),
            "accepted": self.accepted.detach().cpu().numpy().tolist() if self.accepted is not None else None,
            "resampled": self.resampled,
        }


class GaussianMixture3D:
    def __init__(self, num_components: int = 3):
        self.dim = 3
        self.num_components = num_components
        
        self.means = torch.tensor([
            [-4.0, -4.0, 0.0],
            [4.0, -4.0, 2.0],
            [0.0, 4.0, -1.0],
        ])[:num_components]
        
        self.covs = torch.eye(3).unsqueeze(0).repeat(num_components, 1, 1) * 1.5
        self.weights = torch.ones(num_components) / num_components

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_probs = []
        for i in range(self.num_components):
            mvn = torch.distributions.MultivariateNormal(
                self.means[i], self.covs[i]
            )
            log_prob = mvn.log_prob(x) + torch.log(self.weights[i])
            log_probs.append(log_prob)

        log_probs = torch.stack(log_probs, dim=-1)
        return torch.logsumexp(log_probs, dim=-1)

    def sample(self, num_samples: int) -> torch.Tensor:
        components = torch.multinomial(self.weights, num_samples, replacement=True)
        samples = []
        for c in components:
            mvn = torch.distributions.MultivariateNormal(
                self.means[c], self.covs[c]
            )
            samples.append(mvn.sample())
        return torch.stack(samples)


class MetropolisHastingsSampler:
    def __init__(
        self,
        log_prob_fn,
        num_particles: int = 50,
        num_iterations: int = 100,
        proposal_scale: float = 1.0,
    ):
        self.log_prob_fn = log_prob_fn
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.proposal_scale = proposal_scale
        self.records: List[ParticleRecord] = []

    def run(self):
        self.records = []
        
        positions = torch.randn(self.num_particles, 3) * 2.0
        
        log_prob = self.log_prob_fn(positions)
        
        record = ParticleRecord(
            iteration=0,
            positions=positions.clone(),
            weights=torch.ones(self.num_particles),
            accepted=torch.ones(self.num_particles, dtype=torch.bool),
        )
        self.records.append(record)
        
        for t in range(1, self.num_iterations + 1):
            proposal = positions + torch.randn_like(positions) * self.proposal_scale
            
            proposal_log_prob = self.log_prob_fn(proposal)
            
            log_alpha = proposal_log_prob - log_prob
            
            u = torch.rand(self.num_particles)
            accepted = torch.log(u) < log_alpha
            
            new_positions = positions.clone()
            new_log_prob = log_prob.clone()
            
            mask = accepted.unsqueeze(-1)
            new_positions = torch.where(mask, proposal, positions)
            new_log_prob = torch.where(accepted, proposal_log_prob, log_prob)
            
            positions = new_positions
            log_prob = new_log_prob
            
            record = ParticleRecord(
                iteration=t,
                positions=positions.clone(),
                weights=torch.ones(self.num_particles),
                accepted=accepted.clone(),
            )
            self.records.append(record)
        
        return positions

    def get_all_positions(self) -> torch.Tensor:
        if not self.records:
            return torch.tensor([])
        
        all_positions = []
        for record in self.records:
            all_positions.append(record.positions)
        
        return torch.cat(all_positions, dim=0)


class SimpleSMC3D:
    def __init__(
        self,
        log_prob_fn,
        num_particles: int = 100,
        num_timesteps: int = 50,
        ess_threshold: float = 0.5,
    ):
        self.log_prob_fn = log_prob_fn
        self.num_particles = num_particles
        self.num_timesteps = num_timesteps
        self.ess_threshold = ess_threshold
        self.records: List[ParticleRecord] = []

    def run(self):
        self.records = []
        
        positions = torch.randn(self.num_particles, 3) * 3.0
        
        log_weights = torch.zeros(self.num_particles)
        
        record = ParticleRecord(
            iteration=0,
            positions=positions.clone(),
            weights=log_weights.exp(),
        )
        self.records.append(record)
        
        for t in range(1, self.num_timesteps + 1):
            positions = positions + torch.randn_like(positions) * 0.8
            
            target_log_prob = self.log_prob_fn(positions)
            log_weights = log_weights + target_log_prob * 0.1
            
            log_weights = log_weights - log_weights.max()
            weights = log_weights.exp()
            weights = weights / weights.sum()
            
            logp = log_weights - torch.logsumexp(log_weights, dim=-1)
            probs = logp.exp()
            ess = 1.0 / (probs ** 2).sum()
            
            resampled = False
            if ess < self.ess_threshold * self.num_particles:
                indices = torch.multinomial(weights, self.num_particles, replacement=True)
                positions = positions[indices]
                log_weights = torch.zeros(self.num_particles)
                weights = torch.ones(self.num_particles) / self.num_particles
                resampled = True
            
            record = ParticleRecord(
                iteration=t,
                positions=positions.clone(),
                weights=weights.clone(),
                resampled=resampled,
            )
            self.records.append(record)
        
        return positions

    def get_all_positions(self) -> torch.Tensor:
        if not self.records:
            return torch.tensor([])
        
        all_positions = []
        for record in self.records:
            all_positions.append(record.positions)
        
        return torch.cat(all_positions, dim=0)


class DoubleWell3D:
    def __init__(self):
        self.dim = 3

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0]
        x2 = x[..., 1]
        x3 = x[..., 2]
        
        energy = 0.2 * (x1 ** 2 - 4) ** 2 + 0.5 * x2 ** 2 + 0.3 * x3 ** 2
        
        return -energy

    def sample(self, num_samples: int) -> torch.Tensor:
        samples = []
        for _ in range(num_samples):
            if torch.rand(1) < 0.5:
                x1 = torch.randn(1) * 0.5 + 2.0
            else:
                x1 = torch.randn(1) * 0.5 - 2.0
            x2 = torch.randn(1) * 0.8
            x3 = torch.randn(1) * 0.8
            samples.append(torch.cat([x1, x2, x3]))
        return torch.stack(samples)
