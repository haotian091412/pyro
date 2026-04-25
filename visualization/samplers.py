# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.distributions as dist
import pyro
import pyro.distributions as pyro_dist
from pyro.infer import MCMC, NUTS, HMC, SMCFilter
from pyro.infer.mcmc.mcmc_kernel import MCMCKernel


class ParticleRecord:
    def __init__(
        self,
        iteration: int,
        positions: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        accepted: Optional[torch.Tensor] = None,
        resampled: bool = False,
        resample_indices: Optional[torch.Tensor] = None,
    ):
        self.iteration = iteration
        self.positions = positions
        self.weights = weights if weights is not None else torch.ones(positions.shape[0])
        self.accepted = accepted
        self.resampled = resampled
        self.resample_indices = resample_indices

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "positions": self.positions.detach().cpu().numpy().tolist(),
            "weights": self.weights.detach().cpu().numpy().tolist(),
            "accepted": self.accepted.detach().cpu().numpy().tolist() if self.accepted is not None else None,
            "resampled": self.resampled,
            "resample_indices": self.resample_indices.detach().cpu().numpy().tolist() if self.resample_indices is not None else None,
        }


class MCMCSampler:
    def __init__(
        self,
        model: Callable,
        kernel: Optional[MCMCKernel] = None,
        num_samples: int = 500,
        warmup_steps: int = 200,
        num_chains: int = 1,
    ):
        self.model = model
        self.kernel = kernel if kernel is not None else NUTS(model)
        self.num_samples = num_samples
        self.warmup_steps = warmup_steps
        self.num_chains = num_chains
        self.records: List[ParticleRecord] = []
        self._current_iter = 0

    def _create_hook(self):
        def hook(kernel, params, stage, i):
            if stage.startswith("Warmup"):
                iter_idx = i
            else:
                iter_idx = self.warmup_steps + i

            positions = []
            for name, value in params.items():
                flat = value.reshape(-1).detach()
                positions.append(flat)
            positions = torch.cat(positions).unsqueeze(0)

            accepted = None
            if hasattr(kernel, "_accept_cnt"):
                if hasattr(kernel, "_t"):
                    if kernel._t > self.warmup_steps:
                        n = kernel._t - self.warmup_steps
                        if n > 0:
                            accept_rate = kernel._accept_cnt / n
                        else:
                            accept_rate = 0.0
                    else:
                        accept_rate = kernel._mean_accept_prob
                else:
                    accept_rate = kernel._mean_accept_prob

                accepted = torch.tensor([accept_rate > 0.5])

            record = ParticleRecord(
                iteration=iter_idx,
                positions=positions,
                weights=torch.ones(1),
                accepted=accepted,
            )
            self.records.append(record)

        return hook

    def run(self, *args, **kwargs):
        pyro.clear_param_store()
        self.records = []

        hook = self._create_hook()

        mcmc = MCMC(
            self.kernel,
            num_samples=self.num_samples,
            warmup_steps=self.warmup_steps,
            num_chains=self.num_chains,
            hook_fn=hook,
        )
        mcmc.run(*args, **kwargs)

        return mcmc.get_samples()

    def get_all_positions(self) -> torch.Tensor:
        if not self.records:
            return torch.tensor([])

        all_positions = []
        for record in self.records:
            all_positions.append(record.positions)

        return torch.cat(all_positions, dim=0)

    def to_json(self) -> str:
        data = {
            "algorithm": "MCMC",
            "num_samples": self.num_samples,
            "warmup_steps": self.warmup_steps,
            "records": [r.to_dict() for r in self.records],
        }
        return json.dumps(data, indent=2)


class SMCSampler:
    def __init__(
        self,
        model,
        guide,
        num_particles: int = 100,
        max_plate_nesting: int = 0,
        ess_threshold: float = 0.5,
    ):
        self.model = model
        self.guide = guide
        self.num_particles = num_particles
        self.max_plate_nesting = max_plate_nesting
        self.ess_threshold = ess_threshold
        self.records: List[ParticleRecord] = []
        self._iteration = 0

    def run(self, initial, observations: List[Any]):
        pyro.clear_param_store()
        self.records = []

        smc = SMCFilter(
            self.model,
            self.guide,
            num_particles=self.num_particles,
            max_plate_nesting=self.max_plate_nesting,
            ess_threshold=self.ess_threshold,
        )

        smc.init(initial=initial)

        positions = []
        for key, value in smc.state.items():
            positions.append(value.reshape(self.num_particles, -1))
        positions = torch.cat(positions, dim=-1)

        weights = smc.state._log_weights.exp()
        record = ParticleRecord(
            iteration=0,
            positions=positions.clone(),
            weights=weights.clone(),
        )
        self.records.append(record)

        for t, obs in enumerate(observations):
            old_weights = smc.state._log_weights.clone()
            old_positions = {}
            for key, value in smc.state.items():
                old_positions[key] = value.clone()

            smc.step(obs)

            positions = []
            for key, value in smc.state.items():
                positions.append(value.reshape(self.num_particles, -1))
            positions = torch.cat(positions, dim=-1)

            weights = smc.state._log_weights.exp()

            resampled = False
            resample_indices = None

            if old_weights.max() == 0.0 and smc.state._log_weights.max() == 0.0:
                if key in old_positions:
                    old_flat = old_positions[key].reshape(self.num_particles, -1)
                    new_flat = smc.state[key].reshape(self.num_particles, -1)

                    if not torch.allclose(old_flat, new_flat):
                        resampled = True

            record = ParticleRecord(
                iteration=t + 1,
                positions=positions.clone(),
                weights=weights.clone(),
                resampled=resampled,
                resample_indices=resample_indices,
            )
            self.records.append(record)

        return smc.get_empirical()

    def get_all_positions(self) -> torch.Tensor:
        if not self.records:
            return torch.tensor([])

        all_positions = []
        for record in self.records:
            all_positions.append(record.positions)

        return torch.cat(all_positions, dim=0)

    def to_json(self) -> str:
        data = {
            "algorithm": "SMC",
            "num_particles": self.num_particles,
            "ess_threshold": self.ess_threshold,
            "records": [r.to_dict() for r in self.records],
        }
        return json.dumps(data, indent=2)


class GaussianMixtureModel:
    def __init__(self, dim: int = 10, num_components: int = 3):
        self.dim = dim
        self.num_components = num_components
        self.means = torch.randn(num_components, dim) * 3
        self.covs = torch.eye(dim).unsqueeze(0).repeat(num_components, 1, 1) * 0.5
        self.weights = torch.ones(num_components) / num_components

    def model(self, data=None):
        component = pyro.sample(
            "component",
            pyro_dist.Categorical(self.weights)
        )

        mean = self.means[component]
        cov = self.covs[component]

        z = pyro.sample(
            "z",
            pyro_dist.MultivariateNormal(mean, cov)
        )

        if data is not None:
            pyro.sample(
                "obs",
                pyro_dist.MultivariateNormal(z, torch.eye(self.dim) * 0.1),
                obs=data
            )
        return z

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_probs = []
        for i in range(self.num_components):
            mean = self.means[i]
            cov = self.covs[i]
            mvn = torch.distributions.MultivariateNormal(mean, cov)
            log_prob = mvn.log_prob(x) + torch.log(self.weights[i])
            log_probs.append(log_prob)

        log_probs = torch.stack(log_probs, dim=-1)
        return torch.logsumexp(log_probs, dim=-1)

    def sample(self, num_samples: int) -> torch.Tensor:
        components = torch.multinomial(self.weights, num_samples, replacement=True)
        samples = []
        for c in components:
            mvn = torch.distributions.MultivariateNormal(self.means[c], self.covs[c])
            samples.append(mvn.sample())
        return torch.stack(samples)


class SimpleHarmonicModelWrapper:
    def __init__(self, process_noise: float = 1.0, measurement_noise: float = 1.0):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.A = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
        self.B = torch.tensor([3.0, 3.0])
        self.sigma_z = torch.tensor(process_noise)
        self.sigma_y = torch.tensor(measurement_noise)

    def init(self, state, initial):
        self.t = 0
        state["z"] = pyro.sample("z_init", pyro_dist.Delta(initial, event_dim=1))

    def step(self, state, y=None):
        self.t += 1
        state["z"] = pyro.sample(
            "z_{}".format(self.t),
            pyro_dist.Normal(state["z"].matmul(self.A), self.B * self.sigma_z).to_event(1),
        )
        y = pyro.sample(
            "y_{}".format(self.t), pyro_dist.Normal(state["z"][..., 0], self.sigma_y), obs=y
        )
        return state["z"], y


class SimpleHarmonicGuide:
    def __init__(self, model):
        self.model = model

    def init(self, state, initial):
        self.t = 0
        pyro.sample("z_init", pyro_dist.Delta(initial, event_dim=1))

    def step(self, state, y=None):
        self.t += 1
        pyro.sample(
            "z_{}".format(self.t),
            pyro_dist.Normal(
                state["z"].matmul(self.model.A), torch.tensor([1.0, 1.0])
            ).to_event(1),
        )
