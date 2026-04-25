# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from typing import Dict, Any, Optional
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from .samplers import (
    MCMCSampler,
    SMCSampler,
    GaussianMixtureModel,
    SimpleHarmonicModelWrapper,
    SimpleHarmonicGuide,
)
from .reduction import (
    reduce_sampler_records,
    generate_target_distribution_grid,
)


def create_app(
    static_folder: Optional[str] = None,
    template_folder: Optional[str] = None,
) -> Flask:
    if static_folder is None:
        static_folder = str(Path(__file__).parent / "static")

    app = Flask(
        __name__,
        static_folder=static_folder,
        template_folder=template_folder,
    )
    CORS(app)

    _cache: Dict[str, Any] = {}

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/<path:path>")
    def static_files(path):
        return send_from_directory(app.static_folder, path)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"})

    @app.route("/api/algorithms", methods=["GET"])
    def get_algorithms():
        return jsonify({
            "algorithms": [
                {
                    "id": "mcmc_nuts",
                    "name": "MCMC (NUTS)",
                    "type": "mcmc",
                    "description": "No-U-Turn Sampler for MCMC",
                },
                {
                    "id": "mcmc_hmc",
                    "name": "MCMC (HMC)",
                    "type": "mcmc",
                    "description": "Hamiltonian Monte Carlo",
                },
                {
                    "id": "smc",
                    "name": "SMC Filter",
                    "type": "smc",
                    "description": "Sequential Monte Carlo Filtering",
                },
            ],
            "models": [
                {
                    "id": "gmm_10d",
                    "name": "10D Gaussian Mixture",
                    "dim": 10,
                    "description": "3-component Gaussian mixture in 10D space",
                },
                {
                    "id": "harmonic_2d",
                    "name": "2D Harmonic Oscillator",
                    "dim": 2,
                    "description": "Simple harmonic oscillator for SMC",
                },
            ],
        })

    @app.route("/api/run/mcmc", methods=["POST"])
    def run_mcmc():
        try:
            data = request.get_json() or {}

            model_id = data.get("model", "gmm_10d")
            num_samples = data.get("num_samples", 200)
            warmup_steps = data.get("warmup_steps", 100)
            kernel_type = data.get("kernel", "nuts")

            if model_id == "gmm_10d":
                gmm = GaussianMixtureModel(dim=10, num_components=3)

                def model(data=None):
                    return gmm.model(data)

            else:
                gmm = GaussianMixtureModel(dim=10, num_components=3)

                def model(data=None):
                    return gmm.model(data)

            from pyro.infer import NUTS, HMC

            if kernel_type == "hmc":
                kernel = HMC(model)
            else:
                kernel = NUTS(model)

            sampler = MCMCSampler(
                model=model,
                kernel=kernel,
                num_samples=num_samples,
                warmup_steps=warmup_steps,
            )

            sampler.run()

            records = [r.to_dict() for r in sampler.records]

            reduced_records, reduction_meta = reduce_sampler_records(
                records, method="pca"
            )

            target_dist = None
            if model_id == "gmm_10d":
                all_positions = []
                for rec in reduced_records:
                    all_positions.extend(rec["positions_3d"])

                all_positions = torch.tensor(all_positions)
                if all_positions.shape[0] > 0:
                    min_val = all_positions.min().item()
                    max_val = all_positions.max().item()
                    bounds = (min_val - 1, max_val + 1)

                    def log_prob_3d(x):
                        try:
                            reducer = _cache.get("reducer")
                            if reducer:
                                x_original = reducer.inverse_transform(x)
                            else:
                                x_original = torch.zeros(x.shape[0], 10)
                                x_original[:, :3] = x
                            return gmm.log_prob(x_original)
                        except:
                            return torch.ones(x.shape[0])

                    target_dist = generate_target_distribution_grid(
                        log_prob_3d,
                        bounds=bounds,
                        grid_size=20,
                        dim=3,
                    )

            result = {
                "algorithm": "MCMC",
                "kernel": kernel_type,
                "num_samples": num_samples,
                "warmup_steps": warmup_steps,
                "records": reduced_records,
                "reduction": reduction_meta,
                "target_distribution": target_dist,
            }

            _cache["last_result"] = result
            _cache["records"] = records
            _cache["gmm"] = gmm

            return jsonify(result)

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/run/smc", methods=["POST"])
    def run_smc():
        try:
            data = request.get_json() or {}

            model_id = data.get("model", "harmonic_2d")
            num_particles = data.get("num_particles", 100)
            num_timesteps = data.get("num_timesteps", 50)
            ess_threshold = data.get("ess_threshold", 0.5)

            process_noise = data.get("process_noise", 1.0)
            measurement_noise = data.get("measurement_noise", 1.0)

            model = SimpleHarmonicModelWrapper(
                process_noise=process_noise,
                measurement_noise=measurement_noise,
            )
            guide = SimpleHarmonicGuide(model)

            initial = torch.tensor([1.0, 0.0])

            observations = []
            true_state = initial.clone()
            A = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
            B = torch.tensor([3.0, 3.0])

            for t in range(num_timesteps):
                true_state = (
                    true_state.matmul(A)
                    + torch.randn(2) * B * process_noise
                )
                obs = true_state[0] + torch.randn(1) * measurement_noise
                observations.append(obs[0])

            sampler = SMCSampler(
                model=model,
                guide=guide,
                num_particles=num_particles,
                max_plate_nesting=0,
                ess_threshold=ess_threshold,
            )

            sampler.run(initial=initial, observations=observations)

            records = [r.to_dict() for r in sampler.records]

            reduced_records, reduction_meta = reduce_sampler_records(
                records, method="pca"
            )

            result = {
                "algorithm": "SMC",
                "num_particles": num_particles,
                "num_timesteps": num_timesteps,
                "ess_threshold": ess_threshold,
                "records": reduced_records,
                "reduction": reduction_meta,
                "target_distribution": None,
            }

            _cache["last_result"] = result
            _cache["records"] = records

            return jsonify(result)

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/result", methods=["GET"])
    def get_result():
        if "last_result" in _cache:
            return jsonify(_cache["last_result"])
        return jsonify({"error": "No result available"}), 404

    @app.route("/api/iteration/<int:iter_num>", methods=["GET"])
    def get_iteration(iter_num: int):
        if "last_result" not in _cache:
            return jsonify({"error": "No result available"}), 404

        records = _cache["last_result"].get("records", [])

        if iter_num < 0 or iter_num >= len(records):
            return jsonify({"error": "Iteration out of range"}), 400

        return jsonify({
            "iteration": iter_num,
            "record": records[iter_num],
        })

    @app.route("/api/trajectory/<int:particle_id>", methods=["GET"])
    def get_trajectory(particle_id: int):
        if "last_result" not in _cache:
            return jsonify({"error": "No result available"}), 404

        records = _cache["last_result"].get("records", [])

        trajectory = []
        for rec in records:
            positions = rec.get("positions_3d", [])
            if particle_id < len(positions):
                trajectory.append({
                    "iteration": rec["iteration"],
                    "position": positions[particle_id],
                    "weight": rec.get("weights", [1.0])[particle_id] if particle_id < len(rec.get("weights", [])) else 1.0,
                })

        return jsonify({
            "particle_id": particle_id,
            "trajectory": trajectory,
        })

    return app
