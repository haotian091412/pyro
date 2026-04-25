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
    MetropolisHastingsSampler,
    SimpleSMC3D,
    GaussianMixture3D,
    DoubleWell3D,
)


def generate_target_distribution(
    log_prob_fn,
    bounds: tuple = (-8.0, 8.0),
    grid_size: int = 25,
) -> Dict[str, Any]:
    x = torch.linspace(bounds[0], bounds[1], grid_size)
    y = torch.linspace(bounds[0], bounds[1], grid_size)
    z = torch.linspace(bounds[0], bounds[1], grid_size)
    
    X, Y, Z = torch.meshgrid(x, y, z, indexing='ij')
    
    positions = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
    
    try:
        log_probs = log_prob_fn(positions)
        probs = log_probs.exp()
    except Exception as e:
        print(f"Error in target distribution: {e}")
        probs = torch.ones(positions.shape[0])
    
    max_prob = probs.max()
    if max_prob > 0:
        probs = probs / max_prob
    
    threshold = 0.05
    mask = probs > threshold
    
    return {
        "type": "3d",
        "positions": positions[mask].numpy().tolist(),
        "values": probs[mask].numpy().tolist(),
        "bounds": bounds,
        "grid_size": grid_size,
        "threshold": threshold,
    }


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
                    "id": "mcmc_mh",
                    "name": "MCMC (Metropolis-Hastings)",
                    "type": "mcmc",
                    "description": "Efficient Metropolis-Hastings sampler with multiple particles",
                },
                {
                    "id": "smc",
                    "name": "SMC Filter",
                    "type": "smc",
                    "description": "Sequential Monte Carlo with resampling",
                },
            ],
            "models": [
                {
                    "id": "gmm_3d",
                    "name": "3D Gaussian Mixture (3 modes)",
                    "dim": 3,
                    "description": "3-component Gaussian mixture in 3D space",
                },
                {
                    "id": "double_well_3d",
                    "name": "3D Double Well",
                    "dim": 3,
                    "description": "Double-well potential energy function",
                },
            ],
        })

    @app.route("/api/run/mcmc", methods=["POST"])
    def run_mcmc():
        try:
            data = request.get_json() or {}

            model_id = data.get("model", "gmm_3d")
            num_particles = data.get("num_samples", 50)
            num_iterations = data.get("warmup_steps", 100) + data.get("num_samples", 50)
            proposal_scale = data.get("proposal_scale", 0.8)

            if model_id == "double_well_3d":
                target = DoubleWell3D()
            else:
                target = GaussianMixture3D(num_components=3)

            print(f"Running MCMC with {num_particles} particles, {num_iterations} iterations...")
            
            sampler = MetropolisHastingsSampler(
                log_prob_fn=target.log_prob,
                num_particles=num_particles,
                num_iterations=num_iterations,
                proposal_scale=proposal_scale,
            )

            sampler.run()

            records = [r.to_dict() for r in sampler.records]

            print(f"Generating target distribution...")
            target_dist = generate_target_distribution(
                target.log_prob,
                bounds=(-8.0, 8.0),
                grid_size=20,
            )

            total_accepted = 0
            total_proposals = 0
            for record in sampler.records[1:]:
                if record.accepted is not None:
                    total_accepted += record.accepted.sum().item()
                    total_proposals += len(record.accepted)
            
            accept_rate = total_accepted / total_proposals if total_proposals > 0 else 0

            result = {
                "algorithm": "MCMC",
                "kernel": "Metropolis-Hastings",
                "num_particles": num_particles,
                "num_iterations": num_iterations,
                "accept_rate": accept_rate,
                "records": records,
                "reduction": {
                    "method": "none",
                    "original_dim": 3,
                    "target_dim": 3,
                },
                "target_distribution": target_dist,
            }

            _cache["last_result"] = result

            print(f"MCMC completed. Acceptance rate: {accept_rate:.2%}")

            return jsonify(result)

        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500

    @app.route("/api/run/smc", methods=["POST"])
    def run_smc():
        try:
            data = request.get_json() or {}

            model_id = data.get("model", "gmm_3d")
            num_particles = data.get("num_particles", 100)
            num_timesteps = data.get("num_timesteps", 50)
            ess_threshold = data.get("ess_threshold", 0.5)

            if model_id == "double_well_3d":
                target = DoubleWell3D()
            else:
                target = GaussianMixture3D(num_components=3)

            print(f"Running SMC with {num_particles} particles, {num_timesteps} timesteps...")
            
            sampler = SimpleSMC3D(
                log_prob_fn=target.log_prob,
                num_particles=num_particles,
                num_timesteps=num_timesteps,
                ess_threshold=ess_threshold,
            )

            sampler.run()

            records = [r.to_dict() for r in sampler.records]

            print(f"Generating target distribution...")
            target_dist = generate_target_distribution(
                target.log_prob,
                bounds=(-8.0, 8.0),
                grid_size=20,
            )

            resample_count = sum(1 for r in sampler.records if r.resampled)

            result = {
                "algorithm": "SMC",
                "num_particles": num_particles,
                "num_timesteps": num_timesteps,
                "ess_threshold": ess_threshold,
                "resample_count": resample_count,
                "records": records,
                "reduction": {
                    "method": "none",
                    "original_dim": 3,
                    "target_dim": 3,
                },
                "target_distribution": target_dist,
            }

            _cache["last_result"] = result

            print(f"SMC completed. Resamples: {resample_count}")

            return jsonify(result)

        except Exception as e:
            import traceback
            traceback.print_exc()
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
