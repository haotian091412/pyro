#!/usr/bin/env python3
"""
Pyro Probabilistic Graph Visualizer - Quick Start Script

Run this script to start the visualization server with a demo model.
"""

import torch
import pyro
import pyro.distributions as dist


def demo_model():
    """
    A demonstration Bayesian network model.
    
    Graph structure:
        z (prior)
        ↓
    ┌───┴───┐
    ↓       ↓
    x       y (observed)
    
    z ~ Normal(0, 1)
    x ~ Normal(z, 1)
    y ~ Bernoulli(sigmoid(z)) [observed]
    theta ~ param (learnable parameter)
    """
    z = pyro.sample("z", dist.Normal(0, 1))
    x = pyro.sample("x", dist.Normal(z, 1))
    y = pyro.sample("y", dist.Bernoulli(torch.sigmoid(z)), obs=torch.tensor(1.0))
    theta = pyro.param("theta", torch.ones(10, 5))
    return y


def gmm_demo(data=None, n_components=3, n_samples=100):
    """
    Gaussian Mixture Model with plate notation.
    
    Demonstrates:
    - Plate context for independent samples
    - Multiple distribution types
    """
    weights = pyro.sample("weights", dist.Dirichlet(torch.ones(n_components)))
    
    with pyro.plate("components", n_components):
        locs = pyro.sample("locs", dist.Normal(0, 10))
        scales = pyro.sample("scales", dist.LogNormal(0, 1))
    
    with pyro.plate("data", n_samples):
        assignments = pyro.sample("assignments", dist.Categorical(weights))
        pyro.sample("obs", dist.Normal(locs[assignments], scales[assignments]), obs=data)


if __name__ == "__main__":
    print("=" * 70)
    print("Pyro Probabilistic Graph Visualizer")
    print("=" * 70)
    print()
    print("Starting server with demo model...")
    print()
    
    from pyro.contrib.visualization import run_visualization_server
    
    pyro.clear_param_store()
    
    print("Demo Model:")
    print("  - z ~ Normal(0, 1)")
    print("  - x ~ Normal(z, 1)")
    print("  - y ~ Bernoulli(sigmoid(z))  [observed]")
    print("  - theta ~ param")
    print()
    print("=" * 70)
    print("Server starting at: http://localhost:8080")
    print("=" * 70)
    print()
    print("Press Ctrl+C to stop the server")
    print()
    
    run_visualization_server(model=demo_model, port=8080, host="127.0.0.1")
