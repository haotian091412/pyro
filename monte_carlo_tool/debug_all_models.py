import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pyro
import pyro.distributions as dist
from pyro.infer import Predictive, SVI, Trace_ELBO
from pyro.optim import Adam


def train_guide(model, guide, *model_args, num_steps=1000, lr=0.01, **model_kwargs):
    pyro.clear_param_store()
    svi = SVI(model, guide, Adam({"lr": lr}), Trace_ELBO())
    
    for step in range(num_steps):
        loss = svi.step(*model_args, **model_kwargs)
    
    return guide


def coin_flip_model(heads=None, tails=None):
    heads = heads if heads is not None else 6
    tails = tails if tails is not None else 4
    
    theta = pyro.sample("theta", dist.Beta(1.0, 1.0))
    with pyro.plate("data_plate", heads + tails):
        pyro.sample("obs", dist.Bernoulli(theta), 
                   obs=torch.tensor([1.0] * heads + [0.0] * tails))
    return {"theta": theta}


def coin_flip_guide(heads=None, tails=None):
    alpha = pyro.param("alpha", torch.tensor(2.0), constraint=dist.constraints.positive)
    beta = pyro.param("beta", torch.tensor(2.0), constraint=dist.constraints.positive)
    pyro.sample("theta", dist.Beta(alpha, beta))


def linear_regression_model(x=None, y=None):
    x = x if x is not None else torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    y = y if y is not None else torch.tensor([2.1, 4.2, 5.8, 8.1, 9.9])
    
    intercept = pyro.sample("intercept", dist.Normal(0.0, 10.0))
    slope = pyro.sample("slope", dist.Normal(0.0, 10.0))
    sigma = pyro.sample("sigma", dist.HalfNormal(10.0))
    
    mean = intercept + slope * x
    with pyro.plate("data_plate", len(x)):
        pyro.sample("obs", dist.Normal(mean, sigma), obs=y)
    
    return {"intercept": intercept, "slope": slope, "sigma": sigma}


def linear_regression_guide(x=None, y=None):
    intercept_loc = pyro.param("intercept_loc", torch.tensor(0.0))
    intercept_scale = pyro.param("intercept_scale", torch.tensor(1.0), constraint=dist.constraints.positive)
    slope_loc = pyro.param("slope_loc", torch.tensor(1.0))
    slope_scale = pyro.param("slope_scale", torch.tensor(1.0), constraint=dist.constraints.positive)
    sigma_loc = pyro.param("sigma_loc", torch.tensor(1.0), constraint=dist.constraints.positive)
    sigma_scale = pyro.param("sigma_scale", torch.tensor(0.5), constraint=dist.constraints.positive)
    
    pyro.sample("intercept", dist.Normal(intercept_loc, intercept_scale))
    pyro.sample("slope", dist.Normal(slope_loc, slope_scale))
    pyro.sample("sigma", dist.LogNormal(sigma_loc, sigma_scale))


def categorical_model(observations=None):
    observations = observations if observations is not None else torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
    n_categories = int(observations.max().item()) + 1 if len(observations) > 0 else 4
    
    probs = pyro.sample("probs", dist.Dirichlet(torch.ones(n_categories)))
    with pyro.plate("data_plate", len(observations)):
        pyro.sample("obs", dist.Categorical(probs), obs=observations)
    return {"probs": probs}


def categorical_guide(observations=None):
    observations = observations if observations is not None else torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
    n_categories = int(observations.max().item()) + 1 if len(observations) > 0 else 4
    
    concentration = pyro.param("concentration", torch.ones(n_categories), constraint=dist.constraints.positive)
    pyro.sample("probs", dist.Dirichlet(concentration))


def test_model(model_name, model, guide, return_sites, *model_args, **model_kwargs):
    print("\n" + "=" * 60)
    print(f"Testing: {model_name}")
    print("=" * 60)
    
    num_samples = 100
    
    print(f"\n1. Training guide...")
    trained_guide = train_guide(model, guide, *model_args, **model_kwargs)

    print(f"\n2. Running Predictive with num_samples={num_samples}...")
    predictive = Predictive(model, guide=trained_guide, num_samples=num_samples,
                            return_sites=return_sites)
    samples = predictive(*model_args, **model_kwargs)

    print(f"\n3. Sample shapes:")
    total_samples = 0
    for key, value in samples.items():
        print(f"   {key}: shape={value.shape}")
        flattened = value.detach().cpu().numpy().flatten()
        print(f"   {key}: flattened length={len(flattened)}")
        total_samples += len(flattened)

    print(f"\n4. Summary:")
    print(f"   Expected per variable: {num_samples}")
    print(f"   Total flattened samples across all variables: {total_samples}")
    
    if model_name == "Categorical Model" and "probs" in samples:
        probs_shape = samples["probs"].shape
        print(f"\n   NOTE: Categorical probs has shape {probs_shape}")
        print(f"   - First dimension: num_samples={probs_shape[0]}")
        if len(probs_shape) > 1:
            print(f"   - Second dimension: num_categories={probs_shape[1]}")
            for i in range(probs_shape[1]):
                cat_probs = samples["probs"][:, i].flatten()
                print(f"   - Category {i} flattened length: {len(cat_probs)}")
    
    return samples


print("=" * 60)
print("Debug: Testing all models for sample count issues")
print("=" * 60)

test_model(
    "Coin Flip Model",
    coin_flip_model,
    coin_flip_guide,
    ["theta"],
    heads=6, tails=4
)

test_model(
    "Linear Regression Model",
    linear_regression_model,
    linear_regression_guide,
    ["intercept", "slope", "sigma"],
    x=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
    y=torch.tensor([2.1, 4.2, 5.8, 8.1, 9.9])
)

test_model(
    "Categorical Model",
    categorical_model,
    categorical_guide,
    ["probs"],
    observations=torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
)
