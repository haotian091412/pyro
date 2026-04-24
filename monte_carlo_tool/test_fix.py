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


print("=" * 60)
print("Testing FIXED sample extraction logic")
print("=" * 60)

num_samples = 100

print("\n" + "-" * 60)
print("Test 1: Linear Regression Model")
print("-" * 60)

trained_guide = train_guide(
    linear_regression_model, 
    linear_regression_guide,
    x=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
    y=torch.tensor([2.1, 4.2, 5.8, 8.1, 9.9])
)

predictive = Predictive(linear_regression_model, guide=trained_guide, num_samples=num_samples,
                        return_sites=["intercept", "slope", "sigma"])
samples = predictive(x=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
                      y=torch.tensor([2.1, 4.2, 5.8, 8.1, 9.9]))

print(f"\nSample shapes:")
for key in ["intercept", "slope", "sigma"]:
    tensor = samples[key].detach().cpu().numpy()
    print(f"  {key}: shape={tensor.shape}")
    
    if tensor.ndim > 1:
        tensor = tensor[:, 0]
    final = tensor.flatten().tolist()
    print(f"  {key}: extracted {len(final)} samples (expected: {num_samples})")
    assert len(final) == num_samples, f"ERROR: Expected {num_samples}, got {len(final)}"
    print(f"  {key}: OK!")

print("\n" + "-" * 60)
print("Test 2: Categorical Model")
print("-" * 60)

trained_guide = train_guide(
    categorical_model,
    categorical_guide,
    observations=torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
)

predictive = Predictive(categorical_model, guide=trained_guide, num_samples=num_samples,
                        return_sites=["probs"])
samples = predictive(observations=torch.tensor([0, 0, 1, 1, 1, 2, 2, 3]))

probs_tensor = samples["probs"].detach().cpu().numpy()
print(f"\nprobs shape: {probs_tensor.shape}")

n_categories = probs_tensor.shape[-1]
print(f"Number of categories (from shape[-1]): {n_categories}")

for cat in range(n_categories):
    cat_probs = probs_tensor[..., cat].flatten().tolist()
    print(f"  Category {cat}: extracted {len(cat_probs)} samples (expected: {num_samples})")
    assert len(cat_probs) == num_samples, f"ERROR: Expected {num_samples}, got {len(cat_probs)}"
    print(f"  Category {cat}: OK!")

print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)
