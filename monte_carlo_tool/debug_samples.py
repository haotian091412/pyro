import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pyro
import pyro.distributions as dist
from pyro.infer import Predictive, SVI, Trace_ELBO
from pyro.optim import Adam


def simple_gaussian_model(data=None):
    data = data if data is not None else 5.0
    mu = pyro.sample("mu", dist.Normal(0.0, 10.0))
    sigma = pyro.sample("sigma", dist.HalfNormal(10.0))
    with pyro.plate("data_plate", 1):
        pyro.sample("obs", dist.Normal(mu, sigma), obs=torch.tensor([data]))
    return {"mu": mu, "sigma": sigma}


def simple_gaussian_guide(data=None):
    mu_loc = pyro.param("mu_loc", torch.tensor(0.0))
    mu_scale = pyro.param("mu_scale", torch.tensor(1.0), constraint=dist.constraints.positive)
    sigma_loc = pyro.param("sigma_loc", torch.tensor(1.0), constraint=dist.constraints.positive)
    sigma_scale = pyro.param("sigma_scale", torch.tensor(0.5), constraint=dist.constraints.positive)
    
    pyro.sample("mu", dist.Normal(mu_loc, mu_scale))
    pyro.sample("sigma", dist.LogNormal(sigma_loc, sigma_scale))


def train_guide(model, guide, *model_args, num_steps=1000, lr=0.01, **model_kwargs):
    pyro.clear_param_store()
    svi = SVI(model, guide, Adam({"lr": lr}), Trace_ELBO())
    
    for step in range(num_steps):
        loss = svi.step(*model_args, **model_kwargs)
    
    return guide


print("=" * 60)
print("Debug: Checking sample shapes")
print("=" * 60)

num_samples = 100
data = 5.0

print(f"\n1. Training guide with data={data}...")
trained_guide = train_guide(simple_gaussian_model, simple_gaussian_guide, data=data)

print(f"\n2. Running Predictive with num_samples={num_samples}...")
predictive = Predictive(simple_gaussian_model, guide=trained_guide, num_samples=num_samples,
                        return_sites=["mu", "sigma"])
samples = predictive(data=data)

print(f"\n3. Sample shapes:")
for key, value in samples.items():
    print(f"   {key}: shape={value.shape}, dtype={value.dtype}")
    print(f"   First 5 values: {value[:5]}")

print(f"\n4. After flatten:")
for key, value in samples.items():
    flattened = value.detach().cpu().numpy().flatten()
    print(f"   {key}: flattened length={len(flattened)}")
    print(f"   First 10 flattened values: {flattened[:10]}")

print(f"\n5. Expected: num_samples={num_samples}")
print(f"   Actual after flatten: {len(samples['mu'].detach().cpu().numpy().flatten())}")

print("\n" + "=" * 60)
print("Checking if the issue is with plate dimension...")
print("=" * 60)

mu_raw = samples["mu"]
print(f"\nmu raw shape: {mu_raw.shape}")
print(f"mu raw: {mu_raw[:10]}")

if len(mu_raw.shape) > 1:
    print(f"\nmu has extra dimensions!")
    print(f"  - If we take mu_raw[:, 0], shape: {mu_raw[:, 0].shape}")
    print(f"  - mu_raw[:, 0] first 10 values: {mu_raw[:, 0][:10]}")
    print(f"  - mu_raw[:, 0].flatten() length: {len(mu_raw[:, 0].flatten())}")
