import json
import os
import sys
from collections import Counter
from typing import Dict, List, Any, Optional, Tuple

import torch
import pyro
import pyro.distributions as dist
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyro.infer import Predictive, SVI, Trace_ELBO
from pyro.optim import Adam
from pyro.distributions import Normal, Bernoulli, Categorical, Uniform

app = Flask(__name__, static_folder='static')
CORS(app)


class MonteCarloAnalyzer:
    def __init__(self):
        self.models = self._get_available_models()

    def _get_available_models(self) -> Dict[str, Dict[str, Any]]:
        return {
            "simple_gaussian": {
                "name": "简单高斯模型",
                "description": "从正态分布采样，观察均值的不确定性",
                "model": self._simple_gaussian_model,
                "guide": self._simple_gaussian_guide,
                "default_params": {
                    "num_samples": 100,
                    "input_data": 5.0
                },
                "param_info": {
                    "input_data": {
                        "type": "float",
                        "description": "观察值",
                        "default": 5.0,
                        "range": [-10.0, 10.0]
                    },
                    "num_samples": {
                        "type": "int",
                        "description": "采样次数",
                        "default": 100,
                        "range": [10, 10000]
                    }
                }
            },
            "coin_flip": {
                "name": "抛硬币模型",
                "description": "贝叶斯硬币偏置估计，观察正反面后估计偏置",
                "model": self._coin_flip_model,
                "guide": self._coin_flip_guide,
                "default_params": {
                    "num_samples": 100,
                    "heads": 6,
                    "tails": 4
                },
                "param_info": {
                    "heads": {
                        "type": "int",
                        "description": "正面次数",
                        "default": 6,
                        "range": [0, 100]
                    },
                    "tails": {
                        "type": "int",
                        "description": "反面次数",
                        "default": 4,
                        "range": [0, 100]
                    },
                    "num_samples": {
                        "type": "int",
                        "description": "采样次数",
                        "default": 100,
                        "range": [10, 10000]
                    }
                }
            },
            "linear_regression": {
                "name": "线性回归模型",
                "description": "贝叶斯线性回归，估计斜率和截距",
                "model": self._linear_regression_model,
                "guide": self._linear_regression_guide,
                "default_params": {
                    "num_samples": 100,
                    "x_values": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "y_values": [2.1, 4.2, 5.8, 8.1, 9.9]
                },
                "param_info": {
                    "x_values": {
                        "type": "list",
                        "description": "自变量值 (逗号分隔)",
                        "default": [1.0, 2.0, 3.0, 4.0, 5.0]
                    },
                    "y_values": {
                        "type": "list",
                        "description": "因变量值 (逗号分隔)",
                        "default": [2.1, 4.2, 5.8, 8.1, 9.9]
                    },
                    "num_samples": {
                        "type": "int",
                        "description": "采样次数",
                        "default": 100,
                        "range": [10, 10000]
                    }
                }
            },
            "categorical_model": {
                "name": "分类模型",
                "description": "从多个类别中采样，观察类别分布",
                "model": self._categorical_model,
                "guide": self._categorical_guide,
                "default_params": {
                    "num_samples": 100,
                    "observations": [0, 0, 1, 1, 1, 2, 2, 3]
                },
                "param_info": {
                    "observations": {
                        "type": "list",
                        "description": "观察到的类别 (逗号分隔)",
                        "default": [0, 0, 1, 1, 1, 2, 2, 3]
                    },
                    "num_samples": {
                        "type": "int",
                        "description": "采样次数",
                        "default": 100,
                        "range": [10, 10000]
                    }
                }
            }
        }

    def _simple_gaussian_model(self, data=None):
        data = data if data is not None else 5.0
        mu = pyro.sample("mu", dist.Normal(0.0, 10.0))
        sigma = pyro.sample("sigma", dist.HalfNormal(10.0))
        with pyro.plate("data_plate", 1):
            pyro.sample("obs", dist.Normal(mu, sigma), obs=torch.tensor([data]) if torch.is_tensor(data) else torch.tensor([data]))
        return {"mu": mu, "sigma": sigma}

    def _simple_gaussian_guide(self, data=None):
        mu_loc = pyro.param("mu_loc", torch.tensor(0.0))
        mu_scale = pyro.param("mu_scale", torch.tensor(1.0), constraint=dist.constraints.positive)
        sigma_loc = pyro.param("sigma_loc", torch.tensor(1.0), constraint=dist.constraints.positive)
        sigma_scale = pyro.param("sigma_scale", torch.tensor(0.5), constraint=dist.constraints.positive)
        
        pyro.sample("mu", dist.Normal(mu_loc, mu_scale))
        pyro.sample("sigma", dist.LogNormal(sigma_loc, sigma_scale))

    def _coin_flip_model(self, heads=None, tails=None):
        heads = heads if heads is not None else 6
        tails = tails if tails is not None else 4
        
        theta = pyro.sample("theta", dist.Beta(1.0, 1.0))
        with pyro.plate("data_plate", heads + tails):
            pyro.sample("obs", dist.Bernoulli(theta), 
                       obs=torch.tensor([1.0] * heads + [0.0] * tails))
        return {"theta": theta}

    def _coin_flip_guide(self, heads=None, tails=None):
        alpha = pyro.param("alpha", torch.tensor(2.0), constraint=dist.constraints.positive)
        beta = pyro.param("beta", torch.tensor(2.0), constraint=dist.constraints.positive)
        pyro.sample("theta", dist.Beta(alpha, beta))

    def _linear_regression_model(self, x=None, y=None):
        x = x if x is not None else torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        y = y if y is not None else torch.tensor([2.1, 4.2, 5.8, 8.1, 9.9])
        
        intercept = pyro.sample("intercept", dist.Normal(0.0, 10.0))
        slope = pyro.sample("slope", dist.Normal(0.0, 10.0))
        sigma = pyro.sample("sigma", dist.HalfNormal(10.0))
        
        mean = intercept + slope * x
        with pyro.plate("data_plate", len(x)):
            pyro.sample("obs", dist.Normal(mean, sigma), obs=y)
        
        return {"intercept": intercept, "slope": slope, "sigma": sigma}

    def _linear_regression_guide(self, x=None, y=None):
        intercept_loc = pyro.param("intercept_loc", torch.tensor(0.0))
        intercept_scale = pyro.param("intercept_scale", torch.tensor(1.0), constraint=dist.constraints.positive)
        slope_loc = pyro.param("slope_loc", torch.tensor(1.0))
        slope_scale = pyro.param("slope_scale", torch.tensor(1.0), constraint=dist.constraints.positive)
        sigma_loc = pyro.param("sigma_loc", torch.tensor(1.0), constraint=dist.constraints.positive)
        sigma_scale = pyro.param("sigma_scale", torch.tensor(0.5), constraint=dist.constraints.positive)
        
        pyro.sample("intercept", dist.Normal(intercept_loc, intercept_scale))
        pyro.sample("slope", dist.Normal(slope_loc, slope_scale))
        pyro.sample("sigma", dist.LogNormal(sigma_loc, sigma_scale))

    def _categorical_model(self, observations=None):
        observations = observations if observations is not None else torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
        n_categories = int(observations.max().item()) + 1 if len(observations) > 0 else 4
        
        probs = pyro.sample("probs", dist.Dirichlet(torch.ones(n_categories)))
        with pyro.plate("data_plate", len(observations)):
            pyro.sample("obs", dist.Categorical(probs), obs=observations)
        return {"probs": probs}

    def _categorical_guide(self, observations=None):
        observations = observations if observations is not None else torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
        n_categories = int(observations.max().item()) + 1 if len(observations) > 0 else 4
        
        concentration = pyro.param("concentration", torch.ones(n_categories), constraint=dist.constraints.positive)
        pyro.sample("probs", dist.Dirichlet(concentration))

    def _train_guide(self, model, guide, *model_args, num_steps=1000, lr=0.01, **model_kwargs):
        pyro.clear_param_store()
        svi = SVI(model, guide, Adam({"lr": lr}), Trace_ELBO())
        
        for step in range(num_steps):
            loss = svi.step(*model_args, **model_kwargs)
        
        return guide

    def run_monte_carlo(self, model_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        model_info = self.models.get(model_name)
        if not model_info:
            raise ValueError(f"Unknown model: {model_name}")

        model = model_info["model"]
        guide = model_info["guide"]
        num_samples = params.get("num_samples", 100)

        if model_name == "simple_gaussian":
            input_data = params.get("input_data", 5.0)
            data_tensor = torch.tensor(float(input_data))
            trained_guide = self._train_guide(model, guide, data=data_tensor)
            
            predictive = Predictive(model, guide=trained_guide, num_samples=num_samples,
                                    return_sites=["mu", "sigma"])
            samples = predictive(data=data_tensor)
            
            return self._analyze_samples(samples, ["mu", "sigma"])

        elif model_name == "coin_flip":
            heads = params.get("heads", 6)
            tails = params.get("tails", 4)
            trained_guide = self._train_guide(model, guide, heads=heads, tails=tails)
            
            predictive = Predictive(model, guide=trained_guide, num_samples=num_samples,
                                    return_sites=["theta"])
            samples = predictive(heads=heads, tails=tails)
            
            return self._analyze_samples(samples, ["theta"])

        elif model_name == "linear_regression":
            x_values = params.get("x_values", [1.0, 2.0, 3.0, 4.0, 5.0])
            y_values = params.get("y_values", [2.1, 4.2, 5.8, 8.1, 9.9])
            
            x = torch.tensor([float(v) for v in x_values])
            y = torch.tensor([float(v) for v in y_values])
            
            trained_guide = self._train_guide(model, guide, x=x, y=y)
            
            predictive = Predictive(model, guide=trained_guide, num_samples=num_samples,
                                    return_sites=["intercept", "slope", "sigma"])
            samples = predictive(x=x, y=y)
            
            return self._analyze_samples(samples, ["intercept", "slope", "sigma"])

        elif model_name == "categorical_model":
            observations = params.get("observations", [0, 0, 1, 1, 1, 2, 2, 3])
            obs_tensor = torch.tensor([int(v) for v in observations])
            
            trained_guide = self._train_guide(model, guide, observations=obs_tensor)
            
            predictive = Predictive(model, guide=trained_guide, num_samples=num_samples,
                                    return_sites=["probs"])
            samples = predictive(observations=obs_tensor)
            
            return self._analyze_categorical_samples(samples)

        else:
            raise ValueError(f"Model {model_name} not implemented")

    def _analyze_samples(self, samples: Dict[str, torch.Tensor], sites: List[str]) -> Dict[str, Any]:
        results = {
            "all_samples": {},
            "statistics": {},
            "summary": {}
        }

        for site in sites:
            site_tensor = samples[site].detach().cpu().numpy()
            if site_tensor.ndim > 1:
                site_tensor = site_tensor[:, 0]
            site_samples = site_tensor.flatten().tolist()
            
            results["all_samples"][site] = [
                {"index": i, "value": float(v)} 
                for i, v in enumerate(site_samples)
            ]

            stats = self._calculate_statistics(site_samples)
            results["statistics"][site] = stats

        return results

    def _analyze_categorical_samples(self, samples: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        probs_tensor = samples["probs"].detach().cpu().numpy()
        
        results = {
            "all_samples": {},
            "statistics": {},
            "summary": {}
        }

        n_categories = probs_tensor.shape[-1]
        for cat in range(n_categories):
            cat_probs = probs_tensor[..., cat].flatten().tolist()
            
            results["all_samples"][f"prob_cat_{cat}"] = [
                {"index": i, "value": float(v)} 
                for i, v in enumerate(cat_probs)
            ]

            stats = self._calculate_statistics(cat_probs)
            results["statistics"][f"prob_cat_{cat}"] = stats

        return results

    def _calculate_statistics(self, values: List[float]) -> Dict[str, Any]:
        import numpy as np
        from scipy import stats

        arr = np.array(values)
        
        mean = float(np.mean(arr))
        variance = float(np.var(arr, ddof=1))
        std_dev = float(np.std(arr, ddof=1))
        
        counts = Counter([round(v, 4) for v in values])
        mode_candidates = counts.most_common(3)
        mode = mode_candidates[0][0] if mode_candidates else mean
        
        median = float(np.median(arr))
        q25 = float(np.percentile(arr, 25))
        q75 = float(np.percentile(arr, 75))
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        
        n_bins = int(np.sqrt(len(arr)))
        hist, bin_edges = np.histogram(arr, bins=n_bins)
        histogram = {
            "counts": hist.tolist(),
            "bin_edges": bin_edges.tolist()
        }

        return {
            "mean": mean,
            "variance": variance,
            "std_dev": std_dev,
            "mode": mode,
            "mode_count": mode_candidates[0][1] if mode_candidates else 0,
            "median": median,
            "q25": q25,
            "q75": q75,
            "min": min_val,
            "max": max_val,
            "num_samples": len(values),
            "histogram": histogram,
            "top_values": [
                {"value": float(v), "count": c} for v, c in mode_candidates
            ]
        }

    def get_model_info(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        if model_name:
            model = self.models.get(model_name)
            if model:
                return {
                    "name": model["name"],
                    "description": model["description"],
                    "default_params": model["default_params"],
                    "param_info": model["param_info"]
                }
            return {"error": f"Model {model_name} not found"}
        
        return {
            "models": [
                {
                    "id": mid,
                    "name": minfo["name"],
                    "description": minfo["description"]
                }
                for mid, minfo in self.models.items()
            ]
        }


analyzer = MonteCarloAnalyzer()


@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify(analyzer.get_model_info())


@app.route('/api/models/<model_name>', methods=['GET'])
def get_model_detail(model_name):
    return jsonify(analyzer.get_model_info(model_name))


@app.route('/api/sample', methods=['POST'])
def run_sampling():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        model_name = data.get('model_name')
        params = data.get('params', {})

        if not model_name:
            return jsonify({"error": "model_name is required"}), 400

        results = analyzer.run_monte_carlo(model_name, params)
        return jsonify(results)

    except Exception as e:
        import traceback
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(app.static_folder, path)


if __name__ == '__main__':
    os.makedirs(os.path.join(os.path.dirname(__file__), 'static'), exist_ok=True)
    app.run(host='0.0.0.0', port=8888, debug=True)
