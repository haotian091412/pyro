import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.optim import Adam
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

torch.set_default_dtype(torch.float32)


class BayesianRegression:
    def __init__(self, prior_scale=1.0, noise_scale=0.1):
        self.prior_scale = prior_scale
        self.noise_scale = noise_scale
        self.guide = None
        self.X = None
        self.y = None

    def model(self, X, y=None):
        D = X.shape[1] if len(X.shape) > 1 else 1

        weight_prior_scale = self.prior_scale
        bias_prior_scale = self.prior_scale

        w = pyro.sample("w", dist.Normal(torch.zeros(D), weight_prior_scale * torch.ones(D)).to_event(1))
        b = pyro.sample("b", dist.Normal(0.0, bias_prior_scale))

        sigma = pyro.sample("sigma", dist.HalfNormal(self.noise_scale))

        mean = torch.matmul(X, w) + b

        with pyro.plate("obs", X.shape[0]):
            pyro.sample("y", dist.Normal(mean, sigma), obs=y)

        return mean

    def guide(self, X, y=None):
        D = X.shape[1] if len(X.shape) > 1 else 1

        loc_w = pyro.param("loc_w", torch.zeros(D))
        scale_w = pyro.param("scale_w", 0.1 * torch.ones(D), constraint=dist.constraints.positive)
        loc_b = pyro.param("loc_b", torch.tensor(0.0))
        scale_b = pyro.param("scale_b", torch.tensor(0.1), constraint=dist.constraints.positive)
        loc_log_sigma = pyro.param("loc_log_sigma", torch.tensor(0.0))
        scale_log_sigma = pyro.param("scale_log_sigma", torch.tensor(0.1), constraint=dist.constraints.positive)

        pyro.sample("w", dist.Normal(loc_w, scale_w).to_event(1))
        pyro.sample("b", dist.Normal(loc_b, scale_b))
        sigma_dist = dist.TransformedDistribution(
            dist.Normal(loc_log_sigma, scale_log_sigma),
            dist.transforms.ExpTransform()
        )
        pyro.sample("sigma", sigma_dist)

    def train(self, X, y, num_epochs=1000, lr=0.01):
        self.X = X
        self.y = y

        pyro.clear_param_store()

        optim = Adam({"lr": lr})
        elbo = Trace_ELBO()
        svi = SVI(self.model, self.guide, optim, loss=elbo)

        losses = []
        for epoch in range(num_epochs):
            loss = svi.step(X, y)
            losses.append(loss)

        return losses

    def predict(self, X_new, num_samples=100):
        predictive = Predictive(self.model, guide=self.guide, num_samples=num_samples)
        samples = predictive(X_new)
        return samples

    def get_posterior_stats(self, X_new, num_samples=100):
        samples = self.predict(X_new, num_samples)
        y_samples = samples["y"]

        mean_pred = y_samples.mean(dim=0)
        std_pred = y_samples.std(dim=0)

        lower_95 = torch.quantile(y_samples, 0.025, dim=0)
        upper_95 = torch.quantile(y_samples, 0.975, dim=0)

        return {
            "mean": mean_pred.detach().numpy().tolist(),
            "std": std_pred.detach().numpy().tolist(),
            "lower_95": lower_95.detach().numpy().tolist(),
            "upper_95": upper_95.detach().numpy().tolist(),
            "samples": y_samples.detach().numpy().tolist()
        }


def generate_data(num_points=50, noise=0.3):
    np.random.seed(42)
    X = np.sort(np.random.uniform(-3, 3, num_points))
    true_w = 1.5
    true_b = 0.5
    y = true_w * X + true_b + noise * np.random.randn(num_points)

    X_tensor = torch.tensor(X, dtype=torch.float32).reshape(-1, 1)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    return X_tensor, y_tensor, X.tolist(), y.tolist()


model = None
X_data = None
y_data = None
X_list = None
y_list = None


@app.route('/api/train', methods=['POST'])
def train():
    global model, X_data, y_data, X_list, y_list

    data = request.json
    prior_scale = data.get('prior_scale', 1.0)
    noise_scale = data.get('noise_scale', 0.1)
    num_epochs = data.get('num_epochs', 1000)
    lr = data.get('lr', 0.01)

    X_data, y_data, X_list, y_list = generate_data()

    model = BayesianRegression(prior_scale=prior_scale, noise_scale=noise_scale)
    losses = model.train(X_data, y_data, num_epochs=num_epochs, lr=lr)

    return jsonify({
        'success': True,
        'losses': losses[-10:],
        'X': X_list,
        'y': y_list
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    global model

    if model is None:
        return jsonify({'error': 'Model not trained yet'}), 400

    data = request.json
    num_samples = data.get('num_samples', 100)

    X_new = np.linspace(-4, 4, 100)
    X_new_tensor = torch.tensor(X_new, dtype=torch.float32).reshape(-1, 1)

    stats = model.get_posterior_stats(X_new_tensor, num_samples=num_samples)

    return jsonify({
        'success': True,
        'X_new': X_new.tolist(),
        'mean': stats['mean'],
        'std': stats['std'],
        'lower_95': stats['lower_95'],
        'upper_95': stats['upper_95'],
        'samples': stats['samples'],
        'X_data': X_list,
        'y_data': y_list
    })


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('static', path)


if __name__ == '__main__':
    import os
    if not os.path.exists('static'):
        os.makedirs('static')
    app.run(debug=True, host='0.0.0.0', port=5001)
