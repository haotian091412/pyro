import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.infer.autoguide import AutoNormal
from pyro.optim import Adam
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

torch.set_default_dtype(torch.float32)

current_prior_scale = 1.0
current_noise_scale = 0.1


def create_model(prior_scale, noise_scale):
    def model(X, y=None):
        D = X.shape[1] if len(X.shape) > 1 else 1

        w = pyro.sample("w", dist.Normal(torch.zeros(D), prior_scale * torch.ones(D)).to_event(1))
        b = pyro.sample("b", dist.Normal(0.0, prior_scale))
        sigma = pyro.sample("sigma", dist.HalfNormal(noise_scale))

        mean = torch.matmul(X, w) + b

        with pyro.plate("obs", X.shape[0]):
            pyro.sample("y", dist.Normal(mean, sigma), obs=y)

        return mean
    return model


def generate_data(num_points=50, noise=0.3):
    np.random.seed(42)
    X = np.sort(np.random.uniform(-3, 3, num_points))
    true_w = 1.5
    true_b = 0.5
    y = true_w * X + true_b + noise * np.random.randn(num_points)

    X_tensor = torch.tensor(X, dtype=torch.float32).reshape(-1, 1)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    return X_tensor, y_tensor, X.tolist(), y.tolist()


trained_guide = None
X_data = None
y_data = None
X_list = None
y_list = None


@app.route('/api/train', methods=['POST'])
def train():
    global trained_guide, X_data, y_data, X_list, y_list, current_prior_scale, current_noise_scale

    data = request.json
    prior_scale = data.get('prior_scale', 1.0)
    noise_scale = data.get('noise_scale', 0.1)
    num_epochs = data.get('num_epochs', 1000)
    lr = data.get('lr', 0.01)

    current_prior_scale = prior_scale
    current_noise_scale = noise_scale

    X_data, y_data, X_list, y_list = generate_data()

    model = create_model(prior_scale, noise_scale)

    pyro.clear_param_store()

    guide = AutoNormal(model)

    optim = Adam({"lr": lr})
    elbo = Trace_ELBO()
    svi = SVI(model, guide, optim, loss=elbo)

    losses = []
    for epoch in range(num_epochs):
        loss = svi.step(X_data, y_data)
        losses.append(loss)

    trained_guide = guide

    return jsonify({
        'success': True,
        'losses': losses[-10:],
        'X': X_list,
        'y': y_list
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    global trained_guide, current_prior_scale, current_noise_scale

    if trained_guide is None:
        return jsonify({'error': 'Model not trained yet'}), 400

    data = request.json
    num_samples = data.get('num_samples', 100)

    model = create_model(current_prior_scale, current_noise_scale)

    X_new = np.linspace(-4, 4, 100)
    X_new_tensor = torch.tensor(X_new, dtype=torch.float32).reshape(-1, 1)

    predictive = Predictive(model, guide=trained_guide, num_samples=num_samples)
    samples = predictive(X_new_tensor)
    y_samples = samples["y"]

    mean_pred = y_samples.mean(dim=0)
    std_pred = y_samples.std(dim=0)

    lower_95 = torch.quantile(y_samples, 0.025, dim=0)
    upper_95 = torch.quantile(y_samples, 0.975, dim=0)

    return jsonify({
        'success': True,
        'X_new': X_new.tolist(),
        'mean': mean_pred.detach().numpy().tolist(),
        'std': std_pred.detach().numpy().tolist(),
        'lower_95': lower_95.detach().numpy().tolist(),
        'upper_95': upper_95.detach().numpy().tolist(),
        'samples': y_samples.detach().numpy().tolist(),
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
