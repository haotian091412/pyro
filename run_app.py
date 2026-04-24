import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify, render_template

import pyro
import pyro.distributions as dist
from pyro.infer import Predictive

app = Flask(__name__, 
            template_folder=os.path.join(os.path.dirname(__file__), 'comparison_system', 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), 'comparison_system', 'static'))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_DIM = 1
HIDDEN_DIM = 64
OUTPUT_DIM = 1
TRAIN_RANGE = (-3.0, 3.0)
NUM_SAMPLES = 100

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'comparison_system', 'models')

nn_model = None
pyro_model = None

class SimpleNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM):
        super(SimpleNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.network(x)

class BayesianNN:
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
    
    def model(self, x_data, y_data=None):
        w1_mean = torch.zeros(self.input_dim, self.hidden_dim)
        w1_std = torch.ones(self.input_dim, self.hidden_dim)
        b1_mean = torch.zeros(self.hidden_dim)
        b1_std = torch.ones(self.hidden_dim)
        
        w2_mean = torch.zeros(self.hidden_dim, self.hidden_dim)
        w2_std = torch.ones(self.hidden_dim, self.hidden_dim)
        b2_mean = torch.zeros(self.hidden_dim)
        b2_std = torch.ones(self.hidden_dim)
        
        w3_mean = torch.zeros(self.hidden_dim, self.output_dim)
        w3_std = torch.ones(self.hidden_dim, self.output_dim)
        b3_mean = torch.zeros(self.output_dim)
        b3_std = torch.ones(self.output_dim)
        
        w1 = pyro.sample("w1", dist.Normal(w1_mean, w1_std).to_event(2))
        b1 = pyro.sample("b1", dist.Normal(b1_mean, b1_std).to_event(1))
        w2 = pyro.sample("w2", dist.Normal(w2_mean, w2_std).to_event(2))
        b2 = pyro.sample("b2", dist.Normal(b2_mean, b2_std).to_event(1))
        w3 = pyro.sample("w3", dist.Normal(w3_mean, w3_std).to_event(2))
        b3 = pyro.sample("b3", dist.Normal(b3_mean, b3_std).to_event(1))
        
        hidden1 = torch.relu(x_data @ w1 + b1)
        hidden2 = torch.relu(hidden1 @ w2 + b2)
        mean = hidden2 @ w3 + b3
        
        sigma = pyro.sample("sigma", dist.LogNormal(0.0, 1.0))
        
        mean = mean.squeeze(-1)
        with pyro.plate("data", x_data.shape[0]):
            pyro.sample("obs", dist.Normal(mean, sigma), 
                        obs=y_data.squeeze(-1) if y_data is not None else None)
    
    def guide(self, x_data, y_data=None):
        w1_loc = pyro.param("w1_loc", torch.randn(self.input_dim, self.hidden_dim) * 0.1)
        w1_scale = pyro.param("w1_scale", torch.ones(self.input_dim, self.hidden_dim) * 0.1,
                             constraint=dist.constraints.positive)
        b1_loc = pyro.param("b1_loc", torch.zeros(self.hidden_dim))
        b1_scale = pyro.param("b1_scale", torch.ones(self.hidden_dim) * 0.1,
                             constraint=dist.constraints.positive)
        
        w2_loc = pyro.param("w2_loc", torch.randn(self.hidden_dim, self.hidden_dim) * 0.1)
        w2_scale = pyro.param("w2_scale", torch.ones(self.hidden_dim, self.hidden_dim) * 0.1,
                             constraint=dist.constraints.positive)
        b2_loc = pyro.param("b2_loc", torch.zeros(self.hidden_dim))
        b2_scale = pyro.param("b2_scale", torch.ones(self.hidden_dim) * 0.1,
                             constraint=dist.constraints.positive)
        
        w3_loc = pyro.param("w3_loc", torch.randn(self.hidden_dim, self.output_dim) * 0.1)
        w3_scale = pyro.param("w3_scale", torch.ones(self.hidden_dim, self.output_dim) * 0.1,
                             constraint=dist.constraints.positive)
        b3_loc = pyro.param("b3_loc", torch.zeros(self.output_dim))
        b3_scale = pyro.param("b3_scale", torch.ones(self.output_dim) * 0.1,
                             constraint=dist.constraints.positive)
        
        sigma_loc = pyro.param("sigma_loc", torch.tensor(0.0))
        sigma_scale = pyro.param("sigma_scale", torch.tensor(0.1),
                                 constraint=dist.constraints.positive)
        
        pyro.sample("w1", dist.Normal(w1_loc, w1_scale).to_event(2))
        pyro.sample("b1", dist.Normal(b1_loc, b1_scale).to_event(1))
        pyro.sample("w2", dist.Normal(w2_loc, w2_scale).to_event(2))
        pyro.sample("b2", dist.Normal(b2_loc, b2_scale).to_event(1))
        pyro.sample("w3", dist.Normal(w3_loc, w3_scale).to_event(2))
        pyro.sample("b3", dist.Normal(b3_loc, b3_scale).to_event(1))
        pyro.sample("sigma", dist.LogNormal(sigma_loc, sigma_scale))

def load_models():
    global nn_model, pyro_model
    
    print("Loading models...")
    
    nn_model = SimpleNN()
    nn_model_path = os.path.join(MODELS_DIR, "nn_model.pth")
    if os.path.exists(nn_model_path):
        nn_model.load_state_dict(torch.load(nn_model_path, map_location="cpu"))
        nn_model.eval()
        print(f"NN model loaded from {nn_model_path}")
    else:
        print(f"Warning: NN model not found at {nn_model_path}")
    
    pyro.clear_param_store()
    pyro_model = BayesianNN()
    pyro_params_path = os.path.join(MODELS_DIR, "pyro_params.pkl")
    if os.path.exists(pyro_params_path):
        param_store = pyro.get_param_store()
        param_store.load(pyro_params_path)
        print(f"Pyro params loaded from {pyro_params_path}")
    else:
        print(f"Warning: Pyro params not found at {pyro_params_path}")
        print("Training new models...")
        train_and_save()
    
    print("Models loaded successfully!")

def predict_nn(x):
    if nn_model is None:
        return None
    with torch.no_grad():
        x_tensor = torch.FloatTensor([x]).reshape(-1, 1)
        prediction = nn_model(x_tensor)
        return prediction.item()

def predict_pyro(x, num_samples=NUM_SAMPLES):
    if pyro_model is None:
        return None
    x_tensor = torch.FloatTensor([x]).reshape(-1, 1)
    predictive = Predictive(pyro_model.model, guide=pyro_model.guide, num_samples=num_samples)
    samples = predictive(x_tensor)
    return samples["obs"].cpu().numpy().flatten()

import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pyro.optim import Adam
from pyro.infer import SVI, Trace_ELBO

def generate_data():
    np.random.seed(42)
    x = np.random.uniform(TRAIN_RANGE[0], TRAIN_RANGE[1], 1000)
    noise = np.random.normal(0, 0.1, 1000)
    y = np.sin(x) + 0.5 * np.sin(2 * x) + noise
    return torch.FloatTensor(x).reshape(-1, 1), torch.FloatTensor(y).reshape(-1, 1)

def train_and_save():
    global nn_model, pyro_model
    
    print("\n" + "=" * 50)
    print("Training Simple Neural Network...")
    print("=" * 50)
    
    nn_model = SimpleNN().to(DEVICE)
    x_train, y_train = generate_data()
    dataset = TensorDataset(x_train, y_train)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(nn_model.parameters(), lr=1e-3)
    
    for epoch in range(500):
        total_loss = 0
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = nn_model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/500], Loss: {total_loss/len(dataloader):.6f}")
    
    nn_model.eval()
    nn_model_path = os.path.join(MODELS_DIR, "nn_model.pth")
    torch.save(nn_model.state_dict(), nn_model_path)
    print(f"NN model saved to {nn_model_path}")
    
    print("\n" + "=" * 50)
    print("Training Pyro Bayesian Neural Network...")
    print("=" * 50)
    
    pyro.clear_param_store()
    pyro_model = BayesianNN()
    
    x_train, y_train = generate_data()
    
    optimizer = Adam({"lr": 1e-3})
    svi = SVI(pyro_model.model, pyro_model.guide, optimizer, loss=Trace_ELBO())
    
    num_batches = 1000 // 32
    
    for epoch in range(500):
        epoch_loss = 0.0
        indices = torch.randperm(1000)
        
        for i in range(num_batches):
            batch_indices = indices[i * 32:(i + 1) * 32]
            x_batch = x_train[batch_indices]
            y_batch = y_train[batch_indices]
            loss = svi.step(x_batch, y_batch)
            epoch_loss += loss
        
        if (epoch + 1) % 100 == 0:
            avg_loss = epoch_loss / 1000
            print(f"Epoch [{epoch+1}/500], ELBO Loss: {avg_loss:.6f}")
    
    param_store = pyro.get_param_store()
    params_path = os.path.join(MODELS_DIR, "pyro_params.pkl")
    param_store.save(params_path)
    print(f"Pyro params saved to {params_path}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    data = request.json
    x = data.get('x', 0.0)
    
    is_ood = x < TRAIN_RANGE[0] or x > TRAIN_RANGE[1]
    
    nn_prediction = predict_nn(x)
    pyro_samples = predict_pyro(x)
    
    stats = None
    if pyro_samples is not None:
        samples_array = np.array(pyro_samples)
        stats = {
            'mean': float(np.mean(samples_array)),
            'std': float(np.std(samples_array)),
            'min': float(np.min(samples_array)),
            'max': float(np.max(samples_array)),
            'median': float(np.median(samples_array))
        }
    
    return jsonify({
        'input': x,
        'is_ood': is_ood,
        'nn_prediction': nn_prediction,
        'pyro_samples': pyro_samples.tolist() if pyro_samples is not None else None,
        'pyro_stats': stats,
        'train_range': TRAIN_RANGE,
        'num_samples': NUM_SAMPLES
    })

@app.route('/get_presets')
def get_presets():
    presets = [
        {'name': '训练区内 - 左', 'value': TRAIN_RANGE[0] * 0.5, 'type': 'in_distribution'},
        {'name': '训练区内 - 中', 'value': 0.0, 'type': 'in_distribution'},
        {'name': '训练区内 - 右', 'value': TRAIN_RANGE[1] * 0.5, 'type': 'in_distribution'},
        {'name': 'OOD - 远左', 'value': TRAIN_RANGE[0] * 2.0, 'type': 'ood'},
        {'name': 'OOD - 远右', 'value': TRAIN_RANGE[1] * 2.0, 'type': 'ood'},
        {'name': '边界附近', 'value': TRAIN_RANGE[0] * 0.9, 'type': 'boundary'},
    ]
    return jsonify({
        'presets': presets,
        'train_range': TRAIN_RANGE
    })

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'nn_loaded': nn_model is not None, 'pyro_loaded': pyro_model is not None})

if __name__ == '__main__':
    load_models()
    print("\nStarting Flask server on http://localhost:8080")
    app.run(debug=True, host='0.0.0.0', port=8080)
