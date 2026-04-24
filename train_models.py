import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys

import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.optim import Adam

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_DIM = 1
HIDDEN_DIM = 64
OUTPUT_DIM = 1
TRAIN_RANGE = (-3.0, 3.0)
NUM_TRAIN_SAMPLES = 1000
BATCH_SIZE = 32
EPOCHS = 500
LEARNING_RATE = 1e-3
NUM_SAMPLES = 100

COMPARISON_DIR = os.path.join(os.path.dirname(__file__), "comparison_system")
MODELS_DIR = os.path.join(COMPARISON_DIR, "models")

def generate_data():
    np.random.seed(42)
    x = np.random.uniform(TRAIN_RANGE[0], TRAIN_RANGE[1], NUM_TRAIN_SAMPLES)
    noise = np.random.normal(0, 0.1, NUM_TRAIN_SAMPLES)
    y = np.sin(x) + 0.5 * np.sin(2 * x) + noise
    return torch.FloatTensor(x).reshape(-1, 1), torch.FloatTensor(y).reshape(-1, 1)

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

def train_nn():
    print("=" * 50)
    print("Training Simple Neural Network...")
    print("=" * 50)
    
    model = SimpleNN().to(DEVICE)
    x_train, y_train = generate_data()
    dataset = TensorDataset(x_train, y_train)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss/len(dataloader):.6f}")
    
    model_path = os.path.join(MODELS_DIR, "nn_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"NN model saved to {model_path}")
    return model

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
        
        with pyro.plate("data", x_data.shape[0]):
            pyro.sample("obs", dist.Normal(mean.squeeze(-1), sigma).to_event(1), 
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

def train_pyro():
    print("\n" + "=" * 50)
    print("Training Pyro Bayesian Neural Network...")
    print("=" * 50)
    
    pyro.clear_param_store()
    bnn = BayesianNN()
    
    x_train, y_train = generate_data()
    
    optimizer = Adam({"lr": LEARNING_RATE})
    svi = SVI(bnn.model, bnn.guide, optimizer, loss=Trace_ELBO())
    
    num_batches = NUM_TRAIN_SAMPLES // BATCH_SIZE
    
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        indices = torch.randperm(NUM_TRAIN_SAMPLES)
        
        for i in range(num_batches):
            batch_indices = indices[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
            x_batch = x_train[batch_indices]
            y_batch = y_train[batch_indices]
            
            loss = svi.step(x_batch, y_batch)
            epoch_loss += loss
        
        if (epoch + 1) % 100 == 0:
            avg_loss = epoch_loss / NUM_TRAIN_SAMPLES
            print(f"Epoch [{epoch+1}/{EPOCHS}], ELBO Loss: {avg_loss:.6f}")
    
    param_store = pyro.get_param_store()
    params_path = os.path.join(MODELS_DIR, "pyro_params.pkl")
    param_store.save(params_path)
    print(f"Pyro params saved to {params_path}")
    
    print("\nTesting prediction:")
    x_test = 0.0
    x_tensor = torch.FloatTensor([x_test]).reshape(-1, 1)
    predictive = Predictive(bnn.model, guide=bnn.guide, num_samples=10)
    samples = predictive(x_tensor)
    samples_np = samples["obs"].cpu().numpy().flatten()
    print(f"Input x={x_test}, Samples: {samples_np}")
    print(f"Mean: {np.mean(samples_np):.4f}, Std: {np.std(samples_np):.4f}")
    
    return bnn

if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    train_nn()
    train_pyro()
    
    print("\n" + "=" * 50)
    print("Training complete!")
    print("=" * 50)
