import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEVICE, INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, TRAIN_RANGE, NUM_TRAIN_SAMPLES, BATCH_SIZE, EPOCHS, LEARNING_RATE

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

def generate_data():
    np.random.seed(42)
    x = np.random.uniform(TRAIN_RANGE[0], TRAIN_RANGE[1], NUM_TRAIN_SAMPLES)
    noise = np.random.normal(0, 0.1, NUM_TRAIN_SAMPLES)
    y = np.sin(x) + 0.5 * np.sin(2 * x) + noise
    return torch.FloatTensor(x).reshape(-1, 1), torch.FloatTensor(y).reshape(-1, 1)

def train_nn():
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
    
    return model

def predict(model, x):
    model.eval()
    with torch.no_grad():
        x_tensor = torch.FloatTensor([x]).reshape(-1, 1).to(DEVICE)
        prediction = model(x_tensor)
        return prediction.item()

if __name__ == "__main__":
    model = train_nn()
    model_path = os.path.join(os.path.dirname(__file__), "nn_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"NN model saved to {model_path}")
