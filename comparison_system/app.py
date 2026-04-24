from flask import Flask, request, jsonify, render_template
import torch
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.nn_model import SimpleNN, predict
from models.pyro_model import BayesianNN, predict_samples, load_pyro_params
from config import TRAIN_RANGE, NUM_SAMPLES

app = Flask(__name__)

nn_model = None
pyro_model = None

def load_models():
    global nn_model, pyro_model
    
    nn_model = SimpleNN()
    nn_model_path = os.path.join(os.path.dirname(__file__), "models", "nn_model.pth")
    if os.path.exists(nn_model_path):
        nn_model.load_state_dict(torch.load(nn_model_path, map_location="cpu"))
        print(f"NN model loaded from {nn_model_path}")
    else:
        print(f"Warning: NN model not found at {nn_model_path}")
    
    pyro_model = BayesianNN()
    if not load_pyro_params():
        print("Warning: Pyro params not found")
    
    print("Models loaded successfully")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    data = request.json
    x = data.get('x', 0.0)
    
    is_ood = x < TRAIN_RANGE[0] or x > TRAIN_RANGE[1]
    
    nn_prediction = None
    if nn_model is not None:
        nn_prediction = predict(nn_model, x)
    
    pyro_samples = None
    if pyro_model is not None:
        pyro_samples = predict_samples(pyro_model, x, num_samples=NUM_SAMPLES).tolist()
    
    stats = None
    if pyro_samples:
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
        'pyro_samples': pyro_samples,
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
    app.run(debug=True, host='0.0.0.0', port=5000)
