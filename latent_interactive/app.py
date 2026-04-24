import os
import base64
import io
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import numpy as np
from PIL import Image

from vae_model import VAE

app = Flask(__name__)
CORS(app)

MODEL_DIR = "./models"
DEFAULT_MODEL = None
CURRENT_MODEL = None
CURRENT_Z_DIM = 2


def load_default_model():
    global DEFAULT_MODEL, CURRENT_MODEL, CURRENT_Z_DIM
    
    model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pt')] if os.path.exists(MODEL_DIR) else []
    
    if model_files:
        model_files.sort(reverse=True)
        model_path = os.path.join(MODEL_DIR, model_files[0])
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        
        CURRENT_Z_DIM = checkpoint.get('z_dim', 2)
        CURRENT_MODEL = VAE(
            z_dim=CURRENT_Z_DIM,
            hidden_dim=checkpoint.get('hidden_dim', 400),
            use_cuda=False
        )
        CURRENT_MODEL.load_state_dict(checkpoint['state_dict'])
        CURRENT_MODEL.eval()
        
        DEFAULT_MODEL = CURRENT_MODEL
        print(f"Loaded model: {model_files[0]} with z_dim={CURRENT_Z_DIM}")
        return True
    else:
        print("No pre-trained model found. Using a fresh model for demonstration.")
        CURRENT_Z_DIM = 2
        CURRENT_MODEL = VAE(z_dim=2, hidden_dim=400, use_cuda=False)
        CURRENT_MODEL.eval()
        DEFAULT_MODEL = CURRENT_MODEL
        return False


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('static', path)


@app.route('/api/model_info', methods=['GET'])
def get_model_info():
    return jsonify({
        'z_dim': CURRENT_Z_DIM,
        'status': 'loaded' if CURRENT_MODEL is not None else 'not_loaded'
    })


@app.route('/api/generate', methods=['POST'])
def generate():
    data = request.get_json()
    z = data.get('z', None)
    
    if z is None:
        return jsonify({'error': 'No z vector provided'}), 400
    
    try:
        z = torch.tensor(z, dtype=torch.float32)
        if z.dim() == 1:
            z = z.unsqueeze(0)
        
        if z.shape[1] != CURRENT_Z_DIM:
            return jsonify({'error': f'Expected z dimension {CURRENT_Z_DIM}, got {z.shape[1]}'}), 400
        
        with torch.no_grad():
            generated = CURRENT_MODEL.generate_from_z(z)
        
        img_array = generated.cpu().numpy().reshape(28, 28)
        img_array = (img_array * 255).astype(np.uint8)
        
        img = Image.fromarray(img_array, mode='L')
        buffered = io.BytesIO()
        img.save(buffered, format='PNG')
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return jsonify({
            'image': f'data:image/png;base64,{img_base64}',
            'z': z.cpu().numpy().tolist()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/sample_z', methods=['GET'])
def sample_z():
    try:
        num_samples = request.args.get('num_samples', 1, type=int)
        z = CURRENT_MODEL.sample_z(num_samples)
        return jsonify({
            'z': z.cpu().numpy().tolist(),
            'z_dim': CURRENT_Z_DIM
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/generate_grid', methods=['GET'])
def generate_grid():
    if CURRENT_Z_DIM != 2:
        return jsonify({'error': 'Grid generation is only supported for 2D latent space'}), 400
    
    try:
        grid_size = request.args.get('grid_size', 10, type=int)
        z1_min = request.args.get('z1_min', -3.0, type=float)
        z1_max = request.args.get('z1_max', 3.0, type=float)
        z2_min = request.args.get('z2_min', -3.0, type=float)
        z2_max = request.args.get('z2_max', 3.0, type=float)
        
        grid_images, (z1, z2) = CURRENT_MODEL.generate_grid(
            z1_range=(z1_min, z1_max),
            z2_range=(z2_min, z2_max),
            grid_size=grid_size
        )
        
        grid_array = grid_images.cpu().numpy().reshape(grid_size, grid_size, 28, 28)
        grid_array = np.transpose(grid_array, (0, 2, 1, 3)).reshape(grid_size*28, grid_size*28)
        grid_array = (grid_array * 255).astype(np.uint8)
        
        img = Image.fromarray(grid_array, mode='L')
        buffered = io.BytesIO()
        img.save(buffered, format='PNG')
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return jsonify({
            'image': f'data:image/png;base64,{img_base64}',
            'grid_size': grid_size,
            'z1_range': [z1_min, z1_max],
            'z2_range': [z2_min, z2_max],
            'z1_values': z1.tolist(),
            'z2_values': z2.tolist()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/generate_multiple', methods=['POST'])
def generate_multiple():
    data = request.get_json()
    z_list = data.get('z_list', None)
    fixed_dims = data.get('fixed_dims', {})
    
    if z_list is None:
        return jsonify({'error': 'No z vectors provided'}), 400
    
    try:
        results = []
        for z in z_list:
            z_tensor = torch.tensor(z, dtype=torch.float32)
            
            for dim, value in fixed_dims.items():
                dim_idx = int(dim)
                if 0 <= dim_idx < CURRENT_Z_DIM:
                    z_tensor[dim_idx] = value
            
            if z_tensor.dim() == 1:
                z_tensor = z_tensor.unsqueeze(0)
            
            with torch.no_grad():
                generated = CURRENT_MODEL.generate_from_z(z_tensor)
            
            img_array = generated.cpu().numpy().reshape(28, 28)
            img_array = (img_array * 255).astype(np.uint8)
            
            img = Image.fromarray(img_array, mode='L')
            buffered = io.BytesIO()
            img.save(buffered, format='PNG')
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            results.append({
                'image': f'data:image/png;base64,{img_base64}',
                'z': z_tensor.cpu().numpy().flatten().tolist()
            })
        
        return jsonify({'results': results, 'fixed_dims': fixed_dims})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    load_default_model()
    
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
