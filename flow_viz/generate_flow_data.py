import json
import numpy as np
from typing import List, Dict, Any


class SimpleFlowGenerator:
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
    
    def generate_base_distribution(self, num_samples: int = 100) -> np.ndarray:
        mean = np.zeros(3)
        cov = np.eye(3) * 2.0
        return np.random.multivariate_normal(mean, cov, num_samples)
    
    def affine_transform(self, x: np.ndarray, shift: np.ndarray, scale: np.ndarray) -> np.ndarray:
        return x * scale + shift
    
    def rotation_transform_3d(self, x: np.ndarray, angle_x: float, angle_y: float, angle_z: float) -> np.ndarray:
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(angle_x), -np.sin(angle_x)],
            [0, np.sin(angle_x), np.cos(angle_x)]
        ])
        
        Ry = np.array([
            [np.cos(angle_y), 0, np.sin(angle_y)],
            [0, 1, 0],
            [-np.sin(angle_y), 0, np.cos(angle_y)]
        ])
        
        Rz = np.array([
            [np.cos(angle_z), -np.sin(angle_z), 0],
            [np.sin(angle_z), np.cos(angle_z), 0],
            [0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        return x @ R.T
    
    def sigmoid_transform(self, x: np.ndarray, scale: float = 6.0) -> np.ndarray:
        return scale * (1.0 / (1.0 + np.exp(-x))) - scale / 2.0
    
    def tanh_transform(self, x: np.ndarray, scale: float = 4.0) -> np.ndarray:
        return scale * np.tanh(x / 1.5)
    
    def shear_transform(self, x: np.ndarray, shear_factor: float = 0.6) -> np.ndarray:
        shear_matrix = np.array([
            [1, shear_factor, 0],
            [0, 1, 0],
            [shear_factor * 0.4, 0, 1]
        ])
        return x @ shear_matrix.T
    
    def scaling_transform(self, x: np.ndarray, factors: np.ndarray) -> np.ndarray:
        return x * factors
    
    def twist_transform(self, x: np.ndarray, strength: float = 0.3) -> np.ndarray:
        result = x.copy()
        for i in range(x.shape[0]):
            z = x[i, 2]
            angle = z * strength
            c, s = np.cos(angle), np.sin(angle)
            result[i, 0] = x[i, 0] * c - x[i, 1] * s
            result[i, 1] = x[i, 0] * s + x[i, 1] * c
        return result
    
    def generate_flow_data(self, num_samples: int = 80, num_layers: int = 5) -> Dict[str, Any]:
        x = self.generate_base_distribution(num_samples)
        
        layers_data = []
        layers_data.append({
            "layer_index": 0,
            "layer_name": "Base Distribution",
            "transform_type": "MultivariateNormal",
            "points": x.tolist()
        })
        
        current_x = x.copy()
        
        transform_functions = [
            {
                "name": "Affine Transform 1",
                "type": "AffineTransform",
                "func": lambda x: self.affine_transform(x, np.array([1.0, -0.8, 0.5]), np.array([1.3, 0.9, 1.2]))
            },
            {
                "name": "Rotation Transform",
                "type": "RotationTransform",
                "func": lambda x: self.rotation_transform_3d(x, 0.4, 0.6, 0.3)
            },
            {
                "name": "Twist Transform",
                "type": "TwistTransform",
                "func": lambda x: self.twist_transform(x, 0.4)
            },
            {
                "name": "Sigmoid Transform",
                "type": "SigmoidTransform",
                "func": lambda x: self.sigmoid_transform(x, 6.0)
            },
            {
                "name": "Shear Transform",
                "type": "ShearTransform",
                "func": lambda x: self.shear_transform(x, 0.5)
            },
            {
                "name": "Tanh Transform",
                "type": "TanhTransform",
                "func": lambda x: self.tanh_transform(x, 4.0)
            },
            {
                "name": "Scaling Transform",
                "type": "ScalingTransform",
                "func": lambda x: self.scaling_transform(x, np.array([0.7, 1.4, 0.8]))
            }
        ]
        
        for i in range(num_layers):
            transform_idx = i % len(transform_functions)
            transform = transform_functions[transform_idx]
            
            current_x = transform["func"](current_x)
            
            layers_data.append({
                "layer_index": i + 1,
                "layer_name": f"Layer_{i+1}: {transform['name']}",
                "transform_type": transform["type"],
                "points": current_x.tolist()
            })
        
        trajectories = []
        for point_idx in range(num_samples):
            trajectory = []
            for layer in layers_data:
                trajectory.append(layer["points"][point_idx])
            trajectories.append(trajectory)
        
        return {
            "num_layers": len(layers_data),
            "num_points": num_samples,
            "base_distribution": "MultivariateNormal (mean=0, cov=2I)",
            "layers": layers_data,
            "trajectories": trajectories
        }


def save_to_json(data: Dict, filename: str):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Data saved to {filename}")


if __name__ == "__main__":
    print("Generating flow transformation data...")
    
    generator = SimpleFlowGenerator(seed=42)
    data = generator.generate_flow_data(num_samples=80, num_layers=5)
    
    output_file = "/Users/haotianma/Documents/gsb_project/solo/6/pyro/flow_viz/flow_data.json"
    save_to_json(data, output_file)
    
    print(f"\nSummary:")
    print(f"  - Number of layers: {data['num_layers']}")
    print(f"  - Number of points: {data['num_points']}")
    print(f"  - Base distribution: {data['base_distribution']}")
    print(f"\nLayers:")
    for layer in data['layers']:
        print(f"  Layer {layer['layer_index']}: {layer['layer_name']}")
