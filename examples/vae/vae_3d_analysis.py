import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from utils.mnist_cached import MNISTCached as MNIST
from utils.mnist_cached import setup_data_loaders


class Encoder(nn.Module):
    def __init__(self, z_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim, z_dim)
        self.fc22 = nn.Linear(hidden_dim, z_dim)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.reshape(-1, 784)
        hidden = self.softplus(self.fc1(x))
        z_loc = self.fc21(hidden)
        z_scale = torch.exp(self.fc22(hidden))
        return z_loc, z_scale


class Decoder(nn.Module):
    def __init__(self, z_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(z_dim, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim, 784)
        self.softplus = nn.Softplus()

    def forward(self, z):
        hidden = self.softplus(self.fc1(z))
        loc_img = torch.sigmoid(self.fc21(hidden))
        return loc_img


class VAE(nn.Module):
    def __init__(self, z_dim=20, hidden_dim=400, use_cuda=False):
        super().__init__()
        self.encoder = Encoder(z_dim, hidden_dim)
        self.decoder = Decoder(z_dim, hidden_dim)

        if use_cuda:
            self.cuda()
        self.use_cuda = use_cuda
        self.z_dim = z_dim

    def model(self, x):
        pyro.module("decoder", self.decoder)
        with pyro.plate("data", x.shape[0]):
            z_loc = torch.zeros(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)
            z_scale = torch.ones(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)
            z = pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))
            loc_img = self.decoder.forward(z)
            pyro.sample(
                "obs",
                dist.Bernoulli(loc_img, validate_args=False).to_event(1),
                obs=x.reshape(-1, 784),
            )
            return loc_img

    def guide(self, x):
        pyro.module("encoder", self.encoder)
        with pyro.plate("data", x.shape[0]):
            z_loc, z_scale = self.encoder.forward(x)
            pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

    def reconstruct_img(self, x):
        z_loc, z_scale = self.encoder(x)
        z = dist.Normal(z_loc, z_scale).sample()
        loc_img = self.decoder(z)
        return loc_img


def compute_kl_per_dim(z_loc, z_scale):
    prior_loc = torch.zeros_like(z_loc)
    prior_scale = torch.ones_like(z_scale)
    
    kl_per_dim = (
        torch.log(prior_scale / z_scale) +
        (z_scale ** 2 + (z_loc - prior_loc) ** 2) / (2 * prior_scale ** 2) -
        0.5
    )
    return kl_per_dim


def compute_reconstruction_error(x, recon_x):
    x_flat = x.reshape(-1, 784)
    recon_flat = recon_x.reshape(-1, 784)
    bce = -torch.sum(
        x_flat * torch.log(recon_flat + 1e-8) +
        (1 - x_flat) * torch.log(1 - recon_flat + 1e-8),
        dim=1
    )
    return bce


def train_vae(args):
    pyro.clear_param_store()

    train_loader, test_loader = setup_data_loaders(
        MNIST, use_cuda=args.cuda, batch_size=256
    )

    vae = VAE(z_dim=args.z_dim, use_cuda=args.cuda)

    adam_args = {"lr": args.learning_rate}
    optimizer = Adam(adam_args)

    elbo = Trace_ELBO()
    svi = SVI(vae.model, vae.guide, optimizer, loss=elbo)

    print("开始训练VAE...")
    for epoch in range(args.num_epochs):
        epoch_loss = 0.0
        for x, _ in train_loader:
            if args.cuda:
                x = x.cuda()
            epoch_loss += svi.step(x)

        normalizer_train = len(train_loader.dataset)
        total_epoch_loss_train = epoch_loss / normalizer_train

        if epoch % 5 == 0:
            print(f"[epoch {epoch:03d}] 平均训练损失: {total_epoch_loss_train:.4f}")

    return vae, test_loader


def analyze_latent_space(vae, test_loader, args):
    print("\n开始分析latent空间...")
    
    vae.eval()
    all_z = []
    all_kl = []
    all_kl_per_dim = []
    all_recon_error = []
    all_labels = []

    with torch.no_grad():
        for x, y in test_loader:
            if args.cuda:
                x = x.cuda()
            
            z_loc, z_scale = vae.encoder(x)
            
            z = dist.Normal(z_loc, z_scale).sample()
            recon_x = vae.decoder(z)
            
            kl_per_dim = compute_kl_per_dim(z_loc, z_scale)
            kl_total = kl_per_dim.sum(dim=1)
            recon_error = compute_reconstruction_error(x, recon_x)
            
            all_z.append(z.cpu().numpy())
            all_kl.append(kl_total.cpu().numpy())
            all_kl_per_dim.append(kl_per_dim.cpu().numpy())
            all_recon_error.append(recon_error.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    all_z = np.concatenate(all_z, axis=0)
    all_kl = np.concatenate(all_kl, axis=0)
    all_kl_per_dim = np.concatenate(all_kl_per_dim, axis=0)
    all_recon_error = np.concatenate(all_recon_error, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    all_labels = np.argmax(all_labels, axis=1)

    print(f"收集了 {all_z.shape[0]} 个样本")
    print(f"Latent维度: {all_z.shape[1]}")
    print(f"KL散度范围: [{all_kl.min():.4f}, {all_kl.max():.4f}]")
    print(f"重构误差范围: [{all_recon_error.min():.4f}, {all_recon_error.max():.4f}]")

    print("\n执行PCA降维到3D...")
    pca = PCA(n_components=3)
    z_3d = pca.fit_transform(all_z)
    
    print(f"PCA解释方差比例: {pca.explained_variance_ratio_}")
    print(f"累计解释方差: {sum(pca.explained_variance_ratio_):.4f}")

    print("\n执行Posterior Collapse分析...")
    avg_kl_per_dim = np.mean(all_kl_per_dim, axis=0)
    std_kl_per_dim = np.std(all_kl_per_dim, axis=0)
    
    collapsed_threshold = 0.01
    collapsed_dims = np.where(avg_kl_per_dim < collapsed_threshold)[0]
    
    print(f"平均KL per维度: {avg_kl_per_dim}")
    print(f"Collapsed维度 (KL < {collapsed_threshold}): {collapsed_dims.tolist()}")
    print(f"Collapsed维度数量: {len(collapsed_dims)} / {vae.z_dim}")

    return {
        "z_3d": z_3d,
        "kl": all_kl,
        "recon_error": all_recon_error,
        "labels": all_labels,
        "avg_kl_per_dim": avg_kl_per_dim,
        "std_kl_per_dim": std_kl_per_dim,
        "collapsed_dims": collapsed_dims.tolist(),
        "z_dim": vae.z_dim,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist()
    }


def save_visualization_data(analysis_data, output_dir="./vae_3d_vis"):
    os.makedirs(output_dir, exist_ok=True)
    
    z_3d = analysis_data["z_3d"]
    kl = analysis_data["kl"]
    recon_error = analysis_data["recon_error"]
    labels = analysis_data["labels"]
    
    kl_min, kl_max = kl.min(), kl.max()
    recon_min, recon_max = recon_error.min(), recon_error.max()
    
    num_samples = len(z_3d)
    sample_indices = np.random.choice(num_samples, min(2000, num_samples), replace=False)
    
    points = []
    for idx in sample_indices:
        points.append({
            "x": float(z_3d[idx, 0]),
            "y": float(z_3d[idx, 1]),
            "z": float(z_3d[idx, 2]),
            "kl": float(kl[idx]),
            "recon_error": float(recon_error[idx]),
            "label": int(labels[idx])
        })
    
    data = {
        "points": points,
        "stats": {
            "kl_min": float(kl_min),
            "kl_max": float(kl_max),
            "recon_min": float(recon_min),
            "recon_max": float(recon_max),
            "total_samples": int(num_samples),
            "displayed_samples": int(len(points))
        },
        "posterior_collapse": {
            "z_dim": int(analysis_data["z_dim"]),
            "avg_kl_per_dim": [float(v) for v in analysis_data["avg_kl_per_dim"]],
            "std_kl_per_dim": [float(v) for v in analysis_data["std_kl_per_dim"]],
            "collapsed_dims": analysis_data["collapsed_dims"],
            "collapsed_threshold": 0.01
        },
        "pca": {
            "explained_variance_ratio": analysis_data["pca_explained_variance"]
        }
    }
    
    data_path = os.path.join(output_dir, "latent_data.json")
    with open(data_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"\n可视化数据已保存到: {data_path}")
    
    return output_dir


def create_html_page(output_dir):
    html_content = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VAE Latent Space 3D Visualization</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #e0e0e0;
            min-height: 100vh;
        }
        
        .container {
            display: flex;
            flex-direction: column;
            height: 100vh;
        }
        
        .header {
            padding: 20px;
            background: rgba(0, 0, 0, 0.3);
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .header h1 {
            color: #00d4ff;
            margin-bottom: 10px;
            font-size: 24px;
        }
        
        .header p {
            color: #888;
            font-size: 14px;
        }
        
        .main-content {
            display: flex;
            flex: 1;
            overflow: hidden;
        }
        
        .visualization-panel {
            flex: 2;
            position: relative;
            background: rgba(0, 0, 0, 0.2);
        }
        
        #canvas-container {
            width: 100%;
            height: 100%;
        }
        
        .info-panel {
            flex: 1;
            display: flex;
            flex-direction: column;
            padding: 20px;
            background: rgba(0, 0, 0, 0.3);
            overflow-y: auto;
            border-left: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .panel-section {
            margin-bottom: 25px;
            padding: 15px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .panel-section h3 {
            color: #00d4ff;
            margin-bottom: 15px;
            font-size: 16px;
            border-bottom: 1px solid rgba(0, 212, 255, 0.3);
            padding-bottom: 8px;
        }
        
        .stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        
        .stat-item {
            background: rgba(0, 0, 0, 0.3);
            padding: 12px;
            border-radius: 6px;
            text-align: center;
        }
        
        .stat-item .label {
            font-size: 11px;
            color: #888;
            margin-bottom: 5px;
        }
        
        .stat-item .value {
            font-size: 18px;
            font-weight: bold;
            color: #00d4ff;
        }
        
        .hover-info {
            position: absolute;
            top: 20px;
            left: 20px;
            background: rgba(0, 0, 0, 0.8);
            padding: 15px;
            border-radius: 8px;
            border: 1px solid #00d4ff;
            display: none;
            z-index: 100;
            min-width: 200px;
        }
        
        .hover-info h4 {
            color: #00d4ff;
            margin-bottom: 10px;
        }
        
        .hover-info .info-row {
            display: flex;
            justify-content: space-between;
            margin: 5px 0;
            font-size: 14px;
        }
        
        .hover-info .info-row .key {
            color: #888;
        }
        
        .hover-info .info-row .val {
            color: #fff;
            font-weight: bold;
        }
        
        .controls {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        
        .control-btn {
            padding: 8px 16px;
            background: linear-gradient(135deg, #00d4ff 0%, #0088aa 100%);
            border: none;
            border-radius: 4px;
            color: #fff;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.3s ease;
        }
        
        .control-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(0, 212, 255, 0.4);
        }
        
        .control-btn.active {
            background: linear-gradient(135deg, #ff6b6b 0%, #c44569 100%);
        }
        
        .color-legend {
            display: flex;
            flex-direction: column;
            gap: 5px;
        }
        
        .color-legend .legend-item {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 12px;
        }
        
        .color-legend .legend-color {
            width: 30px;
            height: 15px;
            border-radius: 3px;
        }
        
        .chart-container {
            width: 100%;
            height: 200px;
            position: relative;
        }
        
        .bar-chart {
            display: flex;
            align-items: flex-end;
            justify-content: space-around;
            height: 150px;
            padding: 10px;
            background: rgba(0, 0, 0, 0.3);
            border-radius: 6px;
        }
        
        .bar-chart .bar {
            width: 15px;
            background: linear-gradient(to top, #00d4ff, #0088aa);
            border-radius: 3px 3px 0 0;
            position: relative;
            transition: all 0.3s ease;
        }
        
        .bar-chart .bar.collapsed {
            background: linear-gradient(to top, #ff6b6b, #c44569);
        }
        
        .bar-chart .bar:hover {
            filter: brightness(1.3);
        }
        
        .bar-chart .bar .tooltip {
            position: absolute;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(0, 0, 0, 0.9);
            padding: 5px 10px;
            border-radius: 4px;
            font-size: 11px;
            white-space: nowrap;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.3s;
            z-index: 10;
        }
        
        .bar-chart .bar:hover .tooltip {
            opacity: 1;
        }
        
        .axis-labels {
            display: flex;
            justify-content: space-between;
            padding: 0 10px;
            font-size: 10px;
            color: #888;
        }
        
        .instructions {
            font-size: 12px;
            color: #888;
            line-height: 1.6;
        }
        
        .instructions li {
            margin: 5px 0;
            padding-left: 15px;
            position: relative;
        }
        
        .instructions li::before {
            content: "•";
            position: absolute;
            left: 0;
            color: #00d4ff;
        }
        
        .loading {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            color: #00d4ff;
            font-size: 18px;
        }
        
        .spinner {
            border: 3px solid rgba(0, 212, 255, 0.3);
            border-top: 3px solid #00d4ff;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>VAE Latent Space 3D Visualization & KL Divergence Analysis</h1>
            <p>探索VAE的latent空间，观察KL散度和重构误差的分布</p>
        </div>
        
        <div class="main-content">
            <div class="visualization-panel">
                <div id="canvas-container">
                    <div class="loading">
                        <div class="spinner"></div>
                        <div>Loading 3D Scene...</div>
                    </div>
                </div>
                <div class="hover-info" id="hover-info">
                    <h4>样本信息</h4>
                    <div class="info-row">
                        <span class="key">样本索引:</span>
                        <span class="val" id="info-index">-</span>
                    </div>
                    <div class="info-row">
                        <span class="key">数字标签:</span>
                        <span class="val" id="info-label">-</span>
                    </div>
                    <div class="info-row">
                        <span class="key">KL散度:</span>
                        <span class="val" id="info-kl">-</span>
                    </div>
                    <div class="info-row">
                        <span class="key">重构误差:</span>
                        <span class="val" id="info-recon">-</span>
                    </div>
                </div>
            </div>
            
            <div class="info-panel">
                <div class="panel-section">
                    <h3>控制选项</h3>
                    <div class="controls">
                        <button class="control-btn active" id="btn-auto-rotate">自动旋转</button>
                        <button class="control-btn" id="btn-highlight-kl">高亮高KL</button>
                        <button class="control-btn" id="btn-reset-view">重置视角</button>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h3>统计信息</h3>
                    <div class="stat-grid">
                        <div class="stat-item">
                            <div class="label">总样本数</div>
                            <div class="value" id="stat-total">-</div>
                        </div>
                        <div class="stat-item">
                            <div class="label">显示样本</div>
                            <div class="value" id="stat-displayed">-</div>
                        </div>
                        <div class="stat-item">
                            <div class="label">平均KL</div>
                            <div class="value" id="stat-avg-kl">-</div>
                        </div>
                        <div class="stat-item">
                            <div class="label">平均重构误差</div>
                            <div class="value" id="stat-avg-recon">-</div>
                        </div>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h3>颜色图例 (KL散度)</h3>
                    <div class="color-legend" id="kl-legend">
                    </div>
                </div>
                
                <div class="panel-section">
                    <h3>Posterior Collapse 分析</h3>
                    <div class="stat-grid" style="margin-bottom: 15px;">
                        <div class="stat-item">
                            <div class="label">Latent维度</div>
                            <div class="value" id="stat-z-dim">-</div>
                        </div>
                        <div class="stat-item">
                            <div class="label">Collapsed维度</div>
                            <div class="value" id="stat-collapsed" style="color: #ff6b6b;">-</div>
                        </div>
                    </div>
                    <div class="chart-container">
                        <div class="bar-chart" id="kl-chart">
                        </div>
                        <div class="axis-labels">
                            <span>维度 0</span>
                            <span>维度 ...</span>
                        </div>
                    </div>
                    <p style="font-size: 11px; color: #888; margin-top: 10px;">
                        红色柱状图表示KL散度接近0的维度（可能发生posterior collapse）
                    </p>
                </div>
                
                <div class="panel-section">
                    <h3>操作说明</h3>
                    <ul class="instructions">
                        <li>鼠标左键拖拽：旋转视角</li>
                        <li>鼠标滚轮：缩放</li>
                        <li>鼠标右键拖拽：平移</li>
                        <li>悬停在点上：查看详细信息</li>
                        <li>点的大小：重构误差（越大误差越大）</li>
                        <li>点的颜色：KL散度（蓝→红，值越高）</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
        let scene, camera, renderer, points, raycaster, mouse;
        let autoRotate = true;
        let highlightHighKL = false;
        let data = null;
        let pointMeshes = [];
        let originalColors = [];
        
        async function init() {
            const container = document.getElementById('canvas-container');
            
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x0a0a1a);
            
            const aspect = container.clientWidth / container.clientHeight;
            camera = new THREE.PerspectiveCamera(60, aspect, 0.1, 1000);
            camera.position.set(0, 0, 15);
            
            renderer = new THREE.WebGLRenderer({ antialias: true });
            renderer.setSize(container.clientWidth, container.clientHeight);
            renderer.setPixelRatio(window.devicePixelRatio);
            container.innerHTML = '';
            container.appendChild(renderer.domElement);
            
            const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
            scene.add(ambientLight);
            
            const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
            directionalLight.position.set(10, 10, 10);
            scene.add(directionalLight);
            
            const axesHelper = new THREE.AxesHelper(5);
            scene.add(axesHelper);
            
            const gridHelper = new THREE.GridHelper(20, 20, 0x333333, 0x222222);
            gridHelper.rotation.x = Math.PI / 2;
            scene.add(gridHelper);
            
            raycaster = new THREE.Raycaster();
            mouse = new THREE.Vector2();
            
            await loadData();
            setupControls();
            setupEventListeners();
            animate();
        }
        
        async function loadData() {
            try {
                const response = await fetch('latent_data.json');
                data = await response.json();
                createPoints();
                updateStats();
                createKLChart();
                createKLLegend();
            } catch (error) {
                console.error('Error loading data:', error);
                document.querySelector('.loading').innerHTML = 'Error loading data. Please check latent_data.json exists.';
            }
        }
        
        function klToColor(klValue, klMin, klMax) {
            const normalized = (klValue - klMin) / (klMax - klMin);
            const clamped = Math.max(0, Math.min(1, normalized));
            
            const r = Math.floor(clamped * 255);
            const g = Math.floor((1 - clamped) * 150);
            const b = Math.floor((1 - clamped) * 255);
            
            return new THREE.Color(r / 255, g / 255, b / 255);
        }
        
        function reconToSize(reconValue, reconMin, reconMax) {
            const normalized = (reconValue - reconMin) / (reconMax - reconMin);
            const clamped = Math.max(0, Math.min(1, normalized));
            return 0.05 + clamped * 0.15;
        }
        
        function createPoints() {
            const points = data.points;
            const klMin = data.stats.kl_min;
            const klMax = data.stats.kl_max;
            const reconMin = data.stats.recon_min;
            const reconMax = data.stats.recon_max;
            
            const geometry = new THREE.BufferGeometry();
            const positions = [];
            const colors = [];
            const sizes = [];
            
            points.forEach((point, index) => {
                positions.push(point.x, point.y, point.z);
                
                const color = klToColor(point.kl, klMin, klMax);
                colors.push(color.r, color.g, color.b);
                originalColors.push(new THREE.Color(color.r, color.g, color.b));
                
                const size = reconToSize(point.recon_error, reconMin, reconMax);
                sizes.push(size);
            });
            
            geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
            geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
            geometry.setAttribute('size', new THREE.Float32BufferAttribute(sizes, 1));
            
            const material = new THREE.PointsMaterial({
                size: 0.1,
                vertexColors: true,
                sizeAttenuation: true,
                transparent: true,
                opacity: 0.8
            });
            
            const pointsMesh = new THREE.Points(geometry, material);
            scene.add(pointsMesh);
            pointMeshes = pointsMesh;
        }
        
        function updateStats() {
            document.getElementById('stat-total').textContent = data.stats.total_samples;
            document.getElementById('stat-displayed').textContent = data.stats.displayed_samples;
            
            const klValues = data.points.map(p => p.kl);
            const reconValues = data.points.map(p => p.recon_error);
            
            const avgKL = klValues.reduce((a, b) => a + b, 0) / klValues.length;
            const avgRecon = reconValues.reduce((a, b) => a + b, 0) / reconValues.length;
            
            document.getElementById('stat-avg-kl').textContent = avgKL.toFixed(2);
            document.getElementById('stat-avg-recon').textContent = avgRecon.toFixed(2);
            
            document.getElementById('stat-z-dim').textContent = data.posterior_collapse.z_dim;
            document.getElementById('stat-collapsed').textContent = data.posterior_collapse.collapsed_dims.length;
        }
        
        function createKLChart() {
            const chart = document.getElementById('kl-chart');
            const avgKL = data.posterior_collapse.avg_kl_per_dim;
            const collapsedDims = new Set(data.posterior_collapse.collapsed_dims);
            const maxKL = Math.max(...avgKL, 0.1);
            
            chart.innerHTML = '';
            
            avgKL.forEach((kl, index) => {
                const height = Math.max((kl / maxKL) * 130, 5);
                const bar = document.createElement('div');
                bar.className = 'bar' + (collapsedDims.has(index) ? ' collapsed' : '');
                bar.style.height = height + 'px';
                bar.title = `维度 ${index}: KL = ${kl.toFixed(4)}`;
                
                const tooltip = document.createElement('div');
                tooltip.className = 'tooltip';
                tooltip.textContent = `维度 ${index}: KL = ${kl.toFixed(4)}`;
                bar.appendChild(tooltip);
                
                chart.appendChild(bar);
            });
        }
        
        function createKLLegend() {
            const legend = document.getElementById('kl-legend');
            const klMin = data.stats.kl_min;
            const klMax = data.stats.kl_max;
            
            const steps = [0, 0.25, 0.5, 0.75, 1];
            
            legend.innerHTML = '';
            
            steps.forEach((step, index) => {
                const klValue = klMin + step * (klMax - klMin);
                const color = klToColor(klValue, klMin, klMax);
                
                const item = document.createElement('div');
                item.className = 'legend-item';
                
                const colorBox = document.createElement('div');
                colorBox.className = 'legend-color';
                colorBox.style.background = `rgb(${Math.floor(color.r * 255)}, ${Math.floor(color.g * 255)}, ${Math.floor(color.b * 255)})`;
                
                const label = document.createElement('span');
                label.textContent = index === 0 ? `低 (${klValue.toFixed(2)})` : 
                                   index === steps.length - 1 ? `高 (${klValue.toFixed(2)})` :
                                   klValue.toFixed(2);
                
                item.appendChild(colorBox);
                item.appendChild(label);
                legend.appendChild(item);
            });
        }
        
        function setupControls() {
            const btnAutoRotate = document.getElementById('btn-auto-rotate');
            const btnHighlightKL = document.getElementById('btn-highlight-kl');
            const btnResetView = document.getElementById('btn-reset-view');
            
            btnAutoRotate.addEventListener('click', () => {
                autoRotate = !autoRotate;
                btnAutoRotate.classList.toggle('active', autoRotate);
            });
            
            btnHighlightKL.addEventListener('click', () => {
                highlightHighKL = !highlightHighKL;
                btnHighlightKL.classList.toggle('active', highlightHighKL);
                updatePointColors();
            });
            
            btnResetView.addEventListener('click', () => {
                camera.position.set(0, 0, 15);
                camera.lookAt(0, 0, 0);
            });
        }
        
        function updatePointColors() {
            if (!pointMeshes) return;
            
            const colors = pointMeshes.geometry.attributes.color.array;
            const klValues = data.points.map(p => p.kl);
            const klThreshold = data.stats.kl_min + (data.stats.kl_max - data.stats.kl_min) * 0.7;
            
            for (let i = 0; i < klValues.length; i++) {
                if (highlightHighKL) {
                    if (klValues[i] > klThreshold) {
                        colors[i * 3] = 1;
                        colors[i * 3 + 1] = 0.2;
                        colors[i * 3 + 2] = 0.2;
                    } else {
                        colors[i * 3] = originalColors[i].r * 0.3;
                        colors[i * 3 + 1] = originalColors[i].g * 0.3;
                        colors[i * 3 + 2] = originalColors[i].b * 0.3;
                    }
                } else {
                    colors[i * 3] = originalColors[i].r;
                    colors[i * 3 + 1] = originalColors[i].g;
                    colors[i * 3 + 2] = originalColors[i].b;
                }
            }
            
            pointMeshes.geometry.attributes.color.needsUpdate = true;
        }
        
        function setupEventListeners() {
            const container = document.getElementById('canvas-container');
            const hoverInfo = document.getElementById('hover-info');
            
            let isDragging = false;
            let previousMousePosition = { x: 0, y: 0 };
            let cameraTheta = 0;
            let cameraPhi = 0;
            let cameraRadius = 15;
            
            container.addEventListener('mousedown', (e) => {
                if (e.button === 0) {
                    isDragging = true;
                    previousMousePosition = { x: e.clientX, y: e.clientY };
                }
            });
            
            container.addEventListener('mousemove', (e) => {
                const rect = container.getBoundingClientRect();
                mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
                
                if (isDragging) {
                    const deltaX = e.clientX - previousMousePosition.x;
                    const deltaY = e.clientY - previousMousePosition.y;
                    
                    cameraTheta -= deltaX * 0.01;
                    cameraPhi = Math.max(-Math.PI / 2.1, Math.min(Math.PI / 2.1, cameraPhi + deltaY * 0.01));
                    
                    updateCameraPosition();
                    previousMousePosition = { x: e.clientX, y: e.clientY };
                }
                
                checkHover(e);
            });
            
            container.addEventListener('mouseup', () => {
                isDragging = false;
            });
            
            container.addEventListener('mouseleave', () => {
                isDragging = false;
                hoverInfo.style.display = 'none';
            });
            
            container.addEventListener('wheel', (e) => {
                e.preventDefault();
                cameraRadius = Math.max(5, Math.min(50, cameraRadius + e.deltaY * 0.01));
                updateCameraPosition();
            });
            
            function updateCameraPosition() {
                camera.position.x = cameraRadius * Math.sin(cameraTheta) * Math.cos(cameraPhi);
                camera.position.y = cameraRadius * Math.sin(cameraPhi);
                camera.position.z = cameraRadius * Math.cos(cameraTheta) * Math.cos(cameraPhi);
                camera.lookAt(0, 0, 0);
            }
            
            window.addEventListener('resize', () => {
                const aspect = container.clientWidth / container.clientHeight;
                camera.aspect = aspect;
                camera.updateProjectionMatrix();
                renderer.setSize(container.clientWidth, container.clientHeight);
            });
        }
        
        function checkHover(e) {
            if (!pointMeshes) return;
            
            const hoverInfo = document.getElementById('hover-info');
            
            raycaster.setFromCamera(mouse, camera);
            const intersects = raycaster.intersectObject(pointMeshes);
            
            if (intersects.length > 0) {
                const index = intersects[0].index;
                const point = data.points[index];
                
                document.getElementById('info-index').textContent = index;
                document.getElementById('info-label').textContent = point.label;
                document.getElementById('info-kl').textContent = point.kl.toFixed(4);
                document.getElementById('info-recon').textContent = point.recon_error.toFixed(4);
                
                hoverInfo.style.display = 'block';
                hoverInfo.style.left = (e.clientX - document.querySelector('.visualization-panel').getBoundingClientRect().left + 20) + 'px';
                hoverInfo.style.top = (e.clientY - document.querySelector('.visualization-panel').getBoundingClientRect().top + 20) + 'px';
            } else {
                hoverInfo.style.display = 'none';
            }
        }
        
        function animate() {
            requestAnimationFrame(animate);
            
            if (autoRotate) {
                scene.rotation.y += 0.005;
            }
            
            renderer.render(scene, camera);
        }
        
        init();
    </script>
</body>
</html>'''
    
    html_path = os.path.join(output_dir, "index.html")
    with open(html_path, "w") as f:
        f.write(html_content)
    
    print(f"HTML页面已保存到: {html_path}")


def main(args):
    vae, test_loader = train_vae(args)
    
    analysis_data = analyze_latent_space(vae, test_loader, args)
    
    output_dir = save_visualization_data(analysis_data, args.output_dir)
    
    create_html_page(output_dir)
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print(f"\n输出目录: {output_dir}")
    print(f"可视化数据: {os.path.join(output_dir, 'latent_data.json')}")
    print(f"HTML页面: {os.path.join(output_dir, 'index.html')}")
    print("\n使用方法:")
    print(f"  1. 进入输出目录: cd {output_dir}")
    print(f"  2. 启动本地服务器: python -m http.server 8080")
    print(f"  3. 在浏览器中打开: http://localhost:8080")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAE Latent Space 3D Analysis")
    parser.add_argument("-n", "--num-epochs", default=30, type=int)
    parser.add_argument("-lr", "--learning-rate", default=1e-3, type=float)
    parser.add_argument("--cuda", action="store_true", default=False)
    parser.add_argument("--z-dim", default=20, type=int, help="Latent space dimension")
    parser.add_argument("--output-dir", default="./vae_3d_vis", type=str)
    
    args = parser.parse_args()
    main(args)
