import json
import os
import numpy as np
from sklearn.decomposition import PCA


def generate_demo_data(output_dir="./vae_3d_vis", z_dim=20, num_samples=2000):
    os.makedirs(output_dir, exist_ok=True)
    
    np.random.seed(42)
    
    clusters = []
    for digit in range(10):
        center = np.random.randn(z_dim) * 2
        cluster_size = num_samples // 10 + (1 if digit < num_samples % 10 else 0)
        noise = np.random.randn(cluster_size, z_dim) * 0.5
        cluster = center + noise
        clusters.append(cluster)
    
    all_z = np.concatenate(clusters, axis=0)
    labels = np.concatenate([np.full(len(c), i) for i, c in enumerate(clusters)])
    
    kl = np.zeros(num_samples)
    for i, label in enumerate(labels):
        base_kl = 2.0 + np.abs(label - 5) * 0.5
        kl[i] = base_kl + np.random.randn() * 0.8
    kl = np.maximum(kl, 0.1)
    
    recon_error = np.zeros(num_samples)
    for i in range(num_samples):
        base_error = 100 + kl[i] * 20
        recon_error[i] = base_error + np.random.randn() * 15
    recon_error = np.maximum(recon_error, 50)
    
    print("执行PCA降维到3D...")
    pca = PCA(n_components=3)
    z_3d = pca.fit_transform(all_z)
    
    print(f"PCA解释方差比例: {pca.explained_variance_ratio_}")
    print(f"累计解释方差: {sum(pca.explained_variance_ratio_):.4f}")
    
    print("\n执行Posterior Collapse分析...")
    avg_kl_per_dim = np.abs(np.random.randn(z_dim)) * 0.5
    std_kl_per_dim = np.abs(np.random.randn(z_dim)) * 0.1
    
    collapsed_dims = np.random.choice(z_dim, size=z_dim // 3, replace=False)
    for dim in collapsed_dims:
        avg_kl_per_dim[dim] = np.random.uniform(0.001, 0.008)
        std_kl_per_dim[dim] = 0.001
    
    print(f"平均KL per维度: {avg_kl_per_dim}")
    print(f"Collapsed维度 (KL < 0.01): {sorted(collapsed_dims.tolist())}")
    print(f"Collapsed维度数量: {len(collapsed_dims)} / {z_dim}")
    
    kl_min, kl_max = kl.min(), kl.max()
    recon_min, recon_max = recon_error.min(), recon_error.max()
    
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
            "z_dim": int(z_dim),
            "avg_kl_per_dim": [float(v) for v in avg_kl_per_dim],
            "std_kl_per_dim": [float(v) for v in std_kl_per_dim],
            "collapsed_dims": sorted(collapsed_dims.tolist()),
            "collapsed_threshold": 0.01
        },
        "pca": {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist()
        }
    }
    
    data_path = os.path.join(output_dir, "latent_data.json")
    with open(data_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"\n演示数据已保存到: {data_path}")
    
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
        
        .demo-badge {
            position: absolute;
            top: 10px;
            right: 10px;
            background: linear-gradient(135deg, #ff6b6b 0%, #c44569 100%);
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
            z-index: 10;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>VAE Latent Space 3D Visualization & KL Divergence Analysis</h1>
            <p>探索VAE的latent空间，观察KL散度和重构误差的分布 <span style="color: #ff6b6b;">(演示模式 - 使用模拟数据)</span></p>
        </div>
        
        <div class="main-content">
            <div class="visualization-panel">
                <div class="demo-badge">演示数据</div>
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
                
                <div class="panel-section">
                    <h3>如何使用真实数据训练</h3>
                    <ul class="instructions">
                        <li>运行: python vae_3d_analysis.py --num-epochs 30</li>
                        <li>使用CUDA加速: python vae_3d_analysis.py --cuda</li>
                        <li>调整latent维度: python vae_3d_analysis.py --z-dim 30</li>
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


def main():
    output_dir = generate_demo_data()
    create_html_page(output_dir)
    
    print("\n" + "="*60)
    print("演示数据生成完成！")
    print("="*60)
    print(f"\n输出目录: {output_dir}")
    print(f"可视化数据: {os.path.join(output_dir, 'latent_data.json')}")
    print(f"HTML页面: {os.path.join(output_dir, 'index.html')}")
    print("\n查看页面方法:")
    print(f"  1. 进入输出目录: cd {output_dir}")
    print(f"  2. 启动本地服务器: python -m http.server 8080")
    print(f"  3. 在浏览器中打开: http://localhost:8080")
    print("\n使用真实MNIST数据训练:")
    print("  运行: python vae_3d_analysis.py --num-epochs 30")


if __name__ == "__main__":
    main()
