class ParticleVisualizer {
    constructor() {
        this.canvas = document.getElementById('canvas');
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = { isDragging: false, lastX: 0, lastY: 0 };
        
        this.particles = null;
        this.trajectories = [];
        this.targetDistribution = null;
        this.mechanismIndicators = [];
        
        this.data = null;
        this.currentIteration = 0;
        this.isPlaying = false;
        this.animationSpeed = 1.0;
        this.lastFrameTime = 0;
        
        this.colorMode = 'weight';
        this.sizeMode = 'weight';
        this.showTrajectories = true;
        this.showTarget = true;
        this.showMechanisms = true;
        
        this.init();
        this.setupEventListeners();
        this.animate();
    }
    
    init() {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x1a1a2e);
        
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        
        this.camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
        this.camera.position.set(10, 8, 10);
        this.camera.lookAt(0, 0, 0);
        
        this.renderer = new THREE.WebGLRenderer({
            canvas: this.canvas,
            antialias: true
        });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(window.devicePixelRatio);
        
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
        this.scene.add(ambientLight);
        
        const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
        directionalLight.position.set(10, 20, 10);
        this.scene.add(directionalLight);
        
        const gridHelper = new THREE.GridHelper(20, 20, 0x444466, 0x2a2a4a);
        this.scene.add(gridHelper);
        
        const axesHelper = new THREE.AxesHelper(5);
        this.scene.add(axesHelper);
        
        this.addDemoParticles();
    }
    
    addDemoParticles() {
        const geometry = new THREE.BufferGeometry();
        const positions = [];
        const colors = [];
        const sizes = [];
        
        for (let i = 0; i < 50; i++) {
            positions.push(
                (Math.random() - 0.5) * 10,
                (Math.random() - 0.5) * 10,
                (Math.random() - 0.5) * 10
            );
            
            const t = i / 50;
            const color = new THREE.Color();
            color.setHSL(0.6, 0.8, 0.3 + t * 0.4);
            colors.push(color.r, color.g, color.b);
            sizes.push(0.1 + Math.random() * 0.2);
        }
        
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
        geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
        geometry.setAttribute('size', new THREE.Float32BufferAttribute(sizes, 1));
        
        const material = new THREE.PointsMaterial({
            size: 0.15,
            vertexColors: true,
            transparent: true,
            opacity: 0.9,
            sizeAttenuation: true
        });
        
        this.particles = new THREE.Points(geometry, material);
        this.scene.add(this.particles);
    }
    
    setupEventListeners() {
        document.getElementById('algorithm').addEventListener('change', (e) => {
            const isSMC = e.target.value === 'smc';
            document.getElementById('mcmc-params').classList.toggle('hidden', isSMC);
            document.getElementById('smc-params').classList.toggle('hidden', !isSMC);
        });
        
        document.getElementById('run-btn').addEventListener('click', () => this.runInference());
        
        document.getElementById('play-btn').addEventListener('click', () => this.play());
        document.getElementById('pause-btn').addEventListener('click', () => this.pause());
        document.getElementById('reset-btn').addEventListener('click', () => this.reset());
        
        document.getElementById('iteration-slider').addEventListener('input', (e) => {
            this.currentIteration = parseInt(e.target.value);
            this.updateIteration();
        });
        
        document.getElementById('speed-slider').addEventListener('input', (e) => {
            this.animationSpeed = parseFloat(e.target.value);
            document.getElementById('speed-display').textContent = this.animationSpeed.toFixed(1) + 'x';
        });
        
        document.getElementById('color-mode').addEventListener('change', (e) => {
            this.colorMode = e.target.value;
            this.updateVisualization();
        });
        
        document.getElementById('size-mode').addEventListener('change', (e) => {
            this.sizeMode = e.target.value;
            this.updateVisualization();
        });
        
        document.getElementById('show-trajectories').addEventListener('change', (e) => {
            this.showTrajectories = e.target.checked;
            this.updateTrajectoriesVisibility();
        });
        
        document.getElementById('show-target').addEventListener('change', (e) => {
            this.showTarget = e.target.checked;
            if (this.targetDistribution) {
                this.targetDistribution.visible = this.showTarget;
            }
        });
        
        document.getElementById('show-mechanisms').addEventListener('change', (e) => {
            this.showMechanisms = e.target.checked;
            this.updateMechanismsVisibility();
        });
        
        window.addEventListener('resize', () => this.onResize());
        
        this.canvas.addEventListener('mousedown', (e) => this.onMouseDown(e));
        this.canvas.addEventListener('mousemove', (e) => this.onMouseMove(e));
        this.canvas.addEventListener('mouseup', () => this.onMouseUp());
        this.canvas.addEventListener('wheel', (e) => this.onWheel(e));
    }
    
    async runInference() {
        const algorithm = document.getElementById('algorithm').value;
        const model = document.getElementById('model').value;
        
        this.showLoading(true);
        this.disableControls(true);
        
        try {
            let endpoint, params;
            
            if (algorithm === 'smc') {
                endpoint = '/api/run/smc';
                params = {
                    model: model,
                    num_particles: parseInt(document.getElementById('num-particles').value),
                    num_timesteps: parseInt(document.getElementById('num-timesteps').value),
                    process_noise: parseFloat(document.getElementById('process-noise').value),
                    measurement_noise: parseFloat(document.getElementById('measurement-noise').value),
                    ess_threshold: 0.5
                };
            } else {
                endpoint = '/api/run/mcmc';
                params = {
                    model: model,
                    num_samples: parseInt(document.getElementById('num-samples').value),
                    warmup_steps: parseInt(document.getElementById('warmup-steps').value),
                    kernel: algorithm === 'mcmc_hmc' ? 'hmc' : 'nuts'
                };
            }
            
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(params)
            });
            
            if (!response.ok) {
                throw new Error('Inference failed');
            }
            
            this.data = await response.json();
            this.processData();
            this.showNotification('Inference completed successfully!');
            
        } catch (error) {
            console.error('Error:', error);
            this.showNotification('Error: ' + error.message, true);
        } finally {
            this.showLoading(false);
            this.disableControls(false);
        }
    }
    
    processData() {
        if (!this.data || !this.data.records || this.data.records.length === 0) {
            return;
        }
        
        this.currentIteration = 0;
        
        const maxIteration = this.data.records.length - 1;
        const slider = document.getElementById('iteration-slider');
        slider.max = maxIteration;
        slider.value = 0;
        
        document.getElementById('iteration-display').textContent = `0 / ${maxIteration}`;
        document.getElementById('animation-section').classList.remove('hidden');
        document.getElementById('info-panel').classList.remove('hidden');
        document.getElementById('legend').classList.remove('hidden');
        document.getElementById('status-bar').classList.remove('hidden');
        
        document.getElementById('stat-algorithm').textContent = this.data.algorithm;
        document.getElementById('stat-iterations').textContent = this.data.records.length;
        
        if (this.data.algorithm === 'SMC') {
            document.getElementById('stat-particles').textContent = this.data.num_particles;
            document.getElementById('stat-resample-row').classList.remove('hidden');
            document.getElementById('stat-accept-row').classList.add('hidden');
            
            const resampleCount = this.data.records.filter(r => r.resampled).length;
            document.getElementById('stat-resamples').textContent = resampleCount;
            
            document.getElementById('legend-accept').classList.add('hidden');
            document.getElementById('legend-reject').classList.add('hidden');
            document.getElementById('legend-resample').classList.remove('hidden');
            
            document.getElementById('status-mode').textContent = 'Mode: SMC';
        } else {
            document.getElementById('stat-particles').textContent = this.data.num_samples;
            document.getElementById('stat-resample-row').classList.add('hidden');
            document.getElementById('stat-accept-row').classList.remove('hidden');
            document.getElementById('stat-accept-rate').textContent = 'N/A';
            
            document.getElementById('legend-accept').classList.remove('hidden');
            document.getElementById('legend-reject').classList.remove('hidden');
            document.getElementById('legend-resample').classList.add('hidden');
            
            document.getElementById('status-mode').textContent = 'Mode: MCMC';
        }
        
        this.clearScene();
        this.createParticles();
        this.createTrajectories();
        
        if (this.data.target_distribution) {
            this.createTargetDistribution();
        }
        
        this.updateIteration();
        this.fitCamera();
    }
    
    clearScene() {
        if (this.particles) {
            this.scene.remove(this.particles);
            this.particles.geometry.dispose();
            this.particles.material.dispose();
            this.particles = null;
        }
        
        this.trajectories.forEach(t => {
            this.scene.remove(t);
            t.geometry.dispose();
            t.material.dispose();
        });
        this.trajectories = [];
        
        if (this.targetDistribution) {
            this.scene.remove(this.targetDistribution);
            if (this.targetDistribution.geometry) {
                this.targetDistribution.geometry.dispose();
            }
            if (this.targetDistribution.material) {
                this.targetDistribution.material.dispose();
            }
            this.targetDistribution = null;
        }
        
        this.mechanismIndicators.forEach(m => {
            this.scene.remove(m);
            if (m.geometry) m.geometry.dispose();
            if (m.material) m.material.dispose();
        });
        this.mechanismIndicators = [];
    }
    
    createParticles() {
        const record = this.data.records[0];
        const numParticles = record.positions_3d.length;
        
        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(numParticles * 3);
        const colors = new Float32Array(numParticles * 3);
        const sizes = new Float32Array(numParticles);
        
        for (let i = 0; i < numParticles; i++) {
            const pos = record.positions_3d[i];
            positions[i * 3] = pos[0];
            positions[i * 3 + 1] = pos[1];
            positions[i * 3 + 2] = pos[2];
            
            colors[i * 3] = 0.23;
            colors[i * 3 + 1] = 0.51;
            colors[i * 3 + 2] = 0.96;
            
            sizes[i] = 0.15;
        }
        
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));
        
        const material = new THREE.ShaderMaterial({
            uniforms: {
                uTime: { value: 0 }
            },
            vertexShader: `
                attribute float size;
                attribute vec3 color;
                varying vec3 vColor;
                void main() {
                    vColor = color;
                    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                    gl_PointSize = size * (300.0 / -mvPosition.z);
                    gl_Position = projectionMatrix * mvPosition;
                }
            `,
            fragmentShader: `
                varying vec3 vColor;
                void main() {
                    float dist = length(gl_PointCoord - vec2(0.5));
                    if (dist > 0.5) discard;
                    float alpha = 1.0 - smoothstep(0.3, 0.5, dist);
                    gl_FragColor = vec4(vColor, alpha);
                }
            `,
            transparent: true,
            depthWrite: false,
            blending: THREE.AdditiveBlending
        });
        
        this.particles = new THREE.Points(geometry, material);
        this.scene.add(this.particles);
    }
    
    createTrajectories() {
        if (!this.data || !this.data.records) return;
        
        const records = this.data.records;
        if (records.length < 2) return;
        
        const numParticles = records[0].positions_3d.length;
        const numTrajectories = Math.min(numParticles, 30);
        
        for (let p = 0; p < numTrajectories; p++) {
            const points = [];
            for (let i = 0; i < records.length; i++) {
                const pos = records[i].positions_3d[p];
                points.push(new THREE.Vector3(pos[0], pos[1], pos[2]));
            }
            
            const geometry = new THREE.BufferGeometry().setFromPoints(points);
            
            const color = new THREE.Color();
            color.setHSL(p / numTrajectories * 0.6 + 0.4, 0.7, 0.5);
            
            const material = new THREE.LineBasicMaterial({
                color: color,
                transparent: true,
                opacity: 0.6
            });
            
            const line = new THREE.Line(geometry, material);
            line.visible = this.showTrajectories;
            this.trajectories.push(line);
            this.scene.add(line);
        }
    }
    
    createTargetDistribution() {
        if (!this.data.target_distribution) return;
        
        const dist = this.data.target_distribution;
        
        if (dist.type === '3d') {
            const positions = dist.positions;
            const values = dist.values;
            
            if (!positions || positions.length === 0) return;
            
            const geometry = new THREE.BufferGeometry();
            const posArray = new Float32Array(positions.length * 3);
            const colors = new Float32Array(positions.length * 3);
            const sizes = new Float32Array(positions.length);
            
            for (let i = 0; i < positions.length; i++) {
                posArray[i * 3] = positions[i][0];
                posArray[i * 3 + 1] = positions[i][1];
                posArray[i * 3 + 2] = positions[i][2];
                
                const t = values[i];
                const color = new THREE.Color();
                color.setHSL(0.1 + t * 0.2, 0.8, 0.3 + t * 0.4);
                colors[i * 3] = color.r;
                colors[i * 3 + 1] = color.g;
                colors[i * 3 + 2] = color.b;
                
                sizes[i] = 0.05 + t * 0.1;
            }
            
            geometry.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
            geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
            geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));
            
            const material = new THREE.PointsMaterial({
                size: 0.1,
                vertexColors: true,
                transparent: true,
                opacity: 0.5,
                sizeAttenuation: true,
                depthWrite: false,
                blending: THREE.AdditiveBlending
            });
            
            this.targetDistribution = new THREE.Points(geometry, material);
            this.targetDistribution.visible = this.showTarget;
            this.scene.add(this.targetDistribution);
        }
    }
    
    updateIteration() {
        if (!this.data || !this.data.records) return;
        
        const record = this.data.records[this.currentIteration];
        if (!record || !this.particles) return;
        
        const positions = this.particles.geometry.attributes.position.array;
        const colors = this.particles.geometry.attributes.color.array;
        const sizes = this.particles.geometry.attributes.size.array;
        
        const weights = record.weights || [];
        const maxWeight = Math.max(...weights, 1);
        
        for (let i = 0; i < record.positions_3d.length; i++) {
            const pos = record.positions_3d[i];
            positions[i * 3] = pos[0];
            positions[i * 3 + 1] = pos[1];
            positions[i * 3 + 2] = pos[2];
            
            const weight = weights[i] || 1;
            const normalizedWeight = weight / maxWeight;
            
            let color;
            if (this.colorMode === 'iteration') {
                const t = this.currentIteration / this.data.records.length;
                color = new THREE.Color();
                color.setHSL(0.6 + t * 0.2, 0.8, 0.5);
            } else {
                color = new THREE.Color();
                if (normalizedWeight > 0.7) {
                    color.setHex(0x3b82f6);
                } else if (normalizedWeight > 0.3) {
                    color.setHex(0x10b981);
                } else {
                    color.setHex(0xef4444);
                }
            }
            
            colors[i * 3] = color.r;
            colors[i * 3 + 1] = color.g;
            colors[i * 3 + 2] = color.b;
            
            if (this.sizeMode === 'weight') {
                sizes[i] = 0.05 + normalizedWeight * 0.25;
            } else {
                sizes[i] = 0.15;
            }
        }
        
        this.particles.geometry.attributes.position.needsUpdate = true;
        this.particles.geometry.attributes.color.needsUpdate = true;
        this.particles.geometry.attributes.size.needsUpdate = true;
        
        document.getElementById('iteration-slider').value = this.currentIteration;
        document.getElementById('iteration-display').textContent = 
            `${this.currentIteration} / ${this.data.records.length - 1}`;
        document.getElementById('status-iteration').textContent = `Iteration: ${this.currentIteration}`;
        
        this.updateMechanismIndicators(record);
    }
    
    updateMechanismIndicators(record) {
        this.mechanismIndicators.forEach(m => {
            this.scene.remove(m);
            if (m.geometry) m.geometry.dispose();
            if (m.material) m.material.dispose();
        });
        this.mechanismIndicators = [];
        
        if (!this.showMechanisms) return;
        
        let mechanismText = '-';
        
        if (this.data.algorithm === 'SMC' && record.resampled) {
            mechanismText = 'Resampled!';
            document.getElementById('status-mechanism').textContent = mechanismText;
            document.getElementById('status-mechanism').style.color = '#a855f7';
            
            const flash = new THREE.Mesh(
                new THREE.SphereGeometry(8, 32, 32),
                new THREE.MeshBasicMaterial({
                    color: 0xa855f7,
                    transparent: true,
                    opacity: 0.3,
                    side: THREE.BackSide
                })
            );
            this.mechanismIndicators.push(flash);
            this.scene.add(flash);
            
            setTimeout(() => {
                if (this.scene.children.includes(flash)) {
                    this.scene.remove(flash);
                }
            }, 500);
        } else if (this.data.algorithm === 'MCMC') {
            if (record.accepted !== undefined && record.accepted !== null) {
                if (record.accepted[0]) {
                    mechanismText = 'Accepted';
                    document.getElementById('status-mechanism').textContent = mechanismText;
                    document.getElementById('status-mechanism').style.color = '#22c55e';
                } else {
                    mechanismText = 'Rejected';
                    document.getElementById('status-mechanism').textContent = mechanismText;
                    document.getElementById('status-mechanism').style.color = '#f97316';
                }
            }
        } else {
            document.getElementById('status-mechanism').textContent = '-';
            document.getElementById('status-mechanism').style.color = '#94a3b8';
        }
    }
    
    updateVisualization() {
        this.updateIteration();
    }
    
    updateTrajectoriesVisibility() {
        this.trajectories.forEach(t => {
            t.visible = this.showTrajectories;
        });
    }
    
    updateMechanismsVisibility() {
        this.mechanismIndicators.forEach(m => {
            m.visible = this.showMechanisms;
        });
    }
    
    fitCamera() {
        if (!this.data || !this.data.records) return;
        
        let minX = Infinity, maxX = -Infinity;
        let minY = Infinity, maxY = -Infinity;
        let minZ = Infinity, maxZ = -Infinity;
        
        this.data.records.forEach(record => {
            record.positions_3d.forEach(pos => {
                minX = Math.min(minX, pos[0]);
                maxX = Math.max(maxX, pos[0]);
                minY = Math.min(minY, pos[1]);
                maxY = Math.max(maxY, pos[1]);
                minZ = Math.min(minZ, pos[2]);
                maxZ = Math.max(maxZ, pos[2]);
            });
        });
        
        const centerX = (minX + maxX) / 2;
        const centerY = (minY + maxY) / 2;
        const centerZ = (minZ + maxZ) / 2;
        
        const size = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 5);
        const distance = size * 1.5;
        
        this.camera.position.set(
            centerX + distance,
            centerY + distance * 0.8,
            centerZ + distance
        );
        this.camera.lookAt(centerX, centerY, centerZ);
    }
    
    play() {
        this.isPlaying = true;
    }
    
    pause() {
        this.isPlaying = false;
    }
    
    reset() {
        this.isPlaying = false;
        this.currentIteration = 0;
        this.updateIteration();
    }
    
    animate(currentTime = 0) {
        requestAnimationFrame((t) => this.animate(t));
        
        if (this.isPlaying && this.data && this.data.records) {
            const deltaTime = currentTime - this.lastFrameTime;
            
            if (deltaTime > 100 / this.animationSpeed) {
                this.lastFrameTime = currentTime;
                
                this.currentIteration++;
                if (this.currentIteration >= this.data.records.length) {
                    this.currentIteration = 0;
                }
                
                this.updateIteration();
            }
        }
        
        this.renderer.render(this.scene, this.camera);
    }
    
    onResize() {
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        
        this.renderer.setSize(width, height);
    }
    
    onMouseDown(e) {
        this.controls.isDragging = true;
        this.controls.lastX = e.clientX;
        this.controls.lastY = e.clientY;
    }
    
    onMouseMove(e) {
        if (!this.controls.isDragging) return;
        
        const deltaX = e.clientX - this.controls.lastX;
        const deltaY = e.clientY - this.controls.lastY;
        
        const spherical = new THREE.Spherical();
        const center = new THREE.Vector3(0, 0, 0);
        
        const relativePos = new THREE.Vector3().subVectors(this.camera.position, center);
        spherical.setFromVector3(relativePos);
        
        spherical.theta -= deltaX * 0.01;
        spherical.phi -= deltaY * 0.01;
        spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1, spherical.phi));
        
        relativePos.setFromSpherical(spherical);
        this.camera.position.addVectors(center, relativePos);
        this.camera.lookAt(center);
        
        this.controls.lastX = e.clientX;
        this.controls.lastY = e.clientY;
    }
    
    onMouseUp() {
        this.controls.isDragging = false;
    }
    
    onWheel(e) {
        e.preventDefault();
        
        const zoom = e.deltaY > 0 ? 1.1 : 0.9;
        
        const center = new THREE.Vector3(0, 0, 0);
        const relativePos = new THREE.Vector3().subVectors(this.camera.position, center);
        relativePos.multiplyScalar(zoom);
        
        const distance = relativePos.length();
        if (distance > 2 && distance < 100) {
            this.camera.position.addVectors(center, relativePos);
        }
    }
    
    showLoading(show) {
        const loading = document.getElementById('loading');
        if (show) {
            loading.classList.remove('hidden');
        } else {
            loading.classList.add('hidden');
        }
    }
    
    disableControls(disabled) {
        document.getElementById('run-btn').disabled = disabled;
        document.getElementById('algorithm').disabled = disabled;
        document.getElementById('model').disabled = disabled;
    }
    
    showNotification(message, isError = false) {
        const notification = document.getElementById('notification');
        notification.textContent = message;
        notification.classList.toggle('error', isError);
        notification.classList.add('show');
        
        setTimeout(() => {
            notification.classList.remove('show');
        }, 3000);
    }
}


document.addEventListener('DOMContentLoaded', () => {
    new ParticleVisualizer();
});
