class ParticleVisualizer {
    constructor() {
        this.canvas = document.getElementById('canvas');
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = {
            isDragging: false,
            lastX: 0,
            lastY: 0,
            theta: Math.PI / 4,
            phi: Math.PI / 4,
            radius: 15
        };
        
        this.particles = null;
        this.trajectories = [];
        this.targetPoints = null;
        this.mechanismFlash = null;
        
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
        
        const width = this.canvas.clientWidth || window.innerWidth - 380;
        const height = this.canvas.clientHeight || window.innerHeight;
        
        this.camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
        this.updateCameraPosition();
        
        this.renderer = new THREE.WebGLRenderer({
            canvas: this.canvas,
            antialias: true
        });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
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
    
    updateCameraPosition() {
        const center = new THREE.Vector3(0, 0, 0);
        const x = this.controls.radius * Math.sin(this.controls.phi) * Math.cos(this.controls.theta);
        const y = this.controls.radius * Math.cos(this.controls.phi);
        const z = this.controls.radius * Math.sin(this.controls.phi) * Math.sin(this.controls.theta);
        
        this.camera.position.set(x, y, z);
        this.camera.lookAt(center);
    }
    
    addDemoParticles() {
        const geometry = new THREE.BufferGeometry();
        const positions = [];
        const colors = [];
        const sizes = [];
        
        for (let i = 0; i < 100; i++) {
            positions.push(
                (Math.random() - 0.5) * 15,
                (Math.random() - 0.5) * 15,
                (Math.random() - 0.5) * 15
            );
            
            const t = i / 100;
            const color = new THREE.Color();
            color.setHSL(0.6, 0.8, 0.3 + t * 0.4);
            colors.push(color.r, color.g, color.b);
            sizes.push(0.08 + Math.random() * 0.35);
        }
        
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
        geometry.setAttribute('aColor', new THREE.Float32BufferAttribute(colors, 3));
        geometry.setAttribute('aSize', new THREE.Float32BufferAttribute(sizes, 1));
        
        const material = new THREE.ShaderMaterial({
            uniforms: {},
            vertexShader: `
                attribute float aSize;
                attribute vec3 aColor;
                varying vec3 vColor;
                void main() {
                    vColor = aColor;
                    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                    gl_PointSize = aSize * (300.0 / -mvPosition.z);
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
            blending: THREE.AdditiveBlending,
            depthWrite: false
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
            if (this.targetPoints) {
                this.targetPoints.visible = this.showTarget;
            }
        });
        
        document.getElementById('show-mechanisms').addEventListener('change', (e) => {
            this.showMechanisms = e.target.checked;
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
                    num_particles: parseInt(document.getElementById('num-particles-smc').value),
                    num_timesteps: parseInt(document.getElementById('num-timesteps-smc').value),
                    ess_threshold: parseFloat(document.getElementById('ess-threshold').value),
                };
            } else {
                endpoint = '/api/run/mcmc';
                params = {
                    model: model,
                    num_samples: parseInt(document.getElementById('num-particles-mcmc').value),
                    warmup_steps: parseInt(document.getElementById('num-iterations-mcmc').value),
                    proposal_scale: parseFloat(document.getElementById('proposal-scale').value),
                };
            }
            
            console.log('Running inference with params:', params);
            
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(params)
            });
            
            if (!response.ok) {
                const errorText = await response.text();
                throw new Error(`Inference failed: ${errorText}`);
            }
            
            this.data = await response.json();
            console.log('Received data:', this.data);
            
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
            console.error('No records in data:', this.data);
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
        
        const isMCMC = this.data.algorithm === 'MCMC';
        
        document.getElementById('stat-algorithm').textContent = this.data.algorithm;
        document.getElementById('stat-iterations').textContent = this.data.records.length;
        document.getElementById('stat-particles').textContent = this.data.num_particles || this.data.records[0].positions_3d.length;
        
        document.getElementById('stat-accept-row').classList.toggle('hidden', !isMCMC);
        document.getElementById('stat-resample-row').classList.toggle('hidden', isMCMC);
        
        document.getElementById('legend-accept').classList.toggle('hidden', !isMCMC);
        document.getElementById('legend-reject').classList.toggle('hidden', !isMCMC);
        document.getElementById('legend-resample').classList.toggle('hidden', isMCMC);
        
        if (isMCMC && this.data.accept_rate !== undefined) {
            document.getElementById('stat-accept-rate').textContent = (this.data.accept_rate * 100).toFixed(1) + '%';
        }
        
        if (!isMCMC && this.data.resample_count !== undefined) {
            document.getElementById('stat-resamples').textContent = this.data.resample_count;
        }
        
        document.getElementById('status-mode').textContent = `Mode: ${this.data.algorithm}`;
        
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
            if (this.particles.geometry) this.particles.geometry.dispose();
            if (this.particles.material) this.particles.material.dispose();
            this.particles = null;
        }
        
        this.trajectories.forEach(t => {
            this.scene.remove(t);
            if (t.geometry) t.geometry.dispose();
            if (t.material) t.material.dispose();
        });
        this.trajectories = [];
        
        if (this.targetPoints) {
            this.scene.remove(this.targetPoints);
            if (this.targetPoints.geometry) this.targetPoints.geometry.dispose();
            if (this.targetPoints.material) this.targetPoints.material.dispose();
            this.targetPoints = null;
        }
        
        if (this.mechanismFlash) {
            this.scene.remove(this.mechanismFlash);
            if (this.mechanismFlash.geometry) this.mechanismFlash.geometry.dispose();
            if (this.mechanismFlash.material) this.mechanismFlash.material.dispose();
            this.mechanismFlash = null;
        }
    }
    
    createParticles() {
        if (!this.data || !this.data.records || this.data.records.length === 0) return;
        
        const record = this.data.records[0];
        const numParticles = record.positions_3d.length;
        
        console.log(`Creating ${numParticles} particles...`);
        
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
            
            sizes[i] = 0.25;
        }
        
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('aColor', new THREE.Float32BufferAttribute(colors, 3));
        geometry.setAttribute('aSize', new THREE.Float32BufferAttribute(sizes, 1));
        
        const material = new THREE.ShaderMaterial({
            uniforms: {},
            vertexShader: `
                attribute float aSize;
                attribute vec3 aColor;
                varying vec3 vColor;
                void main() {
                    vColor = aColor;
                    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                    gl_PointSize = aSize * (300.0 / -mvPosition.z);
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
            blending: THREE.AdditiveBlending,
            depthWrite: false
        });
        
        this.particles = new THREE.Points(geometry, material);
        this.scene.add(this.particles);
        
        console.log('Particles created successfully with variable sizes');
    }
    
    createTrajectories() {
        if (!this.data || !this.data.records) return;
        
        const records = this.data.records;
        if (records.length < 2) return;
        
        const numParticles = records[0].positions_3d.length;
        const numTrajectories = Math.min(numParticles, 20);
        
        console.log(`Creating ${numTrajectories} trajectories...`);
        
        for (let p = 0; p < numTrajectories; p++) {
            const points = [];
            for (let i = 0; i < records.length; i++) {
                const pos = records[i].positions_3d[p];
                if (pos && pos.length >= 3) {
                    points.push(new THREE.Vector3(pos[0], pos[1], pos[2]));
                }
            }
            
            if (points.length < 2) continue;
            
            const geometry = new THREE.BufferGeometry().setFromPoints(points);
            
            const color = new THREE.Color();
            color.setHSL(p / numTrajectories * 0.6 + 0.4, 0.7, 0.5);
            
            const material = new THREE.LineBasicMaterial({
                color: color,
                transparent: true,
                opacity: 0.5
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
        
        if (dist.type === '3d' && dist.positions && dist.positions.length > 0) {
            console.log(`Creating target distribution with ${dist.positions.length} points...`);
            
            const geometry = new THREE.BufferGeometry();
            const positions = new Float32Array(dist.positions.length * 3);
            const colors = new Float32Array(dist.positions.length * 3);
            const sizes = new Float32Array(dist.positions.length);
            
            for (let i = 0; i < dist.positions.length; i++) {
                const pos = dist.positions[i];
                positions[i * 3] = pos[0];
                positions[i * 3 + 1] = pos[1];
                positions[i * 3 + 2] = pos[2];
                
                const t = dist.values[i];
                const color = new THREE.Color();
                color.setHSL(0.1 + t * 0.2, 0.8, 0.3 + t * 0.4);
                colors[i * 3] = color.r;
                colors[i * 3 + 1] = color.g;
                colors[i * 3 + 2] = color.b;
                
                sizes[i] = 0.08 + t * 0.15;
            }
            
            geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
            geometry.setAttribute('aColor', new THREE.Float32BufferAttribute(colors, 3));
            geometry.setAttribute('aSize', new THREE.Float32BufferAttribute(sizes, 1));
            
            const material = new THREE.ShaderMaterial({
                uniforms: {},
                vertexShader: `
                    attribute float aSize;
                    attribute vec3 aColor;
                    varying vec3 vColor;
                    void main() {
                        vColor = aColor;
                        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                        gl_PointSize = aSize * (300.0 / -mvPosition.z);
                        gl_Position = projectionMatrix * mvPosition;
                    }
                `,
                fragmentShader: `
                    varying vec3 vColor;
                    void main() {
                        float dist = length(gl_PointCoord - vec2(0.5));
                        if (dist > 0.5) discard;
                        float alpha = 0.4 * (1.0 - smoothstep(0.3, 0.5, dist));
                        gl_FragColor = vec4(vColor, alpha);
                    }
                `,
                transparent: true,
                blending: THREE.AdditiveBlending,
                depthWrite: false
            });
            
            this.targetPoints = new THREE.Points(geometry, material);
            this.targetPoints.visible = this.showTarget;
            this.scene.add(this.targetPoints);
        }
    }
    
    updateIteration() {
        if (!this.data || !this.data.records || !this.particles) return;
        
        const record = this.data.records[this.currentIteration];
        if (!record) return;
        
        const positions = this.particles.geometry.attributes.position.array;
        const colors = this.particles.geometry.attributes.aColor.array;
        const sizes = this.particles.geometry.attributes.aSize.array;
        
        const weights = record.weights || [];
        const maxWeight = Math.max(...weights, 1e-10);
        
        const accepted = record.accepted || [];
        const isMCMC = this.data.algorithm === 'MCMC';
        
        for (let i = 0; i < record.positions_3d.length; i++) {
            const pos = record.positions_3d[i];
            if (pos && pos.length >= 3) {
                positions[i * 3] = pos[0];
                positions[i * 3 + 1] = pos[1];
                positions[i * 3 + 2] = pos[2];
            }
            
            const weight = weights[i] !== undefined ? weights[i] : 1;
            const normalizedWeight = weight / maxWeight;
            
            let color;
            if (this.colorMode === 'accepted' && isMCMC && accepted.length > i) {
                if (accepted[i]) {
                    color = new THREE.Color(0x22c55e);
                } else {
                    color = new THREE.Color(0xf97316);
                }
            } else if (this.colorMode === 'iteration') {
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
                sizes[i] = 0.1 + normalizedWeight * 0.4;
            } else {
                sizes[i] = 0.25;
            }
        }
        
        this.particles.geometry.attributes.position.needsUpdate = true;
        this.particles.geometry.attributes.aColor.needsUpdate = true;
        this.particles.geometry.attributes.aSize.needsUpdate = true;
        
        document.getElementById('iteration-slider').value = this.currentIteration;
        document.getElementById('iteration-display').textContent = 
            `${this.currentIteration} / ${this.data.records.length - 1}`;
        document.getElementById('status-iteration').textContent = `Iteration: ${this.currentIteration}`;
        
        this.updateMechanismIndicators(record);
    }
    
    updateMechanismIndicators(record) {
        if (this.mechanismFlash) {
            this.scene.remove(this.mechanismFlash);
            if (this.mechanismFlash.material) this.mechanismFlash.material.dispose();
            if (this.mechanismFlash.geometry) this.mechanismFlash.geometry.dispose();
            this.mechanismFlash = null;
        }
        
        if (!this.showMechanisms) {
            document.getElementById('status-mechanism').textContent = '-';
            document.getElementById('status-mechanism').style.color = '#94a3b8';
            return;
        }
        
        const isMCMC = this.data.algorithm === 'MCMC';
        const accepted = record.accepted || [];
        
        if (isMCMC && accepted.length > 0) {
            const numAccepted = accepted.filter(a => a).length;
            const acceptRate = numAccepted / accepted.length;
            
            if (acceptRate > 0.5) {
                document.getElementById('status-mechanism').textContent = 'Mostly Accepted';
                document.getElementById('status-mechanism').style.color = '#22c55e';
            } else {
                document.getElementById('status-mechanism').textContent = 'Mostly Rejected';
                document.getElementById('status-mechanism').style.color = '#f97316';
            }
        } else if (!isMCMC && record.resampled) {
            document.getElementById('status-mechanism').textContent = 'Resampled!';
            document.getElementById('status-mechanism').style.color = '#a855f7';
            
            const flash = new THREE.Mesh(
                new THREE.SphereGeometry(12, 32, 32),
                new THREE.MeshBasicMaterial({
                    color: 0xa855f7,
                    transparent: true,
                    opacity: 0.3,
                    side: THREE.BackSide
                })
            );
            this.mechanismFlash = flash;
            this.scene.add(flash);
            
            setTimeout(() => {
                if (this.mechanismFlash === flash && this.scene.children.includes(flash)) {
                    this.scene.remove(flash);
                    if (flash.material) flash.material.dispose();
                    if (flash.geometry) flash.geometry.dispose();
                }
            }, 800);
        } else {
            document.getElementById('status-mechanism').textContent = '-';
            document.getElementById('status-mechanism').style.color = '#94a3b8';
        }
    }
    
    updateVisualization() {
        if (this.data) {
            this.updateIteration();
        }
    }
    
    updateTrajectoriesVisibility() {
        this.trajectories.forEach(t => {
            t.visible = this.showTrajectories;
        });
    }
    
    fitCamera() {
        if (!this.data || !this.data.records) return;
        
        let minX = Infinity, maxX = -Infinity;
        let minY = Infinity, maxY = -Infinity;
        let minZ = Infinity, maxZ = -Infinity;
        
        this.data.records.forEach(record => {
            record.positions_3d.forEach(pos => {
                if (pos && pos.length >= 3) {
                    minX = Math.min(minX, pos[0]);
                    maxX = Math.max(maxX, pos[0]);
                    minY = Math.min(minY, pos[1]);
                    maxY = Math.max(maxY, pos[1]);
                    minZ = Math.min(minZ, pos[2]);
                    maxZ = Math.max(maxZ, pos[2]);
                }
            });
        });
        
        const centerX = (minX + maxX) / 2;
        const centerY = (minY + maxY) / 2;
        const centerZ = (minZ + maxZ) / 2;
        
        const size = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 10);
        this.controls.radius = size * 1.2;
        
        this.controls.theta = Math.PI / 4;
        this.controls.phi = Math.PI / 4;
        
        this.updateCameraPosition();
        
        console.log(`Camera adjusted: radius=${this.controls.radius.toFixed(2)}`);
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
            
            if (deltaTime > 150 / this.animationSpeed) {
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
        const width = this.canvas.clientWidth || window.innerWidth - 380;
        const height = this.canvas.clientHeight || window.innerHeight;
        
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
        
        this.controls.theta -= deltaX * 0.01;
        this.controls.phi -= deltaY * 0.01;
        this.controls.phi = Math.max(0.1, Math.min(Math.PI - 0.1, this.controls.phi));
        
        this.updateCameraPosition();
        
        this.controls.lastX = e.clientX;
        this.controls.lastY = e.clientY;
    }
    
    onMouseUp() {
        this.controls.isDragging = false;
    }
    
    onWheel(e) {
        e.preventDefault();
        
        const zoom = e.deltaY > 0 ? 1.05 : 0.95;
        this.controls.radius *= zoom;
        this.controls.radius = Math.max(3, Math.min(50, this.controls.radius));
        
        this.updateCameraPosition();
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
    console.log('Initializing ParticleVisualizer...');
    new ParticleVisualizer();
    console.log('ParticleVisualizer initialized');
});
