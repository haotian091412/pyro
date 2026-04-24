class GMMVisualizer {
    constructor() {
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        
        this.samples = [];
        this.components = [];
        this.trueComponents = [];
        
        this.samplePoints = null;
        this.componentMeshes = [];
        this.meanPoints = [];
        
        this.iteration = 0;
        this.isTraining = false;
        this.trainingInterval = null;
        this.trainingSpeed = 500;
        
        this.showSamples = true;
        this.showEllipsoids = true;
        this.ellipsoidOpacity = 0.4;
        this.weightDisplay = 'size';
        
        this.componentColors = [
            0xe94560, 0x00d9ff, 0xffd700, 0x7cffcb, 
            0xff6b6b, 0x4ecdc4, 0xffe66d, 0x95e1d3,
            0xf38181, 0xaa96da
        ];
        
        this.init();
        this.setupEventListeners();
    }
    
    init() {
        const container = document.getElementById('canvas-container');
        
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x1a1a2e);
        
        const aspect = container.clientWidth / container.clientHeight;
        this.camera = new THREE.PerspectiveCamera(60, aspect, 0.1, 1000);
        this.camera.position.set(8, 6, 8);
        
        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setSize(container.clientWidth, container.clientHeight);
        this.renderer.setPixelRatio(window.devicePixelRatio);
        container.appendChild(this.renderer.domElement);
        
        this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.05;
        this.controls.screenSpacePanning = false;
        this.controls.minDistance = 2;
        this.controls.maxDistance = 50;
        
        this.addLights();
        this.addAxesHelper();
        this.addGridHelper();
        
        document.getElementById('loading').classList.add('hidden');
        
        this.animate();
        window.addEventListener('resize', () => this.onWindowResize());
    }
    
    addLights() {
        const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
        this.scene.add(ambientLight);
        
        const directionalLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
        directionalLight1.position.set(10, 10, 10);
        this.scene.add(directionalLight1);
        
        const directionalLight2 = new THREE.DirectionalLight(0xffffff, 0.4);
        directionalLight2.position.set(-10, -5, -10);
        this.scene.add(directionalLight2);
    }
    
    addAxesHelper() {
        const axesHelper = new THREE.AxesHelper(5);
        this.scene.add(axesHelper);
    }
    
    addGridHelper() {
        const gridHelper = new THREE.GridHelper(20, 20, 0x444444, 0x222222);
        this.scene.add(gridHelper);
    }
    
    generateGMM(componentCount, sampleCount, seed) {
        this.reset();
        
        const random = this.seededRandom(seed);
        
        this.trueComponents = [];
        for (let i = 0; i < componentCount; i++) {
            const mean = [
                (random() - 0.5) * 10,
                (random() - 0.5) * 6 + 2,
                (random() - 0.5) * 10
            ];
            
            const scale = random() * 1.5 + 0.5;
            const covariance = this.generateRandomCovariance(scale, random);
            
            const weight = random() + 0.5;
            
            this.trueComponents.push({
                mean: mean,
                covariance: covariance,
                weight: weight,
                color: this.componentColors[i % this.componentColors.length]
            });
        }
        
        const totalWeight = this.trueComponents.reduce((sum, c) => sum + c.weight, 0);
        this.trueComponents.forEach(c => c.weight /= totalWeight);
        
        this.samples = [];
        this.sampleAssignments = [];
        
        for (let i = 0; i < sampleCount; i++) {
            let r = random();
            let componentIndex = 0;
            let cumulative = 0;
            
            for (let j = 0; j < this.trueComponents.length; j++) {
                cumulative += this.trueComponents[j].weight;
                if (r < cumulative) {
                    componentIndex = j;
                    break;
                }
            }
            
            const component = this.trueComponents[componentIndex];
            const sample = this.sampleFromMultivariateNormal(component.mean, component.covariance, random);
            
            this.samples.push(sample);
            this.sampleAssignments.push(componentIndex);
        }
        
        this.initializeEM();
        this.createVisualization();
        this.updateStats();
        this.updateComponentsInfo();
    }
    
    seededRandom(seed) {
        let s = seed;
        return function() {
            s = (s * 9301 + 49297) % 233280;
            return s / 233280;
        };
    }
    
    generateRandomCovariance(scale, random) {
        const a = (random() - 0.5) * 2;
        const b = (random() - 0.5) * 2;
        const c = (random() - 0.5) * 2;
        const d = random() * 1.5 + 0.3;
        const e = random() * 1.5 + 0.3;
        const f = random() * 1.5 + 0.3;
        
        const L = [
            [d, 0, 0],
            [a, e, 0],
            [b, c, f]
        ];
        
        const covariance = this.multiplyMatrixMatrix(
            L, 
            this.transposeMatrix(L)
        );
        
        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
                covariance[i][j] *= scale;
            }
        }
        
        return covariance;
    }
    
    sampleFromMultivariateNormal(mean, covariance, random) {
        const L = this.choleskyDecomposition(covariance);
        
        const z = [
            this.randomNormal(random),
            this.randomNormal(random),
            this.randomNormal(random)
        ];
        
        const sample = [
            mean[0] + L[0][0] * z[0],
            mean[1] + L[1][0] * z[0] + L[1][1] * z[1],
            mean[2] + L[2][0] * z[0] + L[2][1] * z[1] + L[2][2] * z[2]
        ];
        
        return sample;
    }
    
    randomNormal(random) {
        let u1 = random();
        let u2 = random();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    
    choleskyDecomposition(matrix) {
        const n = matrix.length;
        const L = this.createZeroMatrix(n, n);
        
        for (let i = 0; i < n; i++) {
            for (let j = 0; j <= i; j++) {
                let sum = 0;
                for (let k = 0; k < j; k++) {
                    sum += L[i][k] * L[j][k];
                }
                
                if (i === j) {
                    L[i][j] = Math.sqrt(matrix[i][j] - sum);
                } else {
                    L[i][j] = (1.0 / L[j][j]) * (matrix[i][j] - sum);
                }
            }
        }
        
        return L;
    }
    
    createZeroMatrix(rows, cols) {
        const matrix = [];
        for (let i = 0; i < rows; i++) {
            matrix.push(new Array(cols).fill(0));
        }
        return matrix;
    }
    
    transposeMatrix(matrix) {
        const rows = matrix.length;
        const cols = matrix[0].length;
        const result = this.createZeroMatrix(cols, rows);
        
        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < cols; j++) {
                result[j][i] = matrix[i][j];
            }
        }
        
        return result;
    }
    
    multiplyMatrixMatrix(a, b) {
        const rowsA = a.length;
        const colsA = a[0].length;
        const colsB = b[0].length;
        const result = this.createZeroMatrix(rowsA, colsB);
        
        for (let i = 0; i < rowsA; i++) {
            for (let j = 0; j < colsB; j++) {
                for (let k = 0; k < colsA; k++) {
                    result[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        
        return result;
    }
    
    multiplyMatrixVector(matrix, vector) {
        const rows = matrix.length;
        const cols = matrix[0].length;
        const result = new Array(rows).fill(0);
        
        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < cols; j++) {
                result[i] += matrix[i][j] * vector[j];
            }
        }
        
        return result;
    }
    
    subtractVectors(a, b) {
        return a.map((val, i) => val - b[i]);
    }
    
    addVectors(a, b) {
        return a.map((val, i) => val + b[i]);
    }
    
    multiplyVectorScalar(v, s) {
        return v.map(val => val * s);
    }
    
    outerProduct(a, b) {
        const result = this.createZeroMatrix(a.length, b.length);
        for (let i = 0; i < a.length; i++) {
            for (let j = 0; j < b.length; j++) {
                result[i][j] = a[i] * b[j];
            }
        }
        return result;
    }
    
    determinant(matrix) {
        const L = this.choleskyDecomposition(matrix);
        let det = 1;
        for (let i = 0; i < L.length; i++) {
            det *= L[i][i] * L[i][i];
        }
        return det;
    }
    
    inverse(matrix) {
        const n = matrix.length;
        const augmented = this.createZeroMatrix(n, 2 * n);
        
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                augmented[i][j] = matrix[i][j];
            }
            augmented[i][i + n] = 1;
        }
        
        for (let i = 0; i < n; i++) {
            let maxRow = i;
            for (let j = i + 1; j < n; j++) {
                if (Math.abs(augmented[j][i]) > Math.abs(augmented[maxRow][i])) {
                    maxRow = j;
                }
            }
            
            [augmented[i], augmented[maxRow]] = [augmented[maxRow], augmented[i]];
            
            const pivot = augmented[i][i];
            for (let j = i; j < 2 * n; j++) {
                augmented[i][j] /= pivot;
            }
            
            for (let j = 0; j < n; j++) {
                if (j !== i && Math.abs(augmented[j][i]) > 0) {
                    const factor = augmented[j][i];
                    for (let k = i; k < 2 * n; k++) {
                        augmented[j][k] -= factor * augmented[i][k];
                    }
                }
            }
        }
        
        const inv = this.createZeroMatrix(n, n);
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                inv[i][j] = augmented[i][j + n];
            }
        }
        
        return inv;
    }
    
    multivariateGaussianPDF(x, mean, covariance) {
        const d = x.length;
        const diff = this.subtractVectors(x, mean);
        const invCov = this.inverse(covariance);
        const detCov = this.determinant(covariance);
        
        const exponent = -0.5 * this.multiplyVectorVector(
            this.multiplyMatrixVector(invCov, diff),
            diff
        );
        
        const normalization = 1.0 / (Math.pow(2 * Math.PI, d / 2) * Math.sqrt(detCov));
        
        return normalization * Math.exp(exponent);
    }
    
    multiplyVectorVector(a, b) {
        return a.reduce((sum, val, i) => sum + val * b[i], 0);
    }
    
    initializeEM() {
        const componentCount = this.trueComponents.length;
        const sampleCount = this.samples.length;
        
        const random = this.seededRandom(12345);
        
        this.components = [];
        for (let i = 0; i < componentCount; i++) {
            const randomIndex = Math.floor(random() * sampleCount);
            
            this.components.push({
                mean: [...this.samples[randomIndex]],
                covariance: [
                    [2, 0, 0],
                    [0, 2, 0],
                    [0, 0, 2]
                ],
                weight: 1.0 / componentCount,
                color: this.componentColors[i % this.componentColors.length]
            });
        }
        
        this.responsibilities = this.createZeroMatrix(sampleCount, componentCount);
        this.iteration = 0;
    }
    
    expectationStep() {
        const sampleCount = this.samples.length;
        const componentCount = this.components.length;
        
        for (let i = 0; i < sampleCount; i++) {
            const x = this.samples[i];
            let total = 0;
            
            for (let k = 0; k < componentCount; k++) {
                const comp = this.components[k];
                const pdf = this.multivariateGaussianPDF(x, comp.mean, comp.covariance);
                this.responsibilities[i][k] = comp.weight * pdf;
                total += this.responsibilities[i][k];
            }
            
            if (total > 0) {
                for (let k = 0; k < componentCount; k++) {
                    this.responsibilities[i][k] /= total;
                }
            } else {
                for (let k = 0; k < componentCount; k++) {
                    this.responsibilities[i][k] = 1.0 / componentCount;
                }
            }
        }
    }
    
    maximizationStep() {
        const sampleCount = this.samples.length;
        const componentCount = this.components.length;
        
        for (let k = 0; k < componentCount; k++) {
            let Nk = 0;
            for (let i = 0; i < sampleCount; i++) {
                Nk += this.responsibilities[i][k];
            }
            
            const newMean = [0, 0, 0];
            for (let i = 0; i < sampleCount; i++) {
                const weightedSample = this.multiplyVectorScalar(
                    this.samples[i],
                    this.responsibilities[i][k]
                );
                for (let d = 0; d < 3; d++) {
                    newMean[d] += weightedSample[d];
                }
            }
            
            for (let d = 0; d < 3; d++) {
                newMean[d] /= Nk;
            }
            
            const newCovariance = this.createZeroMatrix(3, 3);
            for (let i = 0; i < sampleCount; i++) {
                const diff = this.subtractVectors(this.samples[i], newMean);
                const outer = this.outerProduct(diff, diff);
                const weightedOuter = outer.map(row => 
                    row.map(val => val * this.responsibilities[i][k])
                );
                
                for (let d1 = 0; d1 < 3; d1++) {
                    for (let d2 = 0; d2 < 3; d2++) {
                        newCovariance[d1][d2] += weightedOuter[d1][d2];
                    }
                }
            }
            
            for (let d1 = 0; d1 < 3; d1++) {
                for (let d2 = 0; d2 < 3; d2++) {
                    newCovariance[d1][d2] /= Nk;
                    if (d1 === d2) {
                        newCovariance[d1][d2] += 1e-6;
                    }
                }
            }
            
            this.components[k].mean = newMean;
            this.components[k].covariance = newCovariance;
            this.components[k].weight = Nk / sampleCount;
        }
    }
    
    trainStep() {
        this.expectationStep();
        this.maximizationStep();
        this.iteration++;
        this.updateVisualization();
        this.updateStats();
        this.updateComponentsInfo();
    }
    
    createVisualization() {
        this.clearVisualization();
        this.createSamplePoints();
        this.createComponentVisualizations();
    }
    
    clearVisualization() {
        if (this.samplePoints) {
            this.scene.remove(this.samplePoints);
            this.samplePoints.geometry.dispose();
            this.samplePoints.material.dispose();
        }
        
        for (const mesh of this.componentMeshes) {
            this.scene.remove(mesh);
            if (mesh.geometry) mesh.geometry.dispose();
            if (mesh.material) {
                if (Array.isArray(mesh.material)) {
                    mesh.material.forEach(m => m.dispose());
                } else {
                    mesh.material.dispose();
                }
            }
        }
        this.componentMeshes = [];
        
        for (const point of this.meanPoints) {
            this.scene.remove(point);
            if (point.geometry) point.geometry.dispose();
            if (point.material) point.material.dispose();
        }
        this.meanPoints = [];
    }
    
    createSamplePoints() {
        if (!this.showSamples) return;
        
        const geometry = new THREE.BufferGeometry();
        const positions = [];
        const colors = [];
        
        for (let i = 0; i < this.samples.length; i++) {
            const sample = this.samples[i];
            const componentIndex = this.sampleAssignments[i];
            const color = new THREE.Color(this.componentColors[componentIndex % this.componentColors.length]);
            
            positions.push(sample[0], sample[1], sample[2]);
            colors.push(color.r, color.g, color.b);
        }
        
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
        geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
        
        const material = new THREE.PointsMaterial({
            size: 0.08,
            vertexColors: true,
            transparent: true,
            opacity: 0.8
        });
        
        this.samplePoints = new THREE.Points(geometry, material);
        this.scene.add(this.samplePoints);
    }
    
    createComponentVisualizations() {
        if (!this.showEllipsoids) return;
        
        for (let i = 0; i < this.components.length; i++) {
            const component = this.components[i];
            this.createEllipsoidForComponent(component, i);
            this.createMeanPoint(component, i);
        }
    }
    
    createEllipsoidForComponent(component, index) {
        const { mean, covariance, weight, color } = component;
        
        const { eigenvalues, eigenvectors } = this.eigenDecomposition(covariance);
        
        const scaleX = 2 * Math.sqrt(Math.abs(eigenvalues[0]));
        const scaleY = 2 * Math.sqrt(Math.abs(eigenvalues[1]));
        const scaleZ = 2 * Math.sqrt(Math.abs(eigenvalues[2]));
        
        const geometry = new THREE.SphereGeometry(1, 32, 32);
        
        let opacity = this.ellipsoidOpacity;
        let sizeScale = 1;
        
        if (this.weightDisplay === 'size' || this.weightDisplay === 'both') {
            sizeScale = weight * this.components.length;
        }
        
        if (this.weightDisplay === 'opacity' || this.weightDisplay === 'both') {
            opacity = 0.2 + weight * 0.6;
        }
        
        const material = new THREE.MeshPhongMaterial({
            color: color,
            transparent: true,
            opacity: opacity,
            side: THREE.DoubleSide,
            shininess: 30
        });
        
        const ellipsoid = new THREE.Mesh(geometry, material);
        
        ellipsoid.position.set(mean[0], mean[1], mean[2]);
        ellipsoid.scale.set(scaleX * sizeScale, scaleY * sizeScale, scaleZ * sizeScale);
        
        const rotationMatrix = new THREE.Matrix4();
        rotationMatrix.set(
            eigenvectors[0][0], eigenvectors[0][1], eigenvectors[0][2], 0,
            eigenvectors[1][0], eigenvectors[1][1], eigenvectors[1][2], 0,
            eigenvectors[2][0], eigenvectors[2][1], eigenvectors[2][2], 0,
            0, 0, 0, 1
        );
        ellipsoid.setRotationFromMatrix(rotationMatrix);
        
        this.scene.add(ellipsoid);
        this.componentMeshes.push(ellipsoid);
        
        const wireframeMaterial = new THREE.MeshBasicMaterial({
            color: color,
            wireframe: true,
            transparent: true,
            opacity: opacity * 0.5
        });
        const wireframe = new THREE.Mesh(geometry, wireframeMaterial);
        wireframe.position.copy(ellipsoid.position);
        wireframe.scale.copy(ellipsoid.scale);
        wireframe.setRotationFromMatrix(rotationMatrix);
        
        this.scene.add(wireframe);
        this.componentMeshes.push(wireframe);
    }
    
    createMeanPoint(component, index) {
        const { mean, color } = component;
        
        const geometry = new THREE.SphereGeometry(0.15, 16, 16);
        const material = new THREE.MeshPhongMaterial({
            color: color,
            emissive: color,
            emissiveIntensity: 0.3,
            shininess: 100
        });
        
        const point = new THREE.Mesh(geometry, material);
        point.position.set(mean[0], mean[1], mean[2]);
        
        this.scene.add(point);
        this.meanPoints.push(point);
    }
    
    eigenDecomposition(matrix) {
        const n = matrix.length;
        
        const D = matrix.map((row, i) => [...row]);
        const V = this.createIdentityMatrix(n);
        
        const maxIterations = 100;
        const tolerance = 1e-10;
        
        for (let iter = 0; iter < maxIterations; iter++) {
            let p = 0, q = 1;
            let maxOffDiag = Math.abs(D[0][1]);
            
            for (let i = 0; i < n; i++) {
                for (let j = i + 1; j < n; j++) {
                    if (Math.abs(D[i][j]) > maxOffDiag) {
                        maxOffDiag = Math.abs(D[i][j]);
                        p = i;
                        q = j;
                    }
                }
            }
            
            if (maxOffDiag < tolerance) break;
            
            const theta = 0.5 * Math.atan2(2 * D[p][q], D[q][q] - D[p][p]);
            const c = Math.cos(theta);
            const s = Math.sin(theta);
            
            const G = this.createIdentityMatrix(n);
            G[p][p] = c;
            G[q][q] = c;
            G[p][q] = s;
            G[q][p] = -s;
            
            const Gt = this.transposeMatrix(G);
            const temp = this.multiplyMatrixMatrix(Gt, D);
            const newD = this.multiplyMatrixMatrix(temp, G);
            
            for (let i = 0; i < n; i++) {
                for (let j = 0; j < n; j++) {
                    D[i][j] = newD[i][j];
                }
            }
            
            const newV = this.multiplyMatrixMatrix(V, G);
            for (let i = 0; i < n; i++) {
                for (let j = 0; j < n; j++) {
                    V[i][j] = newV[i][j];
                }
            }
        }
        
        const eigenvalues = [];
        for (let i = 0; i < n; i++) {
            eigenvalues.push(D[i][i]);
        }
        
        const sortedIndices = eigenvalues
            .map((val, idx) => ({ val, idx }))
            .sort((a, b) => b.val - a.val)
            .map(item => item.idx);
        
        const sortedEigenvalues = sortedIndices.map(i => eigenvalues[i]);
        const sortedEigenvectors = sortedIndices.map(i => V.map(row => row[i]));
        
        return {
            eigenvalues: sortedEigenvalues,
            eigenvectors: sortedEigenvectors
        };
    }
    
    createIdentityMatrix(n) {
        const matrix = this.createZeroMatrix(n, n);
        for (let i = 0; i < n; i++) {
            matrix[i][i] = 1;
        }
        return matrix;
    }
    
    updateVisualization() {
        for (const mesh of this.componentMeshes) {
            this.scene.remove(mesh);
            if (mesh.geometry) mesh.geometry.dispose();
            if (mesh.material) {
                if (Array.isArray(mesh.material)) {
                    mesh.material.forEach(m => m.dispose());
                } else {
                    mesh.material.dispose();
                }
            }
        }
        this.componentMeshes = [];
        
        for (const point of this.meanPoints) {
            this.scene.remove(point);
            if (point.geometry) point.geometry.dispose();
            if (point.material) point.material.dispose();
        }
        this.meanPoints = [];
        
        if (this.showEllipsoids) {
            for (let i = 0; i < this.components.length; i++) {
                const component = this.components[i];
                this.createEllipsoidForComponent(component, i);
                this.createMeanPoint(component, i);
            }
        }
    }
    
    updateStats() {
        document.getElementById('iteration-count').textContent = this.iteration;
        document.getElementById('sample-count').textContent = this.samples.length;
        document.getElementById('component-count').textContent = this.components.length;
    }
    
    updateComponentsInfo() {
        const container = document.getElementById('components-info');
        if (this.components.length === 0) {
            container.innerHTML = '请先生成 GMM';
            return;
        }
        
        let html = '';
        for (let i = 0; i < this.components.length; i++) {
            const comp = this.components[i];
            const color = new THREE.Color(comp.color);
            const hexColor = '#' + color.getHexString();
            
            html += `
                <div class="component-info">
                    <span class="color-indicator" style="background-color: ${hexColor}"></span>
                    <strong>Component ${i + 1}</strong><br>
                    权重: ${(comp.weight * 100).toFixed(1)}%<br>
                    均值: (${comp.mean[0].toFixed(2)}, ${comp.mean[1].toFixed(2)}, ${comp.mean[2].toFixed(2)})
                </div>
            `;
        }
        container.innerHTML = html;
    }
    
    setupEventListeners() {
        document.getElementById('generate-btn').addEventListener('click', () => {
            const componentCount = parseInt(document.getElementById('component-count-input').value);
            const sampleCount = parseInt(document.getElementById('sample-count-input').value);
            const seed = parseInt(document.getElementById('seed-input').value);
            this.generateGMM(componentCount, sampleCount, seed);
        });
        
        document.getElementById('step-btn').addEventListener('click', () => {
            if (this.components.length > 0) {
                this.trainStep();
            }
        });
        
        document.getElementById('reset-btn').addEventListener('click', () => {
            if (this.trueComponents.length > 0) {
                this.initializeEM();
                this.createVisualization();
                this.updateStats();
                this.updateComponentsInfo();
            }
        });
        
        document.getElementById('training-mode').addEventListener('change', (e) => {
            this.setTrainingMode(e.target.value);
        });
        
        document.getElementById('training-speed').addEventListener('input', (e) => {
            this.trainingSpeed = parseInt(e.target.value);
            document.getElementById('speed-value').textContent = this.trainingSpeed + ' ms';
            
            if (this.trainingInterval) {
                clearInterval(this.trainingInterval);
                this.trainingInterval = setInterval(() => {
                    if (this.components.length > 0) {
                        this.trainStep();
                    }
                }, this.trainingSpeed);
            }
        });
        
        document.getElementById('show-samples').addEventListener('change', (e) => {
            this.showSamples = e.target.value === 'true';
            this.updateSampleVisibility();
        });
        
        document.getElementById('show-ellipsoids').addEventListener('change', (e) => {
            this.showEllipsoids = e.target.value === 'true';
            this.updateEllipsoidVisibility();
        });
        
        document.getElementById('ellipsoid-opacity').addEventListener('input', (e) => {
            this.ellipsoidOpacity = parseFloat(e.target.value);
            if (this.showEllipsoids && this.components.length > 0) {
                this.updateVisualization();
            }
        });
        
        document.getElementById('weight-display').addEventListener('change', (e) => {
            this.weightDisplay = e.target.value;
            if (this.showEllipsoids && this.components.length > 0) {
                this.updateVisualization();
            }
        });
    }
    
    setTrainingMode(mode) {
        if (this.trainingInterval) {
            clearInterval(this.trainingInterval);
            this.trainingInterval = null;
        }
        
        if (mode === 'auto') {
            this.trainingInterval = setInterval(() => {
                if (this.components.length > 0) {
                    this.trainStep();
                }
            }, this.trainingSpeed);
        }
    }
    
    updateSampleVisibility() {
        if (this.samplePoints) {
            this.samplePoints.visible = this.showSamples;
        }
    }
    
    updateEllipsoidVisibility() {
        for (const mesh of this.componentMeshes) {
            mesh.visible = this.showEllipsoids;
        }
        for (const point of this.meanPoints) {
            point.visible = this.showEllipsoids;
        }
    }
    
    animate() {
        requestAnimationFrame(() => this.animate());
        this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }
    
    onWindowResize() {
        const container = document.getElementById('canvas-container');
        this.camera.aspect = container.clientWidth / container.clientHeight;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(container.clientWidth, container.clientHeight);
    }
    
    reset() {
        this.setTrainingMode('none');
        document.getElementById('training-mode').value = 'none';
        this.clearVisualization();
        this.samples = [];
        this.components = [];
        this.trueComponents = [];
        this.iteration = 0;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    const visualizer = new GMMVisualizer();
    visualizer.generateGMM(3, 1000, 42);
});