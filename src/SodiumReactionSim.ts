import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export interface TelemetryData {
  temperature: number;
  mass: number;
  ph: number;
  stateLabel: string;
}

interface Particle {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  life: number;
  maxLife: number;
  type: 'bubble' | 'smoke' | 'droplet' | 'ember';
}

interface WaveSource {
  x: number;
  z: number;
  time: number;
  amplitude: number;
}

const FLAME_VERTEX_SHADER = `
  uniform float uTime;
  varying vec2 vUv;
  varying float vNoise;

  float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }

  float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
          mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
      mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
          mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z
    );
  }

  void main() {
    vUv = uv;
    vec3 pos = position;
    float heightFactor = clamp(pos.y, 0.0, 1.0);
    float n = noise(vec3(pos.x * 4.5, pos.y * 3.5 - uTime * 9.0, pos.z * 4.5));
    float n2 = noise(vec3(pos.x * 8.0 + uTime * 3.0, pos.y * 6.0 - uTime * 14.0, pos.z * 8.0));
    vNoise = n * 0.65 + n2 * 0.35;

    // Taper top into flickering flame tongues
    float taper = 1.0 - pow(heightFactor, 1.35);
    pos.xz *= taper * (0.75 + vNoise * 0.65);
    pos.x += (n - 0.5) * 0.45 * heightFactor;
    pos.z += (n2 - 0.5) * 0.45 * heightFactor;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const FLAME_FRAGMENT_SHADER = `
  uniform float uIntensity;
  varying vec2 vUv;
  varying float vNoise;

  void main() {
    float h = vUv.y;
    vec3 coreColor = vec3(1.0, 0.96, 0.72);
    vec3 midColor = vec3(1.0, 0.55, 0.05);
    vec3 tipColor = vec3(0.95, 0.18, 0.02);

    vec3 color = mix(coreColor, midColor, smoothstep(0.05, 0.5, h));
    color = mix(color, tipColor, smoothstep(0.45, 0.95, h));

    float alpha = (1.0 - smoothstep(0.35, 1.0, h)) * smoothstep(0.15, 0.75, vNoise + (1.0 - h) * 0.45);
    gl_FragColor = vec4(color * 1.6, alpha * uIntensity);
  }
`;

export class SodiumReactionSim {
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private clock = new THREE.Clock();
  private onTelemetry?: (data: TelemetryData) => void;

  // Lab Objects
  private waterSurfaceGeo!: THREE.CylinderGeometry;
  private waterBasePositions!: Float32Array;
  private waterSurfaceMat!: THREE.MeshPhysicalMaterial;
  private waterBodyMat!: THREE.MeshPhysicalMaterial;
  private sodiumMesh!: THREE.Mesh;
  private sodiumMat!: THREE.MeshStandardMaterial;
  private flameMesh!: THREE.Mesh;
  private flameUniforms!: { uTime: { value: number }; uIntensity: { value: number } };
  private flameLight!: THREE.PointLight;

  // Geometries for morphing cube -> molten sphere
  private cubePos!: Float32Array;
  private spherePos!: Float32Array;

  // Reaction State
  private mass = 1.0;
  private temperature = 22.0;
  private phProgress = 0.0;
  private ignited = false;
  private inWater = false;
  private pos = new THREE.Vector3(0, 2.5, 0);
  private vel = new THREE.Vector3(0, 0, 0);

  // Particles & Waves
  private particles: Particle[] = [];
  private waves: WaveSource[] = [];
  private sphereGeo = new THREE.SphereGeometry(1, 8, 8);
  private beakerRadius = 2.2;

  constructor(container: HTMLElement, onTelemetry?: (data: TelemetryData) => void) {
    this.onTelemetry = onTelemetry;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xdbeafe);
    this.scene.fog = new THREE.FogExp2(0xdbeafe, 0.045);

    this.camera = new THREE.PerspectiveCamera(44, container.clientWidth / container.clientHeight, 0.1, 100);
    this.camera.position.set(0, 3.3, 6.8);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.shadowMap.enabled = true;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.set(0, 0.25, 0);

    this.setupLightingAndLabBench();
    this.setupGraduatedBeakerAndWater();
    this.setupSodium();
    this.setupVolumetricShaderFlame();

    window.addEventListener('resize', () => this.onResize(container));
    this.animate();
  }

  private setupLightingAndLabBench(): void {
    const ambient = new THREE.AmbientLight(0xdbeafe, 0.55);
    this.scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
    keyLight.position.set(4.5, 8.5, 5.5);
    keyLight.castShadow = true;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x60a5fa, 0.8);
    rimLight.position.set(-5, 4, -4);
    this.scene.add(rimLight);

    // Dark slate laboratory countertop
    const benchGeo = new THREE.CylinderGeometry(14, 14, 0.4, 64);
    const benchMat = new THREE.MeshStandardMaterial({
      color: 0x161d29,
      roughness: 0.45,
      metalness: 0.15,
    });
    const bench = new THREE.Mesh(benchGeo, benchMat);
    bench.position.y = -2.25;
    bench.receiveShadow = true;
    this.scene.add(bench);

    // Dynamic point light for sodium emission flame
    this.flameLight = new THREE.PointLight(0xff941a, 0, 9);
    this.scene.add(this.flameLight);
  }

  private setupGraduatedBeakerAndWater(): void {
    const r = this.beakerRadius;
    const beakerHeight = 3.1;

    // Borosilicate glass wall
    const glassGeo = new THREE.CylinderGeometry(r, r, beakerHeight, 64, 1, true);
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.2,
      roughness: 0.04,
      transmission: 0.92,
      ior: 1.47,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const beakerWall = new THREE.Mesh(glassGeo, glassMat);
    beakerWall.position.y = -0.5;
    this.scene.add(beakerWall);

    // Thick glass base
    const baseGeo = new THREE.CylinderGeometry(r + 0.04, r + 0.04, 0.14, 64);
    const baseMat = new THREE.MeshPhysicalMaterial({
      color: 0xe2e8f0,
      transparent: true,
      opacity: 0.45,
      roughness: 0.1,
    });
    const beakerBase = new THREE.Mesh(baseGeo, baseMat);
    beakerBase.position.y = -1.98;
    this.scene.add(beakerBase);

    // Glass lip rim at top
    const rimGeo = new THREE.TorusGeometry(r, 0.035, 16, 64);
    rimGeo.rotateX(Math.PI / 2);
    const rim = new THREE.Mesh(rimGeo, baseMat);
    rim.position.y = 1.05;
    this.scene.add(rim);

    // Graduated measurement markings on front of beaker
    const markMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.45 });
    for (let i = 1; i <= 4; i++) {
      const y = -1.6 + i * 0.55;
      const width = i % 2 === 0 ? 0.32 : 0.18;
      const tickGeo = new THREE.PlaneGeometry(width, 0.018);
      const tick = new THREE.Mesh(tickGeo, markMat);
      tick.position.set(0, y, r + 0.005);
      this.scene.add(tick);
    }

    // Water Body Cylinder (below surface)
    const waterHeight = 1.9;
    const bodyGeo = new THREE.CylinderGeometry(r - 0.03, r - 0.03, waterHeight, 64);
    this.waterBodyMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xcbeafe),
      transparent: true,
      opacity: 0.58,
      roughness: 0.08,
      transmission: 0.65,
      depthWrite: false,
    });
    const waterBody = new THREE.Mesh(bodyGeo, this.waterBodyMat);
    waterBody.position.y = -waterHeight / 2 - 0.01;
    this.scene.add(waterBody);

    // High-resolution interactive water surface disc for 3D vertex waves (y = 0)
    this.waterSurfaceGeo = new THREE.CylinderGeometry(r - 0.03, r - 0.03, 0.02, 64, 1, false);
    // Subdivide top cap using a custom radial grid disc for smooth ripples
    this.waterSurfaceGeo.dispose();
    const radialDisc = new THREE.CircleGeometry(r - 0.03, 72);
    radialDisc.rotateX(-Math.PI / 2);
    // Subdivide triangles by tessellating via Ring/Grid approach: use a high-seg Plane clipped to circle
    radialDisc.dispose();

    const gridGeo = new THREE.PlaneGeometry((r - 0.03) * 2, (r - 0.03) * 2, 72, 72);
    gridGeo.rotateX(-Math.PI / 2);
    const posAttr = gridGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) {
      const vx = posAttr.getX(i);
      const vz = posAttr.getZ(i);
      const dist = Math.hypot(vx, vz);
      if (dist > r - 0.03) {
        const scale = (r - 0.03) / dist;
        posAttr.setX(i, vx * scale);
        posAttr.setZ(i, vz * scale);
      }
    }
    gridGeo.computeVertexNormals();
    this.waterBasePositions = new Float32Array(posAttr.array);

    this.waterSurfaceMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xdbf2ff),
      transparent: true,
      opacity: 0.78,
      roughness: 0.05,
      metalness: 0.05,
      reflectivity: 0.9,
    });
    const waterSurface = new THREE.Mesh(gridGeo, this.waterSurfaceMat);
    this.waterSurfaceGeo = gridGeo as unknown as THREE.CylinderGeometry;
    this.scene.add(waterSurface);

    // Meniscus ring where water meets glass wall
    const meniscusGeo = new THREE.TorusGeometry(r - 0.035, 0.016, 12, 64);
    meniscusGeo.rotateX(Math.PI / 2);
    const meniscus = new THREE.Mesh(meniscusGeo, this.waterSurfaceMat);
    meniscus.position.y = 0.01;
    this.scene.add(meniscus);
  }

  private setupSodium(): void {
    const geo = new THREE.BoxGeometry(0.46, 0.46, 0.46, 14, 14, 14);
    const posAttr = geo.attributes.position;
    this.cubePos = new Float32Array(posAttr.array);
    this.spherePos = new Float32Array(posAttr.array.length);

    const v = new THREE.Vector3();
    const radius = 0.28;
    for (let i = 0; i < posAttr.count; i++) {
      v.fromBufferAttribute(posAttr, i).normalize().multiplyScalar(radius);
      this.spherePos[i * 3] = v.x;
      this.spherePos[i * 3 + 1] = v.y;
      this.spherePos[i * 3 + 2] = v.z;
    }

    this.sodiumMat = new THREE.MeshStandardMaterial({
      color: 0x9aa0a6,
      metalness: 0.88,
      roughness: 0.75,
    });
    this.sodiumMesh = new THREE.Mesh(geo, this.sodiumMat);
    this.sodiumMesh.visible = false;
    this.scene.add(this.sodiumMesh);
  }

  private setupVolumetricShaderFlame(): void {
    const flameGeo = new THREE.CylinderGeometry(0.18, 0.34, 1.15, 28, 24, true);
    flameGeo.translate(0, 0.52, 0);

    this.flameUniforms = {
      uTime: { value: 0 },
      uIntensity: { value: 0 },
    };

    const flameMat = new THREE.ShaderMaterial({
      vertexShader: FLAME_VERTEX_SHADER,
      fragmentShader: FLAME_FRAGMENT_SHADER,
      uniforms: this.flameUniforms,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.flameMesh = new THREE.Mesh(flameGeo, flameMat);
    this.flameMesh.visible = false;
    this.scene.add(this.flameMesh);
  }

  public dropSodium(chunkSize = 1.0): void {
    this.mass = chunkSize;
    this.temperature = 22.0;
    this.ignited = false;
    this.inWater = false;
    this.pos.set((Math.random() - 0.5) * 0.35, 2.3, (Math.random() - 0.5) * 0.35);
    this.vel.set(0, -1.6, 0);

    const posAttr = this.sodiumMesh.geometry.attributes.position as THREE.BufferAttribute;
    posAttr.array.set(this.cubePos);
    posAttr.needsUpdate = true;
    this.sodiumMesh.geometry.computeVertexNormals();

    this.sodiumMat.roughness = 0.75;
    this.sodiumMat.color.setHex(0x9aa0a6);
    this.sodiumMesh.visible = true;
    this.flameMesh.visible = false;
    this.flameLight.intensity = 0;
  }

  public resetWater(): void {
    this.phProgress = 0;
    this.waterBodyMat.color.setHex(0xcbeafe);
    this.waterSurfaceMat.color.setHex(0xdbf2ff);
  }

  private triggerWave(x: number, z: number, amplitude: number): void {
    this.waves.push({ x, z, time: 0, amplitude });
    if (this.waves.length > 14) this.waves.shift();
  }

  private spawnSplashDroplets(origin: THREE.Vector3, count: number, power: number): void {
    const dropMat = new THREE.MeshPhysicalMaterial({
      color: this.waterSurfaceMat.color,
      transparent: true,
      opacity: 0.88,
      roughness: 0.04,
    });

    for (let i = 0; i < count; i++) {
      const mesh = new THREE.Mesh(this.sphereGeo, dropMat);
      mesh.scale.setScalar(0.018 + Math.random() * 0.028);
      mesh.position.copy(origin);
      mesh.position.y = 0.03;

      const angle = Math.random() * Math.PI * 2;
      const speed = (0.45 + Math.random() * 0.95) * power;
      const vel = new THREE.Vector3(
        Math.cos(angle) * speed,
        (1.5 + Math.random() * 1.9) * power,
        Math.sin(angle) * speed
      );

      this.scene.add(mesh);
      this.particles.push({ mesh, vel, life: 0, maxLife: 1.6, type: 'droplet' });
    }
  }

  private spawnReactionParticles(origin: THREE.Vector3, ignited: boolean): void {
    // White NaOH aerosol smoke / steam
    const smokeMat = new THREE.MeshBasicMaterial({
      color: 0xf8fafc,
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
    });
    const smoke = new THREE.Mesh(this.sphereGeo, smokeMat);
    smoke.scale.setScalar(0.07 + Math.random() * 0.08);
    smoke.position.copy(origin).add(new THREE.Vector3((Math.random() - 0.5) * 0.14, 0.12, (Math.random() - 0.5) * 0.14));
    this.scene.add(smoke);
    this.particles.push({
      mesh: smoke,
      vel: new THREE.Vector3((Math.random() - 0.5) * 0.35, 0.9 + Math.random() * 0.65, (Math.random() - 0.5) * 0.35),
      life: 0,
      maxLife: 1.15,
      type: 'smoke',
    });

    // Underwater H2 fizz bubbles
    const bubbleMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.75 });
    const bubble = new THREE.Mesh(this.sphereGeo, bubbleMat);
    bubble.scale.setScalar(0.024);
    bubble.position.copy(origin).add(new THREE.Vector3((Math.random() - 0.5) * 0.22, -0.05, (Math.random() - 0.5) * 0.22));
    this.scene.add(bubble);
    this.particles.push({
      mesh: bubble,
      vel: new THREE.Vector3((Math.random() - 0.5) * 0.45, 0.55, (Math.random() - 0.5) * 0.45),
      life: 0,
      maxLife: 0.35,
      type: 'bubble',
    });

    // Glowing sodium ember sparks when burning
    if (ignited && Math.random() < 0.55) {
      const emberMat = new THREE.MeshBasicMaterial({ color: 0xffb703 });
      const ember = new THREE.Mesh(this.sphereGeo, emberMat);
      ember.scale.setScalar(0.015);
      ember.position.copy(origin).add(new THREE.Vector3(0, 0.15, 0));
      this.scene.add(ember);
      this.particles.push({
        mesh: ember,
        vel: new THREE.Vector3((Math.random() - 0.5) * 1.4, 1.6 + Math.random() * 1.5, (Math.random() - 0.5) * 1.4),
        life: 0,
        maxLife: 0.55,
        type: 'ember',
      });
    }
  }

  private updateWaterWaves(dt: number, elapsed: number): void {
    const posAttr = this.waterSurfaceGeo.attributes.position as THREE.BufferAttribute;

    for (let i = this.waves.length - 1; i >= 0; i--) {
      this.waves[i].time += dt;
      if (this.waves[i].time > 2.4) this.waves.splice(i, 1);
    }

    for (let i = 0; i < posAttr.count; i++) {
      const bx = this.waterBasePositions[i * 3];
      const bz = this.waterBasePositions[i * 3 + 2];

      // Subtle ambient shimmer
      let y = Math.sin(bx * 3.0 + elapsed * 2.2) * Math.cos(bz * 3.0 + elapsed * 1.9) * 0.004;

      // Dynamic expanding impact & skittering ripples
      for (let w = 0; w < this.waves.length; w++) {
        const wave = this.waves[w];
        const dist = Math.hypot(bx - wave.x, bz - wave.z);
        const waveRadius = wave.time * 1.65;
        const diff = dist - waveRadius;
        if (Math.abs(diff) < 0.35) {
          const decay = Math.exp(-wave.time * 1.8) * Math.exp(-diff * diff * 18.0);
          y += Math.cos(diff * 18.0) * wave.amplitude * decay;
        }
      }

      posAttr.setY(i, y);
    }

    posAttr.needsUpdate = true;
    this.waterSurfaceGeo.computeVertexNormals();
  }

  private updatePhysics(dt: number, elapsed: number): void {
    let stateLabel = this.mass <= 0.01 ? 'Dissolved' : 'Falling';

    if (this.mass > 0.01) {
      const radius = 0.25 * Math.cbrt(this.mass);
      this.vel.y -= 9.8 * dt;

      if (this.pos.y - radius <= 0) {
        if (!this.inWater) {
          this.inWater = true;
          this.spawnSplashDroplets(this.pos, 22, 1.15);
          this.triggerWave(this.pos.x, this.pos.z, 0.055);
        }

        const submergedDepth = Math.min(1, (radius - this.pos.y) / (2 * radius));
        this.vel.y += 14.8 * submergedDepth * dt;
        this.vel.multiplyScalar(0.92);

        // Fast dissolution rate proportional to surface area
        const dissolveRate = 0.44 * Math.pow(this.mass, 0.66);
        this.mass = Math.max(0, this.mass - dissolveRate * dt);
        this.temperature += dissolveRate * 330 * dt;

        // Erratic hydrogen propulsion
        const thrust = dissolveRate * 18.5 * dt;
        this.vel.x += (Math.random() - 0.5) * thrust;
        this.vel.z += (Math.random() - 0.5) * thrust;

        // Phenolphthalein pink shift
        this.phProgress = Math.min(1, this.phProgress + dissolveRate * 0.36 * dt);
        this.waterBodyMat.color.lerpColors(new THREE.Color(0xcbeafe), new THREE.Color(0xff1486), this.phProgress);
        this.waterSurfaceMat.color.lerpColors(new THREE.Color(0xdbf2ff), new THREE.Color(0xff2a93), this.phProgress);

        // Vertex morphing: solid cube -> molten silver sphere
        const meltFactor = THREE.MathUtils.clamp((this.temperature - 60) / 50, 0, 1);
        if (meltFactor > 0) {
          stateLabel = 'Molten Sphere';
          const posAttr = this.sodiumMesh.geometry.attributes.position as THREE.BufferAttribute;
          for (let i = 0; i < posAttr.array.length; i++) {
            posAttr.array[i] = THREE.MathUtils.lerp(this.cubePos[i], this.spherePos[i], meltFactor);
          }
          posAttr.needsUpdate = true;
          this.sodiumMesh.geometry.computeVertexNormals();
          this.sodiumMat.roughness = THREE.MathUtils.lerp(0.75, 0.04, meltFactor);
          this.sodiumMat.color.setHex(0xf1f5f9);
        } else {
          stateLabel = 'Fizzing Solid';
        }

        // Hydrogen ignition -> 3D GLSL volumetric flame + splash crown
        if (this.temperature >= 180 && !this.ignited) {
          this.ignited = true;
          this.flameMesh.visible = true;
          this.spawnSplashDroplets(this.pos, 26, 1.45);
          this.triggerWave(this.pos.x, this.pos.z, 0.075);
        }

        if (this.ignited) stateLabel = 'Ignited (H₂ Flame)';

        if (Math.random() < 0.75) this.spawnReactionParticles(this.pos, this.ignited);
        if (Math.random() < 0.25) this.spawnSplashDroplets(this.pos, 2, 0.65);
        if (Math.random() < 0.22) this.triggerWave(this.pos.x, this.pos.z, 0.018);
      }

      // Integrate & constrain inside beaker
      this.pos.addScaledVector(this.vel, dt);
      const distFromCenter = Math.hypot(this.pos.x, this.pos.z);
      const maxDist = this.beakerRadius - 0.12 - radius;
      if (distFromCenter > maxDist) {
        const nx = this.pos.x / distFromCenter;
        const nz = this.pos.z / distFromCenter;
        this.pos.x = nx * maxDist;
        this.pos.z = nz * maxDist;
        this.vel.x *= -0.7;
        this.vel.z *= -0.7;
      }

      const scale = Math.cbrt(this.mass);
      this.sodiumMesh.position.copy(this.pos);
      this.sodiumMesh.scale.setScalar(Math.max(0.001, scale));

      if (this.ignited) {
        this.flameMesh.position.copy(this.pos);
        this.flameMesh.position.y += radius * 0.35;
        const fScale = Math.cbrt(this.mass) * (0.95 + Math.sin(elapsed * 32) * 0.15);
        this.flameMesh.scale.setScalar(fScale);
        this.flameUniforms.uTime.value = elapsed;
        this.flameUniforms.uIntensity.value = THREE.MathUtils.clamp(this.mass * 1.6, 0.2, 1.0);

        this.flameLight.position.copy(this.flameMesh.position).add(new THREE.Vector3(0, 0.35, 0));
        this.flameLight.intensity = (2.8 + Math.sin(elapsed * 42) * 0.9) * Math.cbrt(this.mass);
      }
    } else {
      this.sodiumMesh.visible = false;
      this.flameMesh.visible = false;
      this.flameLight.intensity = 0;
      this.temperature = THREE.MathUtils.lerp(this.temperature, 24.0, dt * 1.5);
    }

    if (this.onTelemetry) {
      this.onTelemetry({
        temperature: this.temperature,
        mass: this.mass,
        ph: 7.0 + this.phProgress * 6.4,
        stateLabel,
      });
    }
  }

  private updateParticles(dt: number): void {
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life += dt;

      if (p.type === 'droplet') {
        p.vel.y -= 9.8 * dt;
        p.mesh.position.addScaledVector(p.vel, dt);

        if (p.mesh.position.y <= 0 && p.vel.y < 0) {
          if (Math.hypot(p.mesh.position.x, p.mesh.position.z) < this.beakerRadius - 0.08) {
            this.triggerWave(p.mesh.position.x, p.mesh.position.z, 0.016);
          }
          this.scene.remove(p.mesh);
          this.particles.splice(i, 1);
          continue;
        }
      } else {
        if (p.type === 'ember') p.vel.y -= 3.5 * dt;
        p.mesh.position.addScaledVector(p.vel, dt);
        if (p.type === 'smoke') {
          p.mesh.scale.addScalar(0.38 * dt);
          (p.mesh.material as THREE.MeshBasicMaterial).opacity = 0.36 * (1 - p.life / p.maxLife);
        }
      }

      if (p.life >= p.maxLife) {
        this.scene.remove(p.mesh);
        this.particles.splice(i, 1);
      }
    }
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const elapsed = this.clock.getElapsedTime();

    this.updatePhysics(dt, elapsed);
    this.updateWaterWaves(dt, elapsed);
    this.updateParticles(dt);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  private onResize(container: HTMLElement): void {
    this.camera.aspect = container.clientWidth / container.clientHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(container.clientWidth, container.clientHeight);
  }
}
