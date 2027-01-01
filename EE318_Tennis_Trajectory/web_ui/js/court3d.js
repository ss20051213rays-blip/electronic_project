/**
 * court3d.js - Three.js 3D 虚拟网球场与自适应空间盒平滑插值渲染引擎
 * 坐标系约定：世界坐标系 W，Y_w = 0 为场地地面，Y_w 竖直向上，X_w 为横向，Z_w 为纵深方向
 * 性能优化：
 * 1. 自适应空间盒采用单例 Unit-Box 几何体与材质复用，零每帧 GC 与零 WebGL 显存泄漏
 * 2. 空间盒尺寸与位姿支持平滑线性插值 (Lerp) 动画过渡
 * 3. 落地置信度椭圆脉冲动画与地面投影优化
 * 4. 完整的资源销毁 dispose() 机制与 Page Visibility API 后台休眠防发热
 */

class Court3DVisualizer {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    if (!this.container) {
      console.error(`Container #${containerId} not found`);
      return;
    }

    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.rafId = null;
    this.isDisposed = false;
    this.isVisible = true;

    // 核心网球与追踪对象
    this.ballMesh = null;
    this.ballDropLine = null;
    this.ballShadow = null;
    this.trajectoryLine = null;
    this.trajectoryPoints = [];
    this.maxTrajectoryPoints = 250;

    // 自适应空间盒 (Unit Cube [1,1,1] 几何体复用 + Scale/Position 动态 Lerp 变换)
    this.adaptiveBox = null;
    this.adaptiveBoxMat = null;
    this.baseBoxSize = 2.0;
    this.targetBoxBounds = {
      minX: -1.0, maxX: 1.0,
      minY: 0.0,  maxY: 2.0,
      minZ: -1.0, maxZ: 1.0
    };
    this.currentBoxBounds = {
      minX: -1.0, maxX: 1.0,
      minY: 0.0,  maxY: 2.0,
      minZ: -1.0, maxZ: 1.0
    };
    this.isBoxExpanded = false;

    // 鹰眼落点预测与置信度椭圆
    this.landingMarker = null;
    this.landingEllipse = null;
    this.landingPulsePhase = 0;

    // 计时器与时钟
    this.clock = (typeof THREE !== 'undefined' && THREE.Clock) ? new THREE.Clock() : null;

    // 事件处理函数引用
    this._onResize = () => this.onResize();
    this._onVisibilityChange = () => this.handleVisibilityChange();

    this.init();
  }

  init() {
    const width = Math.max(1, this.container.clientWidth || 600);
    const height = Math.max(1, this.container.clientHeight || 400);

    // 1. 场景创建
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0f1d);
    this.scene.fog = new THREE.FogExp2(0x0a0f1d, 0.018);

    // 2. 视角相机 (45° 透视机位)
    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    this.setCameraPreset('orbit');

    // 3. WebGL 渲染器 (抗锯齿 + Retina dpr 优化)
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.container.appendChild(this.renderer.domElement);

    // 4. 视角控制器 (OrbitControls)
    if (typeof THREE.OrbitControls !== 'undefined') {
      this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.05;
      this.controls.maxPolarAngle = Math.PI - 0.02;
      this.controls.minDistance = 2.0;
      this.controls.maxDistance = 50.0;
      this.controls.target.set(0, 1.0, 0);
    }

    // 5. 真实环境光与直射聚光
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.75);
    this.scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0xffffff, 0.95);
    dirLight.position.set(10, 20, 15);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.width = 1024;
    dirLight.shadow.mapSize.height = 1024;
    dirLight.shadow.camera.near = 5;
    dirLight.shadow.camera.far = 45;
    dirLight.shadow.camera.left = -15;
    dirLight.shadow.camera.right = 15;
    dirLight.shadow.camera.top = 20;
    dirLight.shadow.camera.bottom = -5;
    this.scene.add(dirLight);

    // 6. Build a world-space XYZ coordinate frame. Ball coordinates are metres.
    this.buildCoordinateAxes();
    this.buildBallAndTrackers();
    this.buildLandingPrediction();

    // 7. 事件监听 (视口缩放与页面可见性省电)
    window.addEventListener('resize', this._onResize);
    document.addEventListener('visibilitychange', this._onVisibilityChange);

    // 8. 启动渲染主循环
    this.animate();
  }

  buildCoordinateAxes() {
    const axisLength = 2.5;
    const grid = new THREE.GridHelper(5, 20, 0x365451, 0x203633);
    grid.position.y = 0;
    this.scene.add(grid);

    const axes = [
      { name: 'X', color: 0xff746c, direction: new THREE.Vector3(1, 0, 0) },
      { name: 'Y', color: 0x8ddf9b, direction: new THREE.Vector3(0, 1, 0) },
      { name: 'Z', color: 0x79bbff, direction: new THREE.Vector3(0, 0, 1) },
    ];
    for (const axis of axes) {
      this.scene.add(new THREE.ArrowHelper(axis.direction, new THREE.Vector3(0, 0, 0), axisLength,
        axis.color, 0.15, 0.09));
      const texture = document.createElement('canvas');
      texture.width = 128; texture.height = 64;
      const brush = texture.getContext('2d');
      brush.font = 'bold 34px sans-serif';
      brush.fillStyle = `#${axis.color.toString(16).padStart(6, '0')}`;
      brush.textAlign = 'center';
      brush.fillText(`+${axis.name} (m)`, 64, 42);
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(texture),
        transparent: true, depthTest: false }));
      label.scale.set(0.72, 0.36, 1);
      label.position.copy(axis.direction.clone().multiplyScalar(axisLength + 0.28));
      this.scene.add(label);
    }

    const origin = new THREE.Mesh(new THREE.SphereGeometry(0.035, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xe7eee8 }));
    this.scene.add(origin);
  }

  buildTennisCourt() {
    const courtGroup = new THREE.Group();
    courtGroup.name = "tennisCourtGroup";

    // 国际标准网球场尺寸 (米): 全长 23.77m, 单打宽 8.23m, 双打宽 10.97m, 发球线距网 6.40m
    const courtLength = 23.77;
    const doublesWidth = 10.97;
    const singlesWidth = 8.23;
    const serviceDist = 6.40;

    // 场地外围缓冲带 (深绿)
    const apronLength = courtLength + 8.0;
    const apronWidth = doublesWidth + 6.0;
    const apronGeo = new THREE.PlaneGeometry(apronWidth, apronLength);
    const apronMat = new THREE.MeshStandardMaterial({
      color: 0x0f291e,
      roughness: 0.85
    });
    const apron = new THREE.Mesh(apronGeo, apronMat);
    apron.rotation.x = -Math.PI / 2;
    apron.position.y = -0.01;
    courtGroup.add(apron);

    // 双打场地区域 (深海蓝)
    const courtGeo = new THREE.PlaneGeometry(doublesWidth, courtLength);
    const courtMat = new THREE.MeshStandardMaterial({
      color: 0x1a365d,
      roughness: 0.65
    });
    const court = new THREE.Mesh(courtGeo, courtMat);
    court.rotation.x = -Math.PI / 2;
    court.receiveShadow = true;
    courtGroup.add(court);

    // 白线材质与线宽辅助
    const lineMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const lineWidth = 0.05; // 5cm 线宽

    const addLine = (x1, z1, x2, z2) => {
      const dx = x2 - x1;
      const dz = z2 - z1;
      const len = Math.hypot(dx, dz);
      const angle = Math.atan2(dz, dx);
      const lineGeo = new THREE.PlaneGeometry(len, lineWidth);
      const line = new THREE.Mesh(lineGeo, lineMat);
      line.rotation.x = -Math.PI / 2;
      line.rotation.z = -angle;
      line.position.set((x1 + x2) / 2, 0.002, (z1 + z2) / 2);
      courtGroup.add(line);
    };

    const halfL = courtLength / 2;
    const halfDoubles = doublesWidth / 2;
    const halfSingles = singlesWidth / 2;

    // 底线
    addLine(-halfDoubles, -halfL, halfDoubles, -halfL);
    addLine(-halfDoubles, halfL, halfDoubles, halfL);

    // 双打边线
    addLine(-halfDoubles, -halfL, -halfDoubles, halfL);
    addLine(halfDoubles, -halfL, halfDoubles, halfL);

    // 单打边线
    addLine(-halfSingles, -halfL, -halfSingles, halfL);
    addLine(halfSingles, -halfL, halfSingles, halfL);

    // 发球线 (两端距中网 6.40m)
    addLine(-halfSingles, -serviceDist, halfSingles, -serviceDist);
    addLine(-halfSingles, serviceDist, halfSingles, serviceDist);

    // 中发球线
    addLine(0, -serviceDist, 0, serviceDist);

    // 底线中心短标记 (中心点)
    addLine(0, -halfL, 0, -halfL + 0.15);
    addLine(0, halfL - 0.15, 0, halfL);

    // 球网 (中央高 0.914m，网柱高 1.07m，宽 12.8m)
    const netWidth = doublesWidth + 1.8;
    const netHeight = 0.95;
    const netGeo = new THREE.PlaneGeometry(netWidth, netHeight);
    const netMat = new THREE.MeshBasicMaterial({
      color: 0x94a3b8,
      wireframe: true,
      transparent: true,
      opacity: 0.35
    });
    const net = new THREE.Mesh(netGeo, netMat);
    net.position.set(0, netHeight / 2, 0);
    courtGroup.add(net);

    // 球网白顶带
    const netTopGeo = new THREE.BoxGeometry(netWidth, 0.06, 0.04);
    const netTopMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const netTop = new THREE.Mesh(netTopGeo, netTopMat);
    netTop.position.set(0, netHeight, 0);
    courtGroup.add(netTop);

    // 两侧网柱
    const postGeo = new THREE.CylinderGeometry(0.04, 0.04, 1.07);
    const postMat = new THREE.MeshStandardMaterial({ color: 0x334155 });
    const postLeft = new THREE.Mesh(postGeo, postMat);
    postLeft.position.set(-netWidth / 2, 1.07 / 2, 0);
    const postRight = new THREE.Mesh(postGeo, postMat);
    postRight.position.set(netWidth / 2, 1.07 / 2, 0);
    courtGroup.add(postLeft);
    courtGroup.add(postRight);

    this.scene.add(courtGroup);
  }

  buildAdaptiveBox() {
    // 性能重点：构建一次标准单位立方体 (1.0 x 1.0 x 1.0)，后续动态缩放平移，完全零 GC
    const unitBoxGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
    const edges = new THREE.EdgesGeometry(unitBoxGeo);
    this.adaptiveBoxMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.65,
      linewidth: 1.5
    });

    this.adaptiveBox = new THREE.LineSegments(edges, this.adaptiveBoxMat);
    // 初始位置：中心 (0, 1.0, 0)，尺寸 2.0m x 2.0m x 2.0m
    this.adaptiveBox.position.set(0, 1.0, 0);
    this.adaptiveBox.scale.set(2.0, 2.0, 2.0);
    this.scene.add(this.adaptiveBox);
  }

  buildBallAndTrackers() {
    // 网球主体 (荧光黄，高光材质，半径 3.35cm)
    const ballGeo = new THREE.SphereGeometry(0.067 / 2, 32, 32);
    const ballMat = new THREE.MeshStandardMaterial({
      color: 0xc8ee00,
      emissive: 0x5a7700,
      roughness: 0.25,
      metalness: 0.1
    });
    this.ballMesh = new THREE.Mesh(ballGeo, ballMat);
    this.ballMesh.castShadow = true;
    this.ballMesh.position.set(0, 1.2, 0);
    this.ballMesh.visible = false;
    this.scene.add(this.ballMesh);

    // 地面投影垂线 (从球心垂落到 Y_w = 0 地面)
    const lineGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 1.2, 0)
    ]);
    const lineMat = new THREE.LineDashedMaterial({
      color: 0x38bdf8,
      dashSize: 0.05,
      gapSize: 0.03,
      transparent: true,
      opacity: 0.75
    });
    this.ballDropLine = new THREE.Line(lineGeo, lineMat);
    this.ballDropLine.visible = false;
    this.ballDropLine.computeLineDistances();
    this.scene.add(this.ballDropLine);

    // 地面投影阴影圆斑
    const shadowGeo = new THREE.RingGeometry(0.02, 0.08, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65
    });
    this.ballShadow = new THREE.Mesh(shadowGeo, shadowMat);
    this.ballShadow.rotation.x = -Math.PI / 2;
    this.ballShadow.position.set(0, 0.005, 0);
    this.ballShadow.visible = false;
    this.scene.add(this.ballShadow);

    // 3D 轨迹曲线 (平滑发光青绿线)
    const trajGeo = new THREE.BufferGeometry();
    const trajMat = new THREE.LineBasicMaterial({
      color: 0x10b981,
      linewidth: 2,
      transparent: true,
      opacity: 0.95
    });
    this.trajectoryLine = new THREE.Line(trajGeo, trajMat);
    this.scene.add(this.trajectoryLine);
  }

  buildLandingPrediction() {
    // 鹰眼预测靶心圆环
    const markerGeo = new THREE.RingGeometry(0.05, 0.12, 32);
    const markerMat = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9
    });
    this.landingMarker = new THREE.Mesh(markerGeo, markerMat);
    this.landingMarker.rotation.x = -Math.PI / 2;
    this.landingMarker.position.set(0, 0.008, 0);
    this.landingMarker.visible = false;
    this.scene.add(this.landingMarker);

    // 95% 置信度误差椭圆
    const ellipseGeo = new THREE.RingGeometry(0.18, 0.22, 48);
    const ellipseMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.75
    });
    this.landingEllipse = new THREE.Mesh(ellipseGeo, ellipseMat);
    this.landingEllipse.rotation.x = -Math.PI / 2;
    this.landingEllipse.position.set(0, 0.007, 0);
    this.landingEllipse.visible = false;
    this.scene.add(this.landingEllipse);
  }

  updateBallPosition(x, y, z) {
    if (!this.ballMesh || this.isDisposed) return;
    if (![x, y, z].every(Number.isFinite)) return this.clearBallPosition();

    this.ballMesh.visible = true;
    if (this.ballDropLine) this.ballDropLine.visible = true;
    if (this.ballShadow) this.ballShadow.visible = true;

    // 更新网球实体位置
    this.ballMesh.position.set(x, y, z);

    // 更新地面投影垂线顶点属性 (避免 recreate geometry)
    if (this.ballDropLine && this.ballDropLine.geometry) {
      const pos = this.ballDropLine.geometry.attributes.position;
      pos.setXYZ(0, x, 0, z);
      pos.setXYZ(1, x, y, z);
      pos.needsUpdate = true;
      this.ballDropLine.computeLineDistances();
    }

    // 更新地面投影光斑
    if (this.ballShadow) {
      this.ballShadow.position.set(x, 0.005, z);
      const scale = Math.max(0.5, 1.0 - Math.max(0, y) * 0.15);
      this.ballShadow.scale.set(scale, scale, 1);
    }

    // 记录轨迹点并更新曲线
    this.trajectoryPoints.push(new THREE.Vector3(x, y, z));
    if (this.trajectoryPoints.length > this.maxTrajectoryPoints) {
      this.trajectoryPoints.shift();
    }
    if (this.trajectoryLine && this.trajectoryLine.geometry) {
      this.trajectoryLine.geometry.setFromPoints(this.trajectoryPoints);
    }

    // 自适应空间拓宽检测 (更新 targetBoxBounds)
    if (this.adaptiveBox) this.updateAdaptiveBoundingBox(x, y, z);
  }

  clearBallPosition() {
    if (this.ballMesh) this.ballMesh.visible = false;
    if (this.ballDropLine) this.ballDropLine.visible = false;
    if (this.ballShadow) this.ballShadow.visible = false;
  }

  updateAdaptiveBoundingBox(x, y, z) {
    const margin = 0.4;
    let expanded = false;

    if (x < this.targetBoxBounds.minX + margin) {
      this.targetBoxBounds.minX = Math.min(this.targetBoxBounds.minX, x - margin);
      expanded = true;
    }
    if (x > this.targetBoxBounds.maxX - margin) {
      this.targetBoxBounds.maxX = Math.max(this.targetBoxBounds.maxX, x + margin);
      expanded = true;
    }
    if (y > this.targetBoxBounds.maxY - margin) {
      this.targetBoxBounds.maxY = Math.max(this.targetBoxBounds.maxY, y + margin);
      expanded = true;
    }
    if (z < this.targetBoxBounds.minZ + margin) {
      this.targetBoxBounds.minZ = Math.min(this.targetBoxBounds.minZ, z - margin);
      expanded = true;
    }
    if (z > this.targetBoxBounds.maxZ - margin) {
      this.targetBoxBounds.maxZ = Math.max(this.targetBoxBounds.maxZ, z + margin);
      expanded = true;
    }

    if (expanded) {
      this.isBoxExpanded = true;
      if (this.adaptiveBoxMat) {
        this.adaptiveBoxMat.color.setHex(0x06b6d4); // 外拓变为青蓝亮色
        this.adaptiveBoxMat.opacity = 0.8;
      }
    }
  }

  /**
   * 平滑插值 (Lerp) 更新空间盒尺寸与中心位姿
   * 在 animate() 帧循环中调用，避免跳变
   */
  updateBoxLerp(lerpFactor = 0.12) {
    if (!this.adaptiveBox) return;

    // 针对 6 个包围边界进行插值
    this.currentBoxBounds.minX += (this.targetBoxBounds.minX - this.currentBoxBounds.minX) * lerpFactor;
    this.currentBoxBounds.maxX += (this.targetBoxBounds.maxX - this.currentBoxBounds.maxX) * lerpFactor;
    this.currentBoxBounds.minY += (this.targetBoxBounds.minY - this.currentBoxBounds.minY) * lerpFactor;
    this.currentBoxBounds.maxY += (this.targetBoxBounds.maxY - this.currentBoxBounds.maxY) * lerpFactor;
    this.currentBoxBounds.minZ += (this.targetBoxBounds.minZ - this.currentBoxBounds.minZ) * lerpFactor;
    this.currentBoxBounds.maxZ += (this.targetBoxBounds.maxZ - this.currentBoxBounds.maxZ) * lerpFactor;

    const sizeX = Math.max(0.1, this.currentBoxBounds.maxX - this.currentBoxBounds.minX);
    const sizeY = Math.max(0.1, this.currentBoxBounds.maxY - this.currentBoxBounds.minY);
    const sizeZ = Math.max(0.1, this.currentBoxBounds.maxZ - this.currentBoxBounds.minZ);

    const centerX = (this.currentBoxBounds.minX + this.currentBoxBounds.maxX) / 2;
    const centerY = (this.currentBoxBounds.minY + this.currentBoxBounds.maxY) / 2;
    const centerZ = (this.currentBoxBounds.minZ + this.currentBoxBounds.maxZ) / 2;

    // 复用现有单例 geometry，仅更新 Transform (无 GPU 内存分配)
    this.adaptiveBox.scale.set(sizeX, sizeY, sizeZ);
    this.adaptiveBox.position.set(centerX, centerY, centerZ);

    // 节流刷新顶部徽标
    const badge = document.getElementById('badge-box-size');
    if (badge) {
      if (this.isBoxExpanded) {
        badge.textContent = `Box: ${sizeX.toFixed(1)}m × ${sizeZ.toFixed(1)}m (已外拓)`;
        badge.style.color = '#10b981';
      } else {
        badge.textContent = 'Box: 2.0m (标准)';
        badge.style.color = '#38bdf8';
      }
    }
  }

  resetAdaptiveBox() {
    this.targetBoxBounds = {
      minX: -1.0, maxX: 1.0,
      minY: 0.0,  maxY: 2.0,
      minZ: -1.0, maxZ: 1.0
    };
    this.isBoxExpanded = false;
    if (this.adaptiveBoxMat) {
      this.adaptiveBoxMat.color.setHex(0x38bdf8);
      this.adaptiveBoxMat.opacity = 0.65;
    }
    const badge = document.getElementById('badge-box-size');
    if (badge) {
      badge.textContent = 'Box: 2.0m (标准)';
      badge.style.color = '#38bdf8';
    }
  }

  clearTrajectory() {
    this.trajectoryPoints = [];
    if (this.trajectoryLine && this.trajectoryLine.geometry) {
      this.trajectoryLine.geometry.setFromPoints([]);
    }
    this.resetAdaptiveBox();
    if (this.landingMarker) this.landingMarker.visible = false;
    if (this.landingEllipse) this.landingEllipse.visible = false;
  }

  clearLandingPrediction() {
    if (this.landingMarker) this.landingMarker.visible = false;
    if (this.landingEllipse) this.landingEllipse.visible = false;
  }

  setLandingPrediction(xLand, zLand, confRadiusM = 0.07, isOut = false) {
    if (!this.landingMarker || !this.landingEllipse || this.isDisposed) return;

    this.landingMarker.position.set(xLand, 0.008, zLand);
    this.landingMarker.material.color.setHex(isOut ? 0xef4444 : 0x10b981);
    this.landingMarker.visible = true;

    this.landingEllipse.position.set(xLand, 0.007, zLand);
    const baseScale = Math.max(0.5, confRadiusM / 0.1);
    this.landingBaseScale = baseScale;
    this.landingEllipse.scale.set(baseScale, baseScale, 1);
    this.landingEllipse.visible = true;
  }

  setCameraPreset(preset) {
    if (!this.camera || this.isDisposed) return;

    switch (preset) {
      case 'top': // 沿 +Y 方向观察 XYZ 坐标系
        this.camera.position.set(0.01, 7, 0.01);
        this.camera.lookAt(0, 0, 0);
        if (this.controls) this.controls.target.set(0, 0, 0);
        break;
      case 'baseline': // 沿 Z 轴方向观察
        this.camera.position.set(0, 1.2, 7);
        this.camera.lookAt(0, 1.2, 0);
        if (this.controls) this.controls.target.set(0, 1.2, 0);
        break;
      case 'umpire': // 沿 X 轴方向观察
        this.camera.position.set(-7, 1.2, 0.01);
        this.camera.lookAt(0, 1.2, 0);
        if (this.controls) this.controls.target.set(0, 1.2, 0);
        break;
      case 'orbit':
      default:
        this.camera.position.set(4.5, 3.5, 5.5);
        this.camera.lookAt(0, 0.8, 0);
        if (this.controls) this.controls.target.set(0, 0.8, 0);
        break;
    }
  }

  onResize() {
    if (!this.container || !this.renderer || !this.camera || this.isDisposed) return;
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  handleVisibilityChange() {
    if (document.visibilityState === 'hidden') {
      this.isVisible = false;
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
    } else {
      this.isVisible = true;
      if (!this.rafId && !this.isDisposed) {
        this.animate();
      }
    }
  }

  animate() {
    if (this.isDisposed) return;

    this.rafId = requestAnimationFrame(() => this.animate());

    // 1. 平滑插值更新自适应空间盒
    this.updateBoxLerp(0.12);

    // 2. 落地置信度脉冲光环微动效
    if (this.landingEllipse && this.landingEllipse.visible) {
      this.landingPulsePhase = (this.landingPulsePhase + 0.05) % (Math.PI * 2);
      const pulseFactor = 1.0 + 0.08 * Math.sin(this.landingPulsePhase);
      const s = (this.landingBaseScale || 1.0) * pulseFactor;
      this.landingEllipse.scale.set(s, s, 1);
    }

    // 3. 更新控制器阻尼
    if (this.controls) {
      this.controls.update();
    }

    // 4. 提交帧渲染
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  /**
   * 严密释放 WebGL 显存与场景资源，杜绝内存泄漏
   */
  dispose() {
    this.isDisposed = true;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    window.removeEventListener('resize', this._onResize);
    document.removeEventListener('visibilitychange', this._onVisibilityChange);

    if (this.controls) {
      this.controls.dispose();
      this.controls = null;
    }

    // 递归销毁场景中所有 Mesh, Geometry, Material
    if (this.scene) {
      this.scene.traverse((obj) => {
        if (obj.geometry) {
          obj.geometry.dispose();
        }
        if (obj.material) {
          if (Array.isArray(obj.material)) {
            obj.material.forEach(mat => mat.dispose());
          } else {
            obj.material.dispose();
          }
        }
      });
      while (this.scene.children.length > 0) {
        this.scene.remove(this.scene.children[0]);
      }
    }

    if (this.renderer) {
      this.renderer.dispose();
      if (this.renderer.domElement && this.renderer.domElement.parentNode) {
        this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
      }
      this.renderer = null;
    }
  }
}

window.Court3DVisualizer = Court3DVisualizer;
