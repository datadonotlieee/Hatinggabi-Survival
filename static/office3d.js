/**
 * Hatinggabi Studio — Real-Time 3D WebGL "Cage Office" Diorama
 * Uses 100% locally vendored Three.js (/static/vendor/three.module.min.js).
 * Lightweight for Intel i5-1235U / 8 GB RAM:
 *  - low-power WebGL preference, pixelRatio capped at 1.5
 *  - throttles to 30 FPS during backend FFmpeg renders & pauses when tab hidden
 */

import * as THREE from "/static/vendor/three.module.min.js";

const CELL_ORDER = ["director", "sound_booth", "animator", "horror_mixer", "qa_inspector"];

const CELL_CONFIG = {
  director: { x: -7.2, label: "RM 101 • DIRECTOR", color: 0x2563eb, accent: 0xffd166, headgear: "glasses" },
  sound_booth: { x: -3.6, label: "RM 102 • VOCAL BOOTH", color: 0x7c3aed, accent: 0x22d3ee, headgear: "headphones" },
  animator: { x: 0.0, label: "RM 103 • ART CAGE", color: 0xd97706, accent: 0x38bdf8, headgear: "beret" },
  horror_mixer: { x: 3.6, label: "RM 104 • MIXER CAGE", color: 0x059669, accent: 0x34d399, headgear: "headset" },
  qa_inspector: { x: 7.2, label: "RM 105 • QA VAULT", color: 0xdc2626, accent: 0xfef08a, headgear: "visor" },
};

const CORRIDOR_Z = 2.45;
const DESK_Z = -1.75;
const SEAT_Z = -0.75;
const INTAKE_POS = new THREE.Vector3(-10.5, 0, 2.75);
const COFFEE_POS = new THREE.Vector3(-10.4, 0, -2.1);
const VAULT_POS = new THREE.Vector3(10.5, 0, 2.35);

function createConcreteTexture() {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#1a1f28";
  ctx.fillRect(0, 0, 512, 512);
  // Subtle concrete tiles & grime
  for (let i = 0; i < 4000; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const v = 22 + Math.floor(Math.random() * 20);
    ctx.fillStyle = `rgb(${v},${v + 4},${v + 10})`;
    ctx.fillRect(x, y, 2, 2);
  }
  ctx.strokeStyle = "rgba(8,10,15,0.65)";
  ctx.lineWidth = 3;
  for (let p = 0; p <= 512; p += 128) {
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, 512); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(512, p); ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHazardStripeTexture() {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 32;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#1a1d24";
  ctx.fillRect(0, 0, 256, 32);
  ctx.fillStyle = "#d4a028";
  for (let x = -32; x < 288; x += 32) {
    ctx.beginPath();
    ctx.moveTo(x, 32);
    ctx.lineTo(x + 14, 0);
    ctx.lineTo(x + 28, 0);
    ctx.lineTo(x + 14, 32);
    ctx.closePath();
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.repeat.set(8, 1);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createWireMeshTexture() {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, 128, 128);
  ctx.strokeStyle = "#8a99ad";
  ctx.lineWidth = 4;
  const step = 32;
  for (let i = -128; i <= 256; i += step) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + 128, 128); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i + 128, 0); ctx.lineTo(i, 128); ctx.stroke();
  }
  // Tiny welded intersection nodes
  ctx.fillStyle = "#bac7d6";
  for (let y = 0; y <= 128; y += 16) {
    for (let x = 0; x <= 128; x += 16) {
      if ((x + y) % 32 === 0) ctx.fillRect(x - 2, y - 2, 4, 4);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2.4, 2.0);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSignTexture(text, bg, fg, border) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 112;
  const ctx = c.getContext("2d");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 512, 112);
  ctx.strokeStyle = border;
  ctx.lineWidth = 8;
  ctx.strokeRect(4, 4, 504, 104);
  ctx.fillStyle = fg;
  ctx.font = "900 44px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 256, 58);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function initCageOffice3D(container, overlayLayer, onWorkerSelect) {
  const width = container.clientWidth || 1000;
  const height = container.clientHeight || 450;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x090d16);
  scene.fog = new THREE.FogExp2(0x090d16, 0.022);

  const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "low-power" });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  container.appendChild(renderer.domElement);

  // Spherical orbit camera state
  const camState = {
    theta: 0.0,
    phi: 0.96,
    radius: 20.5,
    target: new THREE.Vector3(0, 1.1, 0.2),
    goalTheta: 0.0,
    goalPhi: 0.96,
    goalRadius: 20.5,
    goalTarget: new THREE.Vector3(0, 1.1, 0.2),
    mode: "overview",
  };

  // Lighting
  scene.add(new THREE.AmbientLight(0x8899bb, 0.72));
  const moonLight = new THREE.DirectionalLight(0x7aa2f7, 1.15);
  moonLight.position.set(-8, 16, 10);
  moonLight.castShadow = true;
  moonLight.shadow.mapSize.set(1024, 1024);
  moonLight.shadow.camera.left = -16;
  moonLight.shadow.camera.right = 16;
  moonLight.shadow.camera.top = 12;
  moonLight.shadow.camera.bottom = -12;
  scene.add(moonLight);

  const rimLight = new THREE.DirectionalLight(0xffb86c, 0.35);
  rimLight.position.set(12, 8, -10);
  scene.add(rimLight);

  // Shared materials
  const steelDarkMat = new THREE.MeshStandardMaterial({ color: 0x2a3342, roughness: 0.45, metalness: 0.78 });
  const steelPostMat = new THREE.MeshStandardMaterial({ color: 0x3e4c63, roughness: 0.38, metalness: 0.85 });
  const woodDeskMat = new THREE.MeshStandardMaterial({ color: 0x5c3a24, roughness: 0.75, metalness: 0.1 });
  const wireMeshMat = new THREE.MeshStandardMaterial({
    map: createWireMeshTexture(),
    alphaTest: 0.32,
    side: THREE.DoubleSide,
    roughness: 0.42,
    metalness: 0.82,
    color: 0xaab9cc,
  });

  // Floor & Hazard Corridor
  const floorGeo = new THREE.PlaneGeometry(29, 17);
  const floorMat = new THREE.MeshStandardMaterial({
    map: createConcreteTexture(),
    roughness: 0.88,
    metalness: 0.12,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const stripeTex = createHazardStripeTexture();
  const stripeMat = new THREE.MeshBasicMaterial({ map: stripeTex });
  for (const sz of [1.2, 3.7]) {
    const s = new THREE.Mesh(new THREE.PlaneGeometry(24, 0.24), stripeMat);
    s.rotation.x = -Math.PI / 2;
    s.position.set(0, 0.012, sz);
    scene.add(s);
  }

  // Back concrete bunker wall
  const backWall = new THREE.Mesh(
    new THREE.BoxGeometry(28.5, 6.2, 0.45),
    new THREE.MeshStandardMaterial({ color: 0x161e2c, roughness: 0.92, metalness: 0.08 })
  );
  backWall.position.set(0, 3.1, -4.3);
  backWall.receiveShadow = true;
  scene.add(backWall);

  // Subtle side steel railings / framing
  for (const sx of [-14.0, 14.0]) {
    const sw = new THREE.Mesh(
      new THREE.BoxGeometry(0.35, 5.2, 16.5),
      new THREE.MeshStandardMaterial({ color: 0x131926, roughness: 0.9 })
    );
    sw.position.set(sx, 2.6, 0);
    scene.add(sw);
  }

  // Barred shaft windows with falling 3D rain streaks
  const rainDrops = [];
  for (const wx of [-5.4, 5.4]) {
    const winBg = new THREE.Mesh(
      new THREE.PlaneGeometry(4.2, 2.2),
      new THREE.MeshBasicMaterial({ color: 0x0e1d3d })
    );
    winBg.position.set(wx, 4.35, -4.05);
    scene.add(winBg);
    // Moon glow inside left window
    if (wx < 0) {
      const moon = new THREE.Mesh(new THREE.CircleGeometry(0.45, 20), new THREE.MeshBasicMaterial({ color: 0xdce8ff }));
      moon.position.set(wx + 1.1, 4.85, -4.03);
      scene.add(moon);
    }
    // Steel bars
    for (let bx = -1.6; bx <= 1.61; bx += 0.8) {
      const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 2.25, 8), steelDarkMat);
      bar.position.set(wx + bx, 4.35, -4.01);
      scene.add(bar);
    }
    for (let r = 0; r < 14; r++) {
      const drop = new THREE.Mesh(
        new THREE.BoxGeometry(0.03, 0.34, 0.02),
        new THREE.MeshBasicMaterial({ color: 0x9ec5fe, transparent: true, opacity: 0.45 })
      );
      drop.position.set(wx - 1.8 + Math.random() * 3.6, 3.4 + Math.random() * 2.0, -4.02);
      scene.add(drop);
      rainDrops.push({ mesh: drop, minY: 3.35, maxY: 5.35, speed: 3.2 + Math.random() * 1.8 });
    }
  }

  // Center Neon ON AIR Sign on back wall
  const onAirOffTex = createSignTexture("ON AIR", "#211116", "#66363e", "#4a242c");
  const onAirOnTex = createSignTexture("● ON AIR", "#470c17", "#fff1f2", "#ff4757");
  const onAirMat = new THREE.MeshBasicMaterial({ map: onAirOffTex });
  const onAirBox = new THREE.Mesh(new THREE.BoxGeometry(3.5, 0.88, 0.25), [
    steelDarkMat, steelDarkMat, steelDarkMat, steelDarkMat, onAirMat, steelDarkMat,
  ]);
  onAirBox.position.set(0, 4.45, -3.95);
  scene.add(onAirBox);
  const onAirGlow = new THREE.PointLight(0xff4757, 0.0, 9);
  onAirGlow.position.set(0, 4.3, -3.0);
  scene.add(onAirGlow);

  // Storyboard Intake Chute (Left foreground)
  const intakeGroup = new THREE.Group();
  intakeGroup.position.copy(INTAKE_POS);
  const chuteTube = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.65, 4.2, 16), steelPostMat);
  chuteTube.position.set(0, 3.0, 0);
  intakeGroup.add(chuteTube);
  const intakeTable = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.85, 1.3), steelDarkMat);
  intakeTable.position.set(0, 0.42, 0);
  intakeTable.castShadow = true;
  intakeGroup.add(intakeTable);
  const intakeSign = new THREE.Mesh(
    new THREE.PlaneGeometry(1.7, 0.42),
    new THREE.MeshBasicMaterial({ map: createSignTexture("STORYBOARD IN", "#132138", "#ffd166", "#d4a028") })
  );
  intakeSign.position.set(0, 1.35, 0.66);
  intakeGroup.add(intakeSign);
  scene.add(intakeGroup);

  // Dropped canister visual sitting on intake chute
  const intakeCanister = new THREE.Mesh(
    new THREE.CylinderGeometry(0.2, 0.2, 0.36, 16),
    new THREE.MeshStandardMaterial({ color: 0xffd166, emissive: 0xffaa00, emissiveIntensity: 0.7, metalness: 0.6 })
  );
  intakeCanister.position.set(INTAKE_POS.x, 1.05, INTAKE_POS.z);
  intakeCanister.visible = false;
  scene.add(intakeCanister);

  // Break Cage Nook (Coffee + Water Cooler)
  const breakGroup = new THREE.Group();
  breakGroup.position.set(-10.5, 0, -2.5);
  const coffeeCounter = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.9, 1.0), woodDeskMat);
  coffeeCounter.position.set(0, 0.45, -0.5);
  breakGroup.add(coffeeCounter);
  const coffeeMaker = new THREE.Mesh(new THREE.BoxGeometry(0.65, 0.75, 0.55), new THREE.MeshStandardMaterial({ color: 0x3b2316, metalness: 0.5 }));
  coffeeMaker.position.set(-0.4, 1.25, -0.5);
  breakGroup.add(coffeeMaker);
  const waterCooler = new THREE.Mesh(new THREE.BoxGeometry(0.55, 1.05, 0.55), new THREE.MeshStandardMaterial({ color: 0xdbeafe, roughness: 0.35 }));
  waterCooler.position.set(0.55, 0.52, -0.5);
  breakGroup.add(waterCooler);
  const waterJug = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.52, 12), new THREE.MeshStandardMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.7 }));
  waterJug.position.set(0.55, 1.32, -0.5);
  breakGroup.add(waterJug);
  const steamPuffs = [];
  for (let i = 0; i < 4; i++) {
    const puff = new THREE.Mesh(
      new THREE.SphereGeometry(0.09 + i * 0.02, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0xf1f5f9, transparent: true, opacity: 0.35 })
    );
    puff.position.set(-0.4, 1.7 + i * 0.22, -0.5);
    breakGroup.add(puff);
    steamPuffs.push(puff);
  }
  scene.add(breakGroup);

  // Padlocked ./EXPORTS/ Steel Vault Cage (Right foreground)
  const vaultGroup = new THREE.Group();
  vaultGroup.position.copy(VAULT_POS);
  const vaultBody = new THREE.Mesh(
    new THREE.BoxGeometry(2.1, 2.7, 1.9),
    new THREE.MeshStandardMaterial({ color: 0x263140, roughness: 0.38, metalness: 0.85 })
  );
  vaultBody.position.set(0, 1.35, 0);
  vaultBody.castShadow = true;
  vaultGroup.add(vaultBody);
  const vaultWheel = new THREE.Mesh(
    new THREE.TorusGeometry(0.32, 0.055, 10, 20),
    new THREE.MeshStandardMaterial({ color: 0xffd166, metalness: 0.9, roughness: 0.25 })
  );
  vaultWheel.position.set(0, 1.45, 0.98);
  vaultGroup.add(vaultWheel);
  const vaultSign = new THREE.Mesh(
    new THREE.PlaneGeometry(2.0, 0.48),
    new THREE.MeshBasicMaterial({ map: createSignTexture("./EXPORTS/ VAULT", "#0e2b22", "#6ee7b7", "#10b981") })
  );
  vaultSign.position.set(0, 2.98, 0.95);
  vaultGroup.add(vaultSign);
  const vaultBeacon = new THREE.PointLight(0x34d399, 0.25, 6.5);
  vaultBeacon.position.set(0, 2.9, 1.3);
  vaultGroup.add(vaultBeacon);
  scene.add(vaultGroup);

  // Build the 5 Wire-Mesh Cage Work-Cells + Animated Props
  const cellVisuals = {};
  const interactiveMeshes = [];

  CELL_ORDER.forEach((empId, idx) => {
    const cfg = CELL_CONFIG[empId];
    const cellG = new THREE.Group();
    cellG.position.set(cfg.x, 0, -1.65);

    const cellW = 3.4;
    const cellH = 3.1;
    const cellD = 4.4;

    // Floor pad tint inside cage
    const pad = new THREE.Mesh(
      new THREE.PlaneGeometry(cellW - 0.14, cellD - 0.14),
      new THREE.MeshStandardMaterial({ color: 0x161f2e, roughness: 0.8 })
    );
    pad.rotation.x = -Math.PI / 2;
    pad.position.set(0, 0.015, 0);
    pad.receiveShadow = true;
    cellG.add(pad);

    // Corner steel posts
    for (const px of [-cellW / 2, cellW / 2]) {
      for (const pz of [-cellD / 2, cellD / 2]) {
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, cellH, 8), steelPostMat);
        post.position.set(px, cellH / 2, pz);
        post.castShadow = true;
        cellG.add(post);
      }
    }

    // Top steel conduit frame bars
    for (const pz of [-cellD / 2, cellD / 2]) {
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(cellW, 0.09, 0.09), steelPostMat);
      topBar.position.set(0, cellH, pz);
      cellG.add(topBar);
    }
    for (const px of [-cellW / 2, cellW / 2]) {
      const topSide = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.09, cellD), steelPostMat);
      topSide.position.set(px, cellH, 0);
      cellG.add(topSide);
    }

    // Wire-mesh side partitions (separating adjacent cages)
    const leftMesh = new THREE.Mesh(new THREE.PlaneGeometry(cellD, cellH - 0.15), wireMeshMat);
    leftMesh.rotation.y = Math.PI / 2;
    leftMesh.position.set(-cellW / 2, cellH / 2, 0);
    cellG.add(leftMesh);
    if (idx === CELL_ORDER.length - 1) {
      const rightMesh = new THREE.Mesh(new THREE.PlaneGeometry(cellD, cellH - 0.15), wireMeshMat);
      rightMesh.rotation.y = Math.PI / 2;
      rightMesh.position.set(cellW / 2, cellH / 2, 0);
      cellG.add(rightMesh);
    }

    // Front wire-mesh panels framing an open doorway (1.5 wide in middle)
    for (const fx of [-cellW / 2 + 0.48, cellW / 2 - 0.48]) {
      const frontPanel = new THREE.Mesh(new THREE.PlaneGeometry(0.92, cellH - 0.15), wireMeshMat);
      frontPanel.position.set(fx, cellH / 2, cellD / 2);
      cellG.add(frontPanel);
    }

    // Overhead hanging caged pendant lamp
    const lampShade = new THREE.Mesh(
      new THREE.ConeGeometry(0.32, 0.24, 12, 1, true),
      steelDarkMat
    );
    lampShade.position.set(0, cellH - 0.35, 0);
    cellG.add(lampShade);
    const lampBulb = new THREE.Mesh(
      new THREE.SphereGeometry(0.11, 10, 10),
      new THREE.MeshBasicMaterial({ color: 0x56647a })
    );
    lampBulb.position.set(0, cellH - 0.45, 0);
    cellG.add(lampBulb);
    const cellLight = new THREE.PointLight(cfg.accent, 0.25, 6.2);
    cellLight.position.set(0, cellH - 0.55, 0.35);
    cellG.add(cellLight);

    // Door header plaque
    const doorSign = new THREE.Mesh(
      new THREE.PlaneGeometry(2.15, 0.36),
      new THREE.MeshBasicMaterial({ map: createSignTexture(cfg.label, "#0f172a", "#ffd166", "#475569") })
    );
    doorSign.position.set(0, cellH + 0.18, cellD / 2 + 0.05);
    cellG.add(doorSign);

    // Desk
    const desk = new THREE.Mesh(new THREE.BoxGeometry(2.25, 0.12, 0.95), woodDeskMat);
    desk.position.set(0, 0.86, -0.35);
    desk.castShadow = true;
    desk.receiveShadow = true;
    cellG.add(desk);
    for (const lx of [-0.98, 0.98]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.86, 0.85), steelDarkMat);
      leg.position.set(lx, 0.43, -0.35);
      cellG.add(leg);
    }

    // Station-specific 3D props
    const propData = {};
    if (empId === "director") {
      const board = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.85, 0.08), new THREE.MeshStandardMaterial({ color: 0x6b472b }));
      board.position.set(0, 1.8, -1.85);
      cellG.add(board);
      const stamp = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.32, 0.28), new THREE.MeshStandardMaterial({ color: 0xef4444 }));
      stamp.position.set(0.65, 1.08, -0.3);
      cellG.add(stamp);
      propData.stamp = stamp;
    } else if (empId === "sound_booth") {
      const micStand = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.65, 8), steelPostMat);
      micStand.position.set(0.55, 1.2, -0.2);
      cellG.add(micStand);
      const micHead = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.24, 10), steelDarkMat);
      micHead.position.set(0.45, 1.48, -0.2);
      cellG.add(micHead);
      const eqBars = [];
      for (let b = 0; b < 5; b++) {
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(0.11, 0.38, 0.05),
          new THREE.MeshBasicMaterial({ color: 0x22d3ee })
        );
        bar.position.set(-0.72 + b * 0.16, 1.15, -0.65);
        cellG.add(bar);
        eqBars.push(bar);
      }
      propData.eqBars = eqBars;
    } else if (empId === "animator") {
      const tablet = new THREE.Mesh(
        new THREE.BoxGeometry(0.95, 0.06, 0.65),
        new THREE.MeshStandardMaterial({ color: 0x0ea5e9, emissive: 0x0284c7, emissiveIntensity: 0.45 })
      );
      tablet.position.set(0, 0.99, -0.25);
      tablet.rotation.x = 0.28;
      cellG.add(tablet);
      const monitor916 = new THREE.Mesh(
        new THREE.BoxGeometry(0.55, 0.96, 0.07),
        new THREE.MeshStandardMaterial({ color: 0x1e3a5f, emissive: 0x0ea5e9, emissiveIntensity: 0.35 })
      );
      monitor916.position.set(-0.72, 1.42, -0.62);
      cellG.add(monitor916);
      propData.monitor = monitor916;
    } else if (empId === "horror_mixer") {
      const faders = [];
      for (let f = 0; f < 6; f++) {
        const fader = new THREE.Mesh(
          new THREE.BoxGeometry(0.12, 0.1, 0.18),
          new THREE.MeshStandardMaterial({ color: f % 2 === 0 ? 0xffd166 : 0x34d399, emissive: 0x10b981, emissiveIntensity: 0.25 })
        );
        fader.position.set(-0.62 + f * 0.25, 0.98, -0.35);
        cellG.add(fader);
        faders.push(fader);
      }
      for (const sx of [-1.05, 1.05]) {
        const spk = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.56, 0.32), steelDarkMat);
        spk.position.set(sx, 1.2, -0.62);
        cellG.add(spk);
      }
      propData.faders = faders;
    } else if (empId === "qa_inspector") {
      const reels = [];
      for (const rx of [-0.46, 0.46]) {
        const reel = new THREE.Mesh(
          new THREE.TorusGeometry(0.24, 0.06, 8, 18),
          new THREE.MeshStandardMaterial({ color: 0xfef08a, metalness: 0.85, roughness: 0.25 })
        );
        reel.rotation.x = Math.PI / 2;
        reel.position.set(rx, 1.02, -0.35);
        cellG.add(reel);
        reels.push(reel);
      }
      const laser = new THREE.Mesh(
        new THREE.PlaneGeometry(1.4, 0.05),
        new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85, side: THREE.DoubleSide })
      );
      laser.rotation.x = -Math.PI / 2;
      laser.position.set(0, 1.15, -0.35);
      laser.visible = false;
      cellG.add(laser);
      propData.reels = reels;
      propData.laser = laser;
    }

    pad.userData = { empId };
    interactiveMeshes.push(pad);
    scene.add(cellG);
    cellVisuals[empId] = { group: cellG, lampBulb, cellLight, pad, props: propData };
  });

  // Build 5 Articulated 3D Chibi Workers + Projected HTML Speech Bubbles
  const workers = {};
  const labelEls = {};

  function buildWorkerRig(empId, cfg) {
    const root = new THREE.Group();
    const skinMat = new THREE.MeshStandardMaterial({ color: 0xf1c29b, roughness: 0.7 });
    const shirtMat = new THREE.MeshStandardMaterial({ color: cfg.color, roughness: 0.65 });
    const darkMat = new THREE.MeshStandardMaterial({ color: 0x161b26, roughness: 0.75 });

    // Legs (pivoted at hip y=0.52)
    const legGeo = new THREE.BoxGeometry(0.2, 0.5, 0.2);
    const legL = new THREE.Mesh(legGeo, darkMat);
    legL.position.set(-0.14, -0.25, 0);
    const legLPivot = new THREE.Group();
    legLPivot.position.set(0, 0.5, 0);
    legLPivot.add(legL);
    root.add(legLPivot);

    const legR = new THREE.Mesh(legGeo, darkMat);
    legR.position.set(0.14, -0.25, 0);
    const legRPivot = new THREE.Group();
    legRPivot.position.set(0, 0.5, 0);
    legRPivot.add(legR);
    root.add(legRPivot);

    // Torso
    const torso = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.62, 0.34), shirtMat);
    torso.position.set(0, 0.82, 0);
    torso.castShadow = true;
    root.add(torso);

    // Arms (pivoted at shoulders y=1.08)
    const armGeo = new THREE.BoxGeometry(0.16, 0.46, 0.16);
    const armLPivot = new THREE.Group();
    armLPivot.position.set(-0.37, 1.06, 0);
    const armL = new THREE.Mesh(armGeo, skinMat);
    armL.position.set(0, -0.18, 0);
    armLPivot.add(armL);
    root.add(armLPivot);

    const armRPivot = new THREE.Group();
    armRPivot.position.set(0.37, 1.06, 0);
    const armR = new THREE.Mesh(armGeo, skinMat);
    armR.position.set(0, -0.18, 0);
    armRPivot.add(armR);
    root.add(armRPivot);

    // Head
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.52, 0.5), skinMat);
    head.position.set(0, 1.42, 0);
    head.castShadow = true;
    root.add(head);

    // Hair cap
    const hair = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.2, 0.54), darkMat);
    hair.position.set(0, 1.66, 0);
    root.add(hair);

    // Eyes facing +Z
    const eyeGeo = new THREE.BoxGeometry(0.08, 0.08, 0.04);
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0x0b101b });
    for (const ex of [-0.12, 0.12]) {
      const eye = new THREE.Mesh(eyeGeo, eyeMat);
      eye.position.set(ex, 1.42, 0.26);
      root.add(eye);
    }

    // Signature headgear
    if (cfg.headgear === "headphones" || cfg.headgear === "headset") {
      const hpMat = new THREE.MeshStandardMaterial({ color: cfg.accent, emissive: cfg.accent, emissiveIntensity: 0.35 });
      for (const hx of [-0.3, 0.3]) {
        const cup = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.2, 0.18), hpMat);
        cup.position.set(hx, 1.42, 0);
        root.add(cup);
      }
    } else if (cfg.headgear === "beret") {
      const beret = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.28, 0.1, 14), new THREE.MeshStandardMaterial({ color: 0x92400e }));
      beret.position.set(0.03, 1.76, -0.02);
      beret.rotation.z = -0.18;
      root.add(beret);
    } else if (cfg.headgear === "visor") {
      const visor = new THREE.Mesh(
        new THREE.BoxGeometry(0.52, 0.12, 0.12),
        new THREE.MeshStandardMaterial({ color: 0xfef08a, transparent: true, opacity: 0.85, emissive: 0xd97706, emissiveIntensity: 0.4 })
      );
      visor.position.set(0, 1.44, 0.26);
      root.add(visor);
    }

    // Carried glowing storyboard/film reel canister
    const carriedReel = new THREE.Mesh(
      new THREE.CylinderGeometry(0.15, 0.15, 0.26, 14),
      new THREE.MeshStandardMaterial({ color: 0xffd166, emissive: 0xffaa00, emissiveIntensity: 0.85, metalness: 0.6 })
    );
    carriedReel.position.set(0, 0.92, 0.38);
    carriedReel.rotation.z = Math.PI / 2;
    carriedReel.visible = false;
    root.add(carriedReel);

    // Carried coffee mug (idle roam!)
    const mug = new THREE.Mesh(
      new THREE.CylinderGeometry(0.07, 0.06, 0.14, 10),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc })
    );
    mug.position.set(0, -0.34, 0.08);
    mug.visible = false;
    armRPivot.add(mug);

    root.position.set(cfg.x, 0, SEAT_Z);
    torso.userData = { empId };
    head.userData = { empId };
    interactiveMeshes.push(torso, head);
    scene.add(root);

    return {
      empId,
      cfg,
      root,
      head,
      legLPivot,
      legRPivot,
      armLPivot,
      armRPivot,
      carriedReel,
      mug,
      status: "idle",
      progress: 0,
      message: "Standing by at desk.",
      waypoints: [],
      roamTimer: 2.0 + Math.random() * 5.0,
      holdingReel: false,
      holdingCoffee: false,
    };
  }

  CELL_ORDER.forEach((empId) => {
    const cfg = CELL_CONFIG[empId];
    workers[empId] = buildWorkerRig(empId, cfg);

    // Projected HTML speech bubble + progress tag
    const tag = document.createElement("div");
    tag.className = "tag-3d status-idle";
    tag.dataset.emp = empId;
    tag.innerHTML =
      `<div class="tag-bubble">Standing by at desk.</div>` +
      `<div class="tag-head"><span class="tag-name">${empId.replace("_", " ").toUpperCase()}</span><span class="tag-pct">0%</span></div>` +
      `<div class="tag-bar"><div class="tag-fill" style="width:0%"></div></div>`;
    tag.addEventListener("click", () => {
      focusOnWorker(empId);
      if (onWorkerSelect) onWorkerSelect(empId);
    });
    overlayLayer.appendChild(tag);
    labelEls[empId] = tag;
  });

  function sendWorkerPath(w, points, holdReel = false, holdCoffee = false) {
    w.waypoints = points.map((p) => p.clone());
    w.holdingReel = holdReel;
    w.holdingCoffee = holdCoffee;
    w.carriedReel.visible = holdReel;
    w.mug.visible = holdCoffee;
  }

  function returnToDeskPath(w) {
    const door = new THREE.Vector3(w.cfg.x, 0, 0.85);
    const corr = new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z);
    const seat = new THREE.Vector3(w.cfg.x, 0, SEAT_Z);
    if (w.root.position.z > 1.2) {
      return [corr, door, seat];
    }
    return [seat];
  }

  function focusOnWorker(empId) {
    const w = workers[empId];
    if (!w) return;
    camState.goalTarget.set(w.root.position.x, 1.35, w.root.position.z);
    camState.goalRadius = 9.5;
    camState.goalPhi = 1.05;
  }

  function setCameraPreset(name) {
    camState.mode = name;
    if (name === "overview") {
      camState.goalTheta = 0.0;
      camState.goalPhi = 0.96;
      camState.goalRadius = 20.5;
      camState.goalTarget.set(0, 1.1, 0.2);
    } else if (name === "top") {
      camState.goalTheta = 0.0;
      camState.goalPhi = 0.34;
      camState.goalRadius = 24.0;
      camState.goalTarget.set(0, 0.0, 0.0);
    } else if (name === "corridor") {
      camState.goalTheta = -0.78;
      camState.goalPhi = 1.24;
      camState.goalRadius = 15.5;
      camState.goalTarget.set(0, 1.2, 1.5);
    }
  }

  let jobActive = false;
  let lastActiveEmp = null;
  let canisterDropAnim = 0.0;
  let vaultFlashTimer = 0.0;

  function triggerStoryboardDrop() {
    intakeCanister.visible = true;
    intakeCanister.position.set(INTAKE_POS.x, 4.6, INTAKE_POS.z);
    canisterDropAnim = 1.0;
    const dir = workers.director;
    if (dir) {
      sendWorkerPath(
        dir,
        [
          new THREE.Vector3(dir.cfg.x, 0, CORRIDOR_Z),
          new THREE.Vector3(INTAKE_POS.x + 1.0, 0, CORRIDOR_Z),
          new THREE.Vector3(dir.cfg.x, 0, CORRIDOR_Z),
          new THREE.Vector3(dir.cfg.x, 0, 0.85),
          new THREE.Vector3(dir.cfg.x, 0, SEAT_Z),
        ],
        true,
        false
      );
    }
  }

  function updateEmployee(emp) {
    const w = workers[emp.employee_id];
    const cv = cellVisuals[emp.employee_id];
    if (!w || !cv) return;

    const prevStatus = w.status;
    w.status = emp.status;
    w.progress = Math.max(0, Math.min(100, Number(emp.progress || 0)));
    w.message = emp.message || "";

    // Update projected HTML label
    const tag = labelEls[emp.employee_id];
    if (tag) {
      tag.className = `tag-3d status-${w.status}`;
      tag.querySelector(".tag-bubble").textContent = w.message;
      tag.querySelector(".tag-pct").textContent = `${Math.round(w.progress)}%`;
      tag.querySelector(".tag-fill").style.width = `${w.progress}%`;
    }

    // Update cage lamp color/intensity
    if (w.status === "working") {
      cv.lampBulb.material.color.setHex(0xffd166);
      cv.cellLight.color.setHex(0xffd166);
      cv.cellLight.intensity = 1.85;
      if (prevStatus !== "working") {
        lastActiveEmp = emp.employee_id;
        if (emp.employee_id === "director" && canisterDropAnim <= 0) {
          triggerStoryboardDrop();
        } else {
          // Walk back to cell carrying the active film reel!
          sendWorkerPath(w, returnToDeskPath(w), true, false);
        }
      }
    } else if (w.status === "done") {
      cv.lampBulb.material.color.setHex(0x34d399);
      cv.cellLight.color.setHex(0x34d399);
      cv.cellLight.intensity = 0.8;
      if (prevStatus !== "done") {
        if (emp.employee_id === "qa_inspector") {
          // Walk finished MP4 canister to the Steel Exports Vault!
          sendWorkerPath(
            w,
            [
              new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
              new THREE.Vector3(VAULT_POS.x - 1.35, 0, CORRIDOR_Z),
              new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
              new THREE.Vector3(w.cfg.x, 0, 0.85),
              new THREE.Vector3(w.cfg.x, 0, SEAT_Z),
            ],
            true,
            false
          );
          vaultFlashTimer = 2.6;
        } else {
          // Walk reel to next cell doorway to hand off!
          const nextIdx = CELL_ORDER.indexOf(emp.employee_id) + 1;
          if (nextIdx < CELL_ORDER.length) {
            const nextX = CELL_CONFIG[CELL_ORDER[nextIdx]].x;
            sendWorkerPath(
              w,
              [
                new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
                new THREE.Vector3(nextX, 0, CORRIDOR_Z),
                new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
                new THREE.Vector3(w.cfg.x, 0, 0.85),
                new THREE.Vector3(w.cfg.x, 0, SEAT_Z),
              ],
              true,
              false
            );
          }
        }
      }
    } else if (w.status === "error") {
      cv.lampBulb.material.color.setHex(0xff4757);
      cv.cellLight.color.setHex(0xff4757);
      cv.cellLight.intensity = 1.6;
    } else {
      cv.lampBulb.material.color.setHex(0x56647a);
      cv.cellLight.color.setHex(w.cfg.accent);
      cv.cellLight.intensity = 0.25;
      w.carriedReel.visible = false;
    }
  }

  function setJobActive(active) {
    jobActive = Boolean(active);
    onAirMat.map = jobActive ? onAirOnTex : onAirOffTex;
    onAirMat.needsUpdate = true;
    onAirGlow.intensity = jobActive ? 2.4 : 0.0;
  }

  // Pointer orbit / pan / zoom + click raycast
  let dragging = false;
  let dragButton = 0;
  let startX = 0;
  let startY = 0;
  let movedDist = 0;
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();

  renderer.domElement.addEventListener("contextmenu", (e) => e.preventDefault());
  renderer.domElement.addEventListener("pointerdown", (e) => {
    dragging = true;
    dragButton = e.button;
    startX = e.clientX;
    startY = e.clientY;
    movedDist = 0;
    renderer.domElement.setPointerCapture(e.pointerId);
  });
  renderer.domElement.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    startX = e.clientX;
    startY = e.clientY;
    movedDist += Math.abs(dx) + Math.abs(dy);
    if (dragButton === 2 || e.shiftKey) {
      camState.goalTarget.x = Math.max(-11, Math.min(11, camState.goalTarget.x - dx * 0.03));
      camState.goalTarget.z = Math.max(-4, Math.min(5, camState.goalTarget.z - dy * 0.03));
    } else {
      camState.goalTheta -= dx * 0.008;
      camState.goalPhi = Math.max(0.28, Math.min(1.36, camState.goalPhi - dy * 0.006));
    }
  });
  renderer.domElement.addEventListener("pointerup", (e) => {
    if (dragging && movedDist < 6) {
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hits.length > 0 && hits[0].object.userData.empId) {
        const empId = hits[0].object.userData.empId;
        focusOnWorker(empId);
        if (onWorkerSelect) onWorkerSelect(empId);
      }
    }
    dragging = false;
  });
  renderer.domElement.addEventListener("wheel", (e) => {
    e.preventDefault();
    camState.goalRadius = Math.max(9.0, Math.min(34.0, camState.goalRadius + e.deltaY * 0.015));
  }, { passive: false });

  function onResize() {
    const w = container.clientWidth || 1000;
    const h = container.clientHeight || 450;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
  window.addEventListener("resize", onResize);

  // Main animation loop (throttled when backend is actively rendering)
  let lastFrameMs = 0;
  let clockSec = 0;
  const projVec = new THREE.Vector3();

  function animate(nowMs) {
    requestAnimationFrame(animate);
    if (document.hidden) return;
    const minInterval = jobActive ? 33 : 16;
    if (nowMs - lastFrameMs < minInterval) return;
    const dt = Math.min(0.08, (nowMs - lastFrameMs) / 1000 || 0.016);
    lastFrameMs = nowMs;
    clockSec += dt;

    // Follow active worker preset
    if (camState.mode === "follow" && lastActiveEmp && workers[lastActiveEmp]) {
      const targetW = workers[lastActiveEmp];
      camState.goalTarget.x = targetW.root.position.x;
      camState.goalTarget.z = targetW.root.position.z;
      camState.goalRadius = 11.5;
      camState.goalPhi = 1.02;
    }

    // Smooth camera damping
    const damp = 1 - Math.exp(-dt * 6.0);
    camState.theta += (camState.goalTheta - camState.theta) * damp;
    camState.phi += (camState.goalPhi - camState.phi) * damp;
    camState.radius += (camState.goalRadius - camState.radius) * damp;
    camState.target.lerp(camState.goalTarget, damp);

    camera.position.set(
      camState.target.x + camState.radius * Math.sin(camState.phi) * Math.sin(camState.theta),
      camState.target.y + camState.radius * Math.cos(camState.phi),
      camState.target.z + camState.radius * Math.sin(camState.phi) * Math.cos(camState.theta)
    );
    camera.lookAt(camState.target);

    // Rain streaks outside windows
    for (const r of rainDrops) {
      r.mesh.position.y -= r.speed * dt;
      if (r.mesh.position.y < r.minY) r.mesh.position.y = r.maxY;
    }

    // Coffee steam puffs
    steamPuffs.forEach((p, idx) => {
      p.position.y += dt * 0.45;
      if (p.position.y > 2.65) p.position.y = 1.65 + (idx % 2) * 0.05;
      p.material.opacity = 0.42 * (1 - (p.position.y - 1.65) / 1.05);
    });

    // Storyboard canister drop animation
    if (canisterDropAnim > 0) {
      intakeCanister.position.y = Math.max(1.05, intakeCanister.position.y - dt * 9.5);
      intakeCanister.rotation.y += dt * 4.0;
      if (intakeCanister.position.y <= 1.05) {
        canisterDropAnim -= dt;
        if (canisterDropAnim <= 0) intakeCanister.visible = false;
      }
    }

    // Vault flash when QA completes
    if (vaultFlashTimer > 0) {
      vaultFlashTimer -= dt;
      vaultBeacon.intensity = 1.2 + Math.sin(clockSec * 12) * 0.8;
      vaultWheel.rotation.z += dt * 4.5;
    } else {
      vaultBeacon.intensity = 0.25;
    }

    // ON AIR pulsing neon
    if (jobActive) {
      onAirGlow.intensity = 2.0 + Math.sin(clockSec * 5.0) * 0.8;
    }

    // Update all 5 3D chibi workers & station props
    const wRect = container.getBoundingClientRect();
    CELL_ORDER.forEach((empId, i) => {
      const w = workers[empId];
      const cv = cellVisuals[empId];
      const isWorking = w.status === "working";

      // Movement along waypoints
      if (w.waypoints.length > 0) {
        const dest = w.waypoints[0];
        const dx = dest.x - w.root.position.x;
        const dz = dest.z - w.root.position.z;
        const dist = Math.hypot(dx, dz);
        if (dist < 0.14) {
          w.waypoints.shift();
          if (w.waypoints.length === 0) {
            w.root.rotation.y = Math.PI; // face desk (-Z)
            if (w.status !== "working") {
              w.carriedReel.visible = false;
              w.mug.visible = false;
            }
          }
        } else {
          const speed = isWorking ? 4.4 : 2.25;
          w.root.position.x += (dx / dist) * speed * dt;
          w.root.position.z += (dz / dist) * speed * dt;
          w.root.rotation.y = Math.atan2(dx, dz);
          const stride = Math.sin(clockSec * (isWorking ? 14 : 9)) * 0.6;
          w.legLPivot.rotation.x = stride;
          w.legRPivot.rotation.x = -stride;
          w.armLPivot.rotation.x = w.holdingReel ? -1.05 : -stride * 0.7;
          w.armRPivot.rotation.x = w.holdingReel ? -1.05 : (w.holdingCoffee ? -0.9 : stride * 0.7);
          w.root.position.y = Math.abs(Math.sin(clockSec * (isWorking ? 14 : 9))) * 0.08;
        }
      } else {
        // At desk or resting
        w.legLPivot.rotation.x *= 0.85;
        w.legRPivot.rotation.x *= 0.85;
        w.root.position.y = 0;

        if (isWorking) {
          w.root.rotation.y = Math.PI; // face station desk
          w.carriedReel.visible = false;
          w.armLPivot.rotation.x = -0.85 + Math.sin(clockSec * 12 + i) * 0.25;
          w.armRPivot.rotation.x = -0.85 + Math.cos(clockSec * 14 + i) * 0.3;
          w.head.rotation.y = Math.sin(clockSec * 3.5 + i) * 0.14;
        } else {
          w.head.rotation.y = Math.sin(clockSec * 0.9 + i * 2) * 0.22;
          w.armLPivot.rotation.x *= 0.85;
          w.armRPivot.rotation.x *= 0.85;
          // Autonomous idle roaming around the cage office!
          if (!jobActive) {
            w.roamTimer -= dt;
            if (w.roamTimer <= 0) {
              w.roamTimer = 5.5 + Math.random() * 6.5;
              const choice = Math.random();
              if (choice < 0.36) {
                // Grab Kapeng Barako coffee!
                sendWorkerPath(w, [
                  new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
                  new THREE.Vector3(COFFEE_POS.x + 1.0, 0, CORRIDOR_Z),
                  new THREE.Vector3(COFFEE_POS.x + 0.6, 0, -1.0),
                  new THREE.Vector3(COFFEE_POS.x + 1.0, 0, CORRIDOR_Z),
                  new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
                  new THREE.Vector3(w.cfg.x, 0, 0.85),
                  new THREE.Vector3(w.cfg.x, 0, SEAT_Z),
                ], false, true);
              } else {
                // Visit another cage doorway in the corridor
                const otherX = CELL_CONFIG[CELL_ORDER[Math.floor(Math.random() * CELL_ORDER.length)]].x;
                sendWorkerPath(w, [
                  new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
                  new THREE.Vector3(otherX, 0, CORRIDOR_Z),
                  new THREE.Vector3(w.cfg.x, 0, CORRIDOR_Z),
                  new THREE.Vector3(w.cfg.x, 0, 0.85),
                  new THREE.Vector3(w.cfg.x, 0, SEAT_Z),
                ], false, false);
              }
            }
          }
        }
      }

      // Station prop animations
      const p = cv.props;
      if (p.stamp) p.stamp.position.y = isWorking ? 1.08 + Math.abs(Math.sin(clockSec * 9)) * 0.24 : 1.08;
      if (p.eqBars) p.eqBars.forEach((b, k) => {
        b.scale.y = isWorking ? 0.4 + Math.abs(Math.sin(clockSec * 10 + k * 1.1)) * 1.45 : 0.25;
      });
      if (p.monitor) p.monitor.material.emissiveIntensity = isWorking ? 0.75 + Math.sin(clockSec * 7) * 0.3 : 0.22;
      if (p.faders) p.faders.forEach((f, k) => {
        f.position.z = isWorking ? -0.35 + Math.sin(clockSec * 4.5 + k * 1.4) * 0.22 : -0.35;
      });
      if (p.reels) p.reels.forEach((rl) => { if (isWorking) rl.rotation.z += dt * 4.0; });
      if (p.laser) {
        p.laser.visible = isWorking;
        if (isWorking) p.laser.position.z = -0.35 + Math.sin(clockSec * 5.0) * 0.45;
      }

      // Project floating HTML speech bubble right over worker head
      const tag = labelEls[empId];
      if (tag) {
        projVec.set(w.root.position.x, w.root.position.y + 2.38, w.root.position.z);
        projVec.project(camera);
        if (projVec.z < 1) {
          const sx = (projVec.x * 0.5 + 0.5) * wRect.width;
          const sy = (-projVec.y * 0.5 + 0.5) * wRect.height;
          tag.style.left = `${sx}px`;
          tag.style.top = `${sy}px`;
          tag.style.display = "block";
        } else {
          tag.style.display = "none";
        }
      }
    });

    renderer.render(scene, camera);
  }

  requestAnimationFrame(animate);

  return {
    updateEmployee,
    setJobActive,
    triggerStoryboardDrop,
    setCameraPreset,
    focusOnWorker,
  };
}
