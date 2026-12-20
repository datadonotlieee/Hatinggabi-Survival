/**
 * Hatinggabi Lab — Pokémon Gen-3 GBA-style pixel-art office engine.
 *
 * Native 384x256 canvas (24x16 tiles of 16px), scaled with
 * `image-rendering: pixelated`. Pure vanilla canvas 2D: < 1% CPU, < 8 MB RAM,
 * throttled to 30 FPS and paused while the tab is hidden so FFmpeg and Kokoro
 * keep the full CPU budget on the 8 GB i5-1235U.
 */

const TILE = 16;
const COLS = 24;
const ROWS = 16;
const W = COLS * TILE;
const H = ROWS * TILE;
const OUT = "#202028";

const ORDER = ["director", "asset_artist", "sound_booth", "animator", "horror_mixer", "qa_inspector"];

const EMP = {
  director: {
    name: "PROF. DIRECTOR", seat: [11, 3], face: "up", hand: [11, 4],
    hair: "#6a4028", body: "#f4f4f0", shade: "#c8c8c0", accent: "#d83838", kind: "coat_tie",
  },
  asset_artist: {
    name: "ASSET ARTIST", seat: [16, 3], face: "up", hand: [16, 4],
    hair: "#2d2438", body: "#2b6cb0", shade: "#1e4e8c", accent: "#f6ad55", kind: "beret",
  },
  sound_booth: {
    name: "SOUND BOOTH", seat: [6, 3], face: "up", hand: [6, 4],
    hair: "#382830", body: "#7c3aed", shade: "#5b21b6", accent: "#22d3ee", kind: "headphones",
  },
  animator: {
    name: "2D ANIMATOR", seat: [2, 12], face: "down", hand: [2, 11],
    hair: "#403030", body: "#d83830", shade: "#a02020", accent: "#f8f8f8", kind: "headband",
  },
  horror_mixer: {
    name: "HORROR MIXER", seat: [10, 12], face: "down", hand: [10, 11],
    hair: "#c86030", body: "#2a9058", shade: "#1d6a40", accent: "#ffd166", kind: "headset",
  },
  qa_inspector: {
    name: "QA INSPECTOR", seat: [17, 12], face: "down", hand: [17, 11],
    hair: "#202030", body: "#f4f4f0", shade: "#c8c8c0", accent: "#3868c8", kind: "coat_glasses",
  },
};

const REACTOR_STAND = [19, 9];
const VAULT_TILE = [20, 13];
const POIS = [[8, 6], [13, 7], [5, 11], [14, 10], [3, 6], [21, 11], [16, 6], [12, 15], [6, 15], [19, 15]];

// Blocking furniture footprints [x, y, w, h] in tiles
const FURN = [
  [0, 0, 24, 2],   // back wall
  [0, 0, 2, 3],    // wooden bookshelf
  [3, 2, 1, 1],    // fern
  [5, 1, 3, 2],    // sound booth desk
  [10, 1, 4, 2],   // director desk
  [15, 1, 3, 2],   // asset artist desk
  [21, 2, 2, 1],   // blue stools
  [0, 4, 1, 2],    // box stack
  [8, 4, 1, 1],    // spare chair
  [18, 4, 2, 2],   // box stack
  [0, 8, 3, 3],    // lab bookcase A
  [4, 8, 3, 3],    // lab bookcase B
  [20, 8, 3, 3],   // red-dome capsule machine
  [1, 13, 3, 2],   // animator desk
  [9, 13, 3, 2],   // mixer desk
  [16, 13, 3, 2],  // QA desk
  [21, 13, 2, 2],  // export vault boxes
  [23, 12, 1, 1],  // fern
];

const NIGHT_LAMPS = [[104, 40], [192, 40], [264, 40], [40, 220], [168, 220], [280, 220], [344, 150]];

function rf(c, x, y, w, h, col) {
  c.fillStyle = col;
  c.fillRect(x, y, w, h);
}

function ob(c, x, y, w, h, fill) {
  rf(c, x, y, w, h, OUT);
  rf(c, x + 1, y + 1, w - 2, h - 2, fill);
}

function pixelDisc(c, cx, cy, r, col, topOnly = false) {
  c.fillStyle = col;
  for (let dy = -r; dy <= (topOnly ? 0 : r); dy++) {
    const half = Math.floor(Math.sqrt(r * r - dy * dy));
    c.fillRect(cx - half, cy + dy, half * 2, 1);
  }
}

function pixelRing(c, cx, cy, r, col) {
  c.fillStyle = col;
  for (let d = -r; d <= r; d++) {
    const half = Math.floor(Math.sqrt(r * r - d * d));
    c.fillRect(cx - half, cy + d, 1, 1);
    c.fillRect(cx + half - 1, cy + d, 1, 1);
    c.fillRect(cx + d, cy - half, 1, 1);
    c.fillRect(cx + d, cy + half - 1, 1, 1);
  }
}

export function initGbaOffice(canvas, speakerEl, textEl, onSelect) {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;

  // Collision grid
  const blocked = Array.from({ length: ROWS }, () => new Array(COLS).fill(false));
  for (const [x, y, w, h] of FURN) {
    for (let j = y; j < y + h; j++) {
      for (let i = x; i < x + w; i++) {
        if (j >= 0 && j < ROWS && i >= 0 && i < COLS) blocked[j][i] = true;
      }
    }
  }

  // ------------------------------------------------------------------
  // Pre-bake static pixel-art lab layer once
  // ------------------------------------------------------------------
  const bg = document.createElement("canvas");
  bg.width = W;
  bg.height = H;
  const b = bg.getContext("2d");
  b.imageSmoothingEnabled = false;
  const screens = [];
  const mugs = [];

  const shadow = (x, y, w, h) => {
    b.fillStyle = "rgba(96, 96, 84, 0.24)";
    b.fillRect(x + 2, y + 3, w, h);
  };

  function floorTile(x, y) {
    rf(b, x, y, TILE, TILE, "#D8D8D0");
    rf(b, x, y, TILE, 1, "#E6E6DE");
    rf(b, x, y, 1, TILE, "#E6E6DE");
    rf(b, x + TILE - 1, y, 1, TILE, "#C4C4BC");
    rf(b, x, y + TILE - 1, TILE, 1, "#C4C4BC");
  }

  function wall() {
    rf(b, 0, 0, W, 24, "#B8C0C8");
    rf(b, 0, 0, W, 3, "#A8B0B8");
    for (let x = 0; x < W; x += 32) rf(b, x, 3, 1, 20, "#C8D0D8");
    rf(b, 0, 24, W, 7, "#96A0A8");
    rf(b, 0, 24, W, 1, "#C8D0D8");
    rf(b, 0, 31, W, 1, "#707880");
    // Whiteboard with storyboard scribbles
    ob(b, 236, 3, 64, 19, "#F8F8F8");
    rf(b, 242, 8, 20, 1, "#d83838");
    rf(b, 242, 12, 30, 1, "#3868c8");
    rf(b, 266, 8, 8, 1, OUT);
    rf(b, 280, 15, 14, 1, "#38a050");
    rf(b, 240, 22, 56, 2, "#888890");
    // Wall clock
    pixelDisc(b, 222, 12, 7, OUT);
    pixelDisc(b, 222, 12, 6, "#F8F8F0");
    rf(b, 222, 8, 1, 4, OUT);
    rf(b, 222, 12, 3, 1, OUT);
    // Horror poster
    ob(b, 318, 4, 20, 18, "#283040");
    rf(b, 320, 6, 16, 6, "#d84030");
    rf(b, 320, 14, 16, 1, "#ffd166");
    rf(b, 320, 17, 10, 1, "#ffd166");
  }

  function woodenBookshelf(x, y, w, h) {
    shadow(x, y, w, h);
    ob(b, x, y, w, h, "#B07840");
    const colors = ["#d84030", "#3868c8", "#38a050", "#e8c040", "#9050c0", "#e88838"];
    let ci = 0;
    for (let ry = y + 4; ry + 10 < y + h; ry += 13) {
      rf(b, x + 2, ry, w - 4, 10, "#5a3820");
      for (let bx = x + 3; bx < x + w - 5; bx += 4) {
        const tall = (bx + ry) % 3 === 0 ? 1 : 0;
        rf(b, bx, ry + 1 + tall, 3, 9 - tall, colors[ci++ % colors.length]);
      }
      rf(b, x + 2, ry + 10, w - 4, 2, "#C89058");
    }
  }

  function cardboardBox(x, y, w, h) {
    ob(b, x, y, w, h, "#E0B858");
    rf(b, x + 1, y + 1, w - 2, 3, "#F0D078");
    rf(b, x + Math.floor(w / 2) - 1, y + 1, 2, h - 2, "#B08830");
    rf(b, x + 1, y + h - 3, w - 2, 2, "#C09038");
  }

  function boxStack(x, y, w, h) {
    shadow(x, y, w, h);
    for (let cy = y; cy < y + h; cy += 16) {
      for (let cx = x; cx < x + w; cx += 16) {
        cardboardBox(cx + 1, cy + 1, 14, 15);
      }
    }
  }

  function labBookcase(x, y, w, h) {
    shadow(x, y, w, h);
    ob(b, x, y + 10, w, h - 10, "#E8E8E8");
    // Archive box perched on top
    cardboardBox(x + 12, y, 24, 13);
    const colors = ["#d84030", "#3868c8", "#38a050", "#e8c040", "#3868c8", "#d84030"];
    let ci = 0;
    for (let ry = y + 14; ry < y + 36; ry += 11) {
      rf(b, x + 3, ry, w - 6, 9, "#384048");
      for (let bx = x + 4; bx < x + w - 6; bx += 4) {
        rf(b, bx, ry + 1, 3, 8, colors[ci++ % colors.length]);
      }
      rf(b, x + 3, ry + 9, w - 6, 1, "#B8B8B8");
    }
    rf(b, x + 3, y + 37, w - 6, 9, "#C8C8C8");
    rf(b, x + Math.floor(w / 2) - 1, y + 37, 1, 9, "#9898A0");
    rf(b, x + Math.floor(w / 2) - 5, y + 41, 2, 1, OUT);
    rf(b, x + Math.floor(w / 2) + 3, y + 41, 2, 1, OUT);
  }

  function fern(x, y) {
    ob(b, x + 4, y + 10, 8, 6, "#C87840");
    rf(b, x + 5, y + 11, 6, 1, "#E09858");
    ob(b, x + 1, y + 3, 6, 6, "#289040");
    ob(b, x + 9, y + 3, 6, 6, "#289040");
    ob(b, x + 5, y, 6, 8, "#38a850");
    rf(b, x + 6, y + 1, 2, 3, "#50C060");
    rf(b, x + 2, y + 4, 2, 2, "#50C060");
    rf(b, x + 10, y + 4, 2, 2, "#50C060");
  }

  function blueStool(x, y) {
    ob(b, x + 2, y + 3, 12, 6, "#3868c8");
    rf(b, x + 3, y + 4, 10, 1, "#68a0f0");
    rf(b, x + 3, y + 9, 1, 6, OUT);
    rf(b, x + 12, y + 9, 1, 6, OUT);
    rf(b, x + 3, y + 12, 10, 1, "#606870");
  }

  function mintChair(x, y) {
    ob(b, x + 3, y + 1, 10, 6, "#388848");
    ob(b, x + 2, y + 6, 12, 6, "#58B870");
    rf(b, x + 3, y + 7, 10, 1, "#78D890");
    rf(b, x + 7, y + 12, 2, 2, OUT);
    rf(b, x + 4, y + 14, 8, 1, OUT);
  }

  function desk(x, y, w, h, o) {
    shadow(x, y, w, h);
    rf(b, x, y, w, h, OUT);
    rf(b, x + 1, y + 1, w - 2, h - 10, "#E8C878");
    for (let i = 0; i < w - 6; i += 7) rf(b, x + 2 + i, y + 3 + (i % 3), 4, 1, "#F4DC90");
    rf(b, x + 1, y + h - 9, w - 2, 1, "#C8A050");
    rf(b, x + 1, y + h - 8, w - 2, 7, "#A87838");
    for (let dx = x + 4; dx + 10 < x + w - 2; dx += 14) {
      rf(b, dx, y + h - 7, 10, 5, "#987040");
      rf(b, dx + 4, y + h - 5, 2, 1, "#E8C878");
    }
    if (o.monitor) {
      const [mx, my] = o.monitor;
      ob(b, mx, my, 16, 13, "#D8D0B8");
      rf(b, mx + 1, my + 1, 14, 1, "#F0E8D0");
      ob(b, mx + 2, my + 2, 12, 8, "#283848");
      rf(b, mx + 6, my + 13, 4, 2, "#A8A090");
      screens.push({ x: mx + 3, y: my + 3, w: 10, h: 6, owner: o.owner, kind: "monitor" });
    }
    if (o.books) {
      const [bx, by] = o.books;
      ob(b, bx, by, 6, 8, "#3868c8");
      ob(b, bx + 6, by, 6, 8, "#d84030");
      ob(b, bx + 12, by + 2, 6, 6, "#38a050");
    }
    if (o.openBook) {
      const [bx, by] = o.openBook;
      ob(b, bx, by, 9, 7, "#F8F8F0");
      ob(b, bx + 8, by, 9, 7, "#F8F8F0");
      rf(b, bx + 2, by + 2, 5, 1, "#d84030");
      rf(b, bx + 10, by + 2, 5, 1, "#3868c8");
      rf(b, bx + 2, by + 4, 4, 1, "#888888");
      rf(b, bx + 10, by + 4, 4, 1, "#888888");
    }
    if (o.mug) {
      const [ux, uy] = o.mug;
      ob(b, ux, uy, 5, 5, "#F8F8F8");
      rf(b, ux + 5, uy + 1, 1, 2, OUT);
      rf(b, ux + 1, uy + 1, 3, 1, "#704020");
      mugs.push({ x: ux + 2, y: uy - 1 });
    }
    if (o.tablet) {
      const [tx, ty] = o.tablet;
      ob(b, tx, ty, 13, 9, "#283040");
      screens.push({ x: tx + 2, y: ty + 2, w: 9, h: 5, owner: o.owner, kind: "tablet" });
    }
    if (o.faders) {
      const [fx, fy] = o.faders;
      ob(b, fx, fy, 18, 9, "#384048");
      screens.push({ x: fx + 1, y: fy + 1, w: 16, h: 7, owner: o.owner, kind: "faders" });
    }
    if (o.lightbox) {
      const [lx, ly] = o.lightbox;
      ob(b, lx, ly, 16, 9, "#E8F4FF");
      for (let i = 0; i < 3; i++) rf(b, lx + 3 + i * 4, ly + 2, 2, 5, "#283040");
      screens.push({ x: lx + 1, y: ly + 1, w: 14, h: 7, owner: o.owner, kind: "lightbox" });
    }
  }

  function reactorBase(x, y) {
    ob(b, x, y + 8, 6, 38, "#788090");
    ob(b, x + 42, y + 8, 6, 38, "#788090");
    shadow(x + 4, y + 22, 40, 24);
    ob(b, x + 4, y + 22, 40, 24, "#A0A8B8");
    rf(b, x + 5, y + 23, 38, 3, "#C8D0D8");
    ob(b, x + 16, y + 32, 16, 8, "#283040");
    rf(b, x + 18, y + 34, 2, 2, "#d84030");
    rf(b, x + 22, y + 34, 2, 2, "#38c060");
    rf(b, x + 26, y + 34, 2, 2, "#3868c8");
    rf(b, x + 18, y + 37, 10, 1, "#ffd166");
  }

  // Paint the static lab
  for (let ty = 0; ty < ROWS; ty++) for (let tx = 0; tx < COLS; tx++) floorTile(tx * TILE, ty * TILE);
  wall();
  woodenBookshelf(0, 0, 32, 48);
  fern(48, 32);
  desk(80, 16, 48, 32, { monitor: [84, 19], books: [106, 22], owner: "sound_booth" });
  desk(160, 16, 64, 32, { monitor: [200, 19], openBook: [166, 22], mug: [188, 24], owner: "director" });
  desk(240, 16, 48, 32, { tablet: [244, 21], monitor: [264, 19], owner: "asset_artist" });
  blueStool(336, 32);
  blueStool(352, 32);
  boxStack(0, 64, 16, 32);
  mintChair(128, 64);
  boxStack(288, 64, 32, 32);
  labBookcase(0, 128, 48, 48);
  labBookcase(64, 128, 48, 48);
  reactorBase(320, 128);
  desk(16, 208, 48, 32, { monitor: [38, 210], tablet: [20, 213], owner: "animator" });
  desk(144, 208, 48, 32, { monitor: [148, 210], faders: [166, 213], mug: [184, 224], owner: "horror_mixer" });
  desk(256, 208, 48, 32, { monitor: [284, 210], lightbox: [262, 213], owner: "qa_inspector" });
  boxStack(336, 208, 32, 32);
  rf(b, 340, 228, 10, 4, "#38a050");
  rf(b, 356, 228, 10, 4, "#38a050");
  fern(368, 192);
  for (const id of ORDER) {
    const [sx, sy] = EMP[id].seat;
    mintChair(sx * TILE, sy * TILE);
  }

  // ------------------------------------------------------------------
  // Workers & pathfinding
  // ------------------------------------------------------------------
  const workers = {};
  for (const id of ORDER) {
    const cfg = EMP[id];
    workers[id] = {
      id,
      cfg,
      x: cfg.seat[0],
      y: cfg.seat[1],
      dir: cfg.face,
      path: [],
      queue: [],
      waitT: 0,
      moving: false,
      finalFace: null,
      carry: false,
      status: "idle",
      progress: 0,
      message: "Standing by at my desk.",
      emote: null,
      walkT: 0,
      roamT: 3 + Math.random() * 8,
      initialized: false,
    };
  }

  function bfs(sx, sy, tx, ty) {
    if (tx < 0 || ty < 0 || tx >= COLS || ty >= ROWS || blocked[ty][tx]) return null;
    if (sx === tx && sy === ty) return [];
    const key = (x, y) => y * COLS + x;
    const prev = new Map();
    const q = [[sx, sy]];
    prev.set(key(sx, sy), null);
    const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
    while (q.length) {
      const [cx, cy] = q.shift();
      if (cx === tx && cy === ty) break;
      for (const [dx, dy] of dirs) {
        const nx = cx + dx;
        const ny = cy + dy;
        if (nx < 0 || ny < 0 || nx >= COLS || ny >= ROWS) continue;
        if (blocked[ny][nx]) continue;
        const k = key(nx, ny);
        if (prev.has(k)) continue;
        prev.set(k, key(cx, cy));
        q.push([nx, ny]);
      }
    }
    if (!prev.has(key(tx, ty))) return null;
    const path = [];
    let cur = key(tx, ty);
    while (cur !== null && cur !== key(sx, sy)) {
      path.push([cur % COLS, Math.floor(cur / COLS)]);
      cur = prev.get(cur);
    }
    return path.reverse();
  }

  function route(w, items) {
    w.queue = items.slice();
    w.path = [];
    w.waitT = 0;
  }

  function atSeat(w) {
    return !w.path.length && Math.round(w.x) === w.cfg.seat[0] && Math.round(w.y) === w.cfg.seat[1];
  }

  function seatItem(w, carry = false) {
    return { x: w.cfg.seat[0], y: w.cfg.seat[1], carry };
  }

  // ------------------------------------------------------------------
  // GBA dialog typewriter
  // ------------------------------------------------------------------
  let typeTimer = null;
  let typing = false;
  let lastSpeaker = null;

  function say(speaker, text, id = null) {
    if (speakerEl) speakerEl.textContent = speaker;
    lastSpeaker = id;
    if (!textEl) return;
    if (typeTimer) clearInterval(typeTimer);
    const full = String(text || "");
    let i = 0;
    typing = true;
    textEl.textContent = "";
    typeTimer = setInterval(() => {
      i += 2;
      textEl.textContent = full.slice(0, i);
      if (i >= full.length) {
        clearInterval(typeTimer);
        typeTimer = null;
        typing = false;
      }
    }, 18);
  }

  // ------------------------------------------------------------------
  // Public state controls
  // ------------------------------------------------------------------
  let jobActive = false;
  let nightMode = false;
  let reactorT = 0;
  let vaultT = 0;
  let bannerT = 5;
  let bannerText = "HATINGGABI LAB";
  let selectedId = null;
  let selectedT = 0;

  function triggerStoryboardDrop(title = "") {
    if (reactorT > 0) return;
    reactorT = 4.5;
    const d = workers.director;
    d.emote = { ch: "!", t: 2.2 };
    route(d, [
      { x: REACTOR_STAND[0], y: REACTOR_STAND[1], carry: false, face: "right" },
      { wait: 0.7 },
      seatItem(d, true),
    ]);
    say(
      d.cfg.name,
      title
        ? `A new storyboard cartridge arrived: "${title}"! Taking it to my desk for Gate 1.`
        : "A storyboard cartridge popped out of the capsule machine! Grabbing it now.",
      "director"
    );
  }

  function updateEmployee(emp) {
    const w = workers[emp.employee_id];
    if (!w) return;
    const prev = w.status;
    w.status = emp.status;
    w.progress = Math.max(0, Math.min(100, Number(emp.progress || 0)));
    w.message = emp.message || "";

    if (!w.initialized) {
      w.initialized = true;
      return;
    }

    if (emp.status !== prev) {
      if (emp.status === "working") {
        w.emote = { ch: w.id === "sound_booth" ? "\u266A" : "!", t: 2.4 };
        if (w.id === "director") {
          triggerStoryboardDrop(emp.episode_stem || "");
        } else if (!atSeat(w)) {
          route(w, [seatItem(w, true)]);
        }
      } else if (emp.status === "done") {
        w.emote = { ch: "\u2605", t: 2.4 };
        if (w.id === "qa_inspector") {
          vaultT = 3.0;
          route(w, [
            { x: VAULT_TILE[0], y: VAULT_TILE[1], carry: true, face: "right" },
            { wait: 0.6 },
            seatItem(w, false),
          ]);
        } else {
          const nextId = ORDER[ORDER.indexOf(w.id) + 1];
          if (nextId) {
            const [hx, hy] = EMP[nextId].hand;
            route(w, [{ x: hx, y: hy, carry: true }, { wait: 0.45 }, seatItem(w, false)]);
          }
        }
      } else if (emp.status === "error") {
        w.emote = { ch: "?", t: 4.0 };
      }
      say(w.cfg.name, w.message, w.id);
    } else if (lastSpeaker === w.id && !typing && textEl) {
      textEl.textContent = w.message;
    }
  }

  function setJobActive(active, stem = "") {
    const was = jobActive;
    jobActive = Boolean(active);
    if (jobActive && !was) {
      bannerText = stem ? `ON AIR: ${stem}`.slice(0, 28) : "ON AIR";
      bannerT = 4;
    }
  }

  function setNightMode(enabled) {
    nightMode = Boolean(enabled);
  }

  function focusEmployee(id) {
    const w = workers[id];
    if (!w) return;
    selectedId = id;
    selectedT = 3.5;
    const pct = w.status === "working" ? ` (${Math.round(w.progress)}%)` : "";
    say(`${w.cfg.name}${pct}`, w.message || "...", id);
  }

  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const ix = ((e.clientX - rect.left) * W) / rect.width;
    const iy = ((e.clientY - rect.top) * H) / rect.height;
    const sorted = ORDER.map((id) => workers[id]).sort((a, b2) => b2.y - a.y);
    for (const w of sorted) {
      const sx = Math.round(w.x * TILE);
      const sy = Math.round(w.y * TILE) - 6;
      if (ix >= sx - 1 && ix <= sx + 17 && iy >= sy - 2 && iy <= sy + 23) {
        focusEmployee(w.id);
        if (onSelect) onSelect(w.id);
        return;
      }
    }
  });

  // ------------------------------------------------------------------
  // Per-frame simulation
  // ------------------------------------------------------------------
  function stepWorker(w, dt) {
    if (w.emote) {
      w.emote.t -= dt;
      if (w.emote.t <= 0) w.emote = null;
    }

    if (w.waitT > 0) {
      w.waitT -= dt;
      return;
    }

    if (!w.path.length) {
      if (w.queue.length) {
        const it = w.queue.shift();
        if (it.wait) {
          w.waitT = it.wait;
          return;
        }
        w.carry = Boolean(it.carry);
        w.finalFace = it.face || null;
        w.path = bfs(Math.round(w.x), Math.round(w.y), it.x, it.y) || [];
        w.moving = true;
        if (!w.path.length && w.finalFace) w.dir = w.finalFace;
      } else if (w.moving) {
        w.moving = false;
        if (atSeat(w)) {
          w.dir = w.cfg.face;
          w.carry = false;
        } else if (w.finalFace) {
          w.dir = w.finalFace;
        }
      } else if (!jobActive && w.status !== "working") {
        w.roamT -= dt;
        if (w.roamT <= 0) {
          w.roamT = 6 + Math.random() * 9;
          const [px, py] = POIS[Math.floor(Math.random() * POIS.length)];
          if (Math.random() < 0.35) w.emote = { ch: "...", t: 1.8 };
          route(w, [{ x: px, y: py, carry: false }, { wait: 1.2 + Math.random() * 1.5 }, seatItem(w, false)]);
        }
      }
    }

    if (w.path.length) {
      const speed = w.carry || jobActive ? 6.0 : 3.6;
      const [nx, ny] = w.path[0];
      const dx = nx - w.x;
      const dy = ny - w.y;
      const step = speed * dt;
      if (Math.abs(dx) > 1e-3) {
        w.x += Math.sign(dx) * Math.min(Math.abs(dx), step);
        w.dir = dx > 0 ? "right" : "left";
      } else if (Math.abs(dy) > 1e-3) {
        w.y += Math.sign(dy) * Math.min(Math.abs(dy), step);
        w.dir = dy > 0 ? "down" : "up";
      }
      if (Math.abs(nx - w.x) < 1e-3 && Math.abs(ny - w.y) < 1e-3) {
        w.x = nx;
        w.y = ny;
        w.path.shift();
        if (!w.path.length && w.finalFace) w.dir = w.finalFace;
      }
      w.walkT += dt;
    }
  }

  // ------------------------------------------------------------------
  // Drawing helpers
  // ------------------------------------------------------------------
  function drawCharacter(w, t) {
    const c = w.cfg;
    const moving = w.path.length > 0;
    const frame = moving ? Math.floor(w.walkT * 8) % 4 : 0;
    const working = w.status === "working" && atSeat(w);
    const bob = frame === 1 || frame === 3 ? -1 : 0;
    const sx = Math.round(w.x * TILE);
    const sy = Math.round(w.y * TILE) - 6;
    const dir = w.dir;
    const skin = "#f8c8a0";
    const R = (x, y, ww, hh, col) => rf(ctx, sx + x, sy + y + bob, ww, hh, col);

    // Shadow
    ctx.fillStyle = "rgba(48, 48, 40, 0.28)";
    ctx.fillRect(sx + 3, sy + 20, 10, 2);
    ctx.fillRect(sx + 4, sy + 19, 8, 1);

    // Leg geometry (walk cycle)
    const legLH = frame === 1 ? 3 : 4;
    const legRH = frame === 3 ? 3 : 4;
    const side = dir === "left" || dir === "right";

    // Arm swing / work typing
    let armL = 0;
    let armR = 0;
    if (moving) {
      armL = frame === 1 ? -1 : frame === 3 ? 1 : 0;
      armR = -armL;
    } else if (working) {
      const k = Math.floor(t * 9) % 2;
      armL = k ? -2 : 0;
      armR = k ? 0 : -2;
    }

    // Outline pass
    if (side) {
      R(5, 15, 6, legLH + 2, OUT);
    } else {
      R(3, 15, 5, legLH + 2, OUT);
      R(8, 15, 5, legRH + 2, OUT);
    }
    R(3, 10, 10, 8, OUT);
    if (!side) {
      R(1, 10 + armL, 4, 7, OUT);
      R(11, 10 + armR, 4, 7, OUT);
    }
    R(2, 0, 12, 12, OUT);

    // Legs
    if (side) {
      R(6, 16, 2, legLH, "#383848");
      R(8, 16, 2, legRH, "#2a2a38");
    } else {
      R(4, 16, 3, legLH, "#383848");
      R(9, 16, 3, legRH, "#383848");
    }

    // Body
    R(4, 11, 8, 6, c.body);
    R(4, 16, 8, 1, c.shade);
    if (c.kind === "coat_tie" && dir !== "up") {
      R(7, 11, 2, 4, c.accent);
      R(6, 11, 1, 1, "#3868c8");
      R(9, 11, 1, 1, "#3868c8");
    }
    if (c.kind === "coat_glasses" && dir !== "up") R(7, 11, 2, 3, c.accent);
    if (c.kind === "headband" && dir !== "up") R(4, 13, 8, 1, "#202028");
    if (c.kind === "beret" && dir !== "up") R(5, 11, 6, 5, "#1e4e8c");

    // Arms
    if (side) {
      const swing = moving ? (frame === 1 ? -1 : frame === 3 ? 1 : 0) : working ? (Math.floor(t * 9) % 2 ? -1 : 0) : 0;
      const ax = dir === "left" ? 5 : 8;
      R(ax - 1, 11 + swing, 4, 6, OUT);
      R(ax, 12 + swing, 2, 4, c.body);
      R(ax, 16 + swing, 2, 1, skin);
    } else {
      R(2, 11 + armL, 2, 4, c.body);
      R(2, 15 + armL, 2, 1, skin);
      R(12, 11 + armR, 2, 4, c.body);
      R(12, 15 + armR, 2, 1, skin);
    }

    // Head
    R(3, 2, 10, 9, skin);
    R(3, 10, 10, 1, "#e0a880");

    // Hair (direction-aware)
    if (dir === "up") {
      R(3, 1, 10, 9, c.hair);
    } else if (dir === "down") {
      R(3, 1, 10, 4, c.hair);
      R(3, 5, 1, 3, c.hair);
      R(12, 5, 1, 3, c.hair);
    } else if (dir === "left") {
      R(3, 1, 10, 4, c.hair);
      R(8, 5, 5, 4, c.hair);
    } else {
      R(3, 1, 10, 4, c.hair);
      R(3, 5, 5, 4, c.hair);
    }

    // Accessories
    if (c.kind === "headphones") {
      R(4, 0, 8, 1, OUT);
      R(1, 4, 3, 5, OUT);
      R(2, 5, 1, 3, c.accent);
      R(12, 4, 3, 5, OUT);
      R(13, 5, 1, 3, c.accent);
    } else if (c.kind === "headband") {
      R(3, 3, 10, 2, c.accent);
      R(3, 4, 10, 1, "#c8c8d0");
    } else if (c.kind === "headset" && dir !== "up") {
      R(2, 5, 2, 3, c.accent);
      R(4, 8, 3, 1, OUT);
    } else if (c.kind === "beret") {
      R(2, 0, 12, 3, OUT);
      R(3, 1, 10, 2, c.accent);
      R(10, -1, 3, 2, c.accent);
    }

    // Eyes
    if (dir === "down") {
      R(5, 6, 1, 2, OUT);
      R(10, 6, 1, 2, OUT);
      if (c.kind === "coat_glasses") {
        R(4, 5, 3, 1, OUT);
        R(9, 5, 3, 1, OUT);
        R(7, 6, 2, 1, OUT);
      }
    } else if (dir === "left") {
      R(4, 6, 1, 2, OUT);
    } else if (dir === "right") {
      R(11, 6, 1, 2, OUT);
    }

    // Carried glowing GBA cartridge held overhead (Pokémon item pose!)
    let overheadY = sy - 4;
    if (w.carry) {
      const glow = Math.floor(t * 6) % 2 ? "#ffe08a" : "#ffd166";
      rf(ctx, sx + 4, sy - 7 + bob, 8, 7, OUT);
      rf(ctx, sx + 5, sy - 6 + bob, 6, 5, glow);
      rf(ctx, sx + 6, sy - 5 + bob, 4, 2, "#d84030");
      overheadY = sy - 12;
    }

    // Progress bar for working staff
    if (working) {
      rf(ctx, sx - 1, overheadY - 1, 18, 4, OUT);
      rf(ctx, sx, overheadY, 16, 2, "#384048");
      rf(ctx, sx, overheadY, Math.round((16 * w.progress) / 100), 2, "#ffd166");
      overheadY -= 5;
    }

    // Emote bubble
    if (w.emote) {
      const bw = w.emote.ch.length > 1 ? 15 : 11;
      const bx = sx + 8 - Math.floor(bw / 2);
      const by = overheadY - 11;
      ob(ctx, bx, by, bw, 10, "#F8F8F8");
      rf(ctx, bx + Math.floor(bw / 2) - 1, by + 10, 3, 1, OUT);
      rf(ctx, bx + Math.floor(bw / 2), by + 11, 1, 1, OUT);
      ctx.fillStyle = w.emote.ch === "?" ? "#d83838" : w.emote.ch === "\u2605" ? "#d0a020" : OUT;
      ctx.font = "bold 8px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(w.emote.ch, bx + bw / 2, by + 5.5);
      overheadY = by - 2;
    }

    // Selection bouncing ▼ arrow
    if (selectedId === w.id && selectedT > 0) {
      const ay = overheadY - 6 + (Math.floor(t * 4) % 2);
      const ax = sx + 8;
      rf(ctx, ax - 4, ay - 1, 9, 1, OUT);
      rf(ctx, ax - 3, ay, 7, 1, "#e83838");
      rf(ctx, ax - 2, ay + 1, 5, 1, "#e83838");
      rf(ctx, ax - 1, ay + 2, 3, 1, "#e83838");
      rf(ctx, ax, ay + 3, 1, 1, "#e83838");
    }
  }

  function drawScreens(t) {
    for (const s of screens) {
      const w = workers[s.owner];
      const working = w && w.status === "working";
      const done = w && w.status === "done";
      if (s.kind === "monitor") {
        if (working) {
          rf(ctx, s.x, s.y, s.w, s.h, "#103828");
          for (let i = 0; i < s.w; i++) {
            const hgt = 1 + Math.floor(Math.abs(Math.sin(t * 8 + i * 0.9)) * (s.h - 1));
            rf(ctx, s.x + i, s.y + s.h - hgt, 1, hgt, i % 2 ? "#58e090" : "#ffd166");
          }
        } else if (done) {
          rf(ctx, s.x, s.y, s.w, s.h, "#1f5a3a");
          rf(ctx, s.x + 3, s.y + 3, 1, 1, "#a0f0c0");
          rf(ctx, s.x + 4, s.y + 4, 1, 1, "#a0f0c0");
          rf(ctx, s.x + 5, s.y + 3, 1, 1, "#a0f0c0");
          rf(ctx, s.x + 6, s.y + 2, 1, 1, "#a0f0c0");
        } else {
          rf(ctx, s.x, s.y, s.w, s.h, "#304858");
          if (Math.floor(t * 2) % 2) rf(ctx, s.x + 1, s.y + 1, 2, 1, "#90c8e0");
        }
      } else if (s.kind === "tablet") {
        rf(ctx, s.x, s.y, s.w, s.h, working ? "#48a8e0" : "#3890c8");
        if (working) {
          const px = Math.floor(t * 10) % s.w;
          rf(ctx, s.x + px, s.y + 1 + (px % 3), 2, 1, "#102030");
        }
      } else if (s.kind === "faders") {
        rf(ctx, s.x, s.y, s.w, s.h, "#384048");
        for (let k = 0; k < 5; k++) {
          rf(ctx, s.x + 2 + k * 3, s.y + 1, 1, s.h - 2, "#202028");
          const off = working ? Math.floor((Math.sin(t * 5 + k * 1.3) + 1) * 1.8) : 2;
          rf(ctx, s.x + 1 + k * 3, s.y + off, 3, 2, k % 2 ? "#ffd166" : "#58d080");
        }
      } else if (s.kind === "lightbox" && working) {
        const lx = s.x + (Math.floor(t * 12) % s.w);
        rf(ctx, lx, s.y, 1, s.h, "#38e070");
      }
    }
  }

  function drawReactor(t) {
    const cx = 344;
    const cy = 146;
    const active = reactorT > 0 || jobActive;
    // Tower LEDs
    for (let k = 0; k < 5; k++) {
      const on = Math.floor(t * (active ? 8 : 2) + k) % 2 === 0;
      rf(ctx, 322, 140 + k * 6, 2, 2, on ? (active ? "#ff5a46" : "#58d080") : "#404850");
      rf(ctx, 364, 140 + k * 6, 2, 2, on ? "#ffd166" : "#404850");
    }
    // Dome
    pixelDisc(ctx, cx, cy, 15, OUT, true);
    const pulse = active ? (Math.floor(t * 6) % 2 ? "#ff5a46" : "#e84838") : "#d84030";
    pixelDisc(ctx, cx, cy, 14, pulse, true);
    pixelDisc(ctx, cx, cy, 9, active ? "#ff7a66" : "#e85848", true);
    rf(ctx, cx - 8, cy - 10, 3, 2, "#ff9888");
    rf(ctx, cx - 7, cy - 11, 1, 1, "#ffffff");
    rf(ctx, cx - 6, cy - 9, 1, 1, "#ffffff");
    // Ring band below dome
    rf(ctx, cx - 16, cy, 32, 4, OUT);
    rf(ctx, cx - 15, cy + 1, 30, 2, "#8890A0");
    if (active) {
      for (let k = 0; k < 2; k++) {
        const rr = 16 + ((t * 14 + k * 8) % 16);
        ctx.globalAlpha = Math.max(0, 1 - (rr - 16) / 16) * 0.85;
        pixelRing(ctx, cx, cy - 2, Math.floor(rr), "#ff6a5a");
      }
      ctx.globalAlpha = 1;
    }
  }

  function drawSteam(t) {
    for (const m of mugs) {
      for (let k = 0; k < 3; k++) {
        const py = m.y - ((t * 6 + k * 3) % 8);
        ctx.fillStyle = "rgba(255,255,255,0.85)";
        ctx.fillRect(m.x + (k % 2), Math.floor(py), 1, 1);
      }
    }
  }

  function drawVaultFlash(t) {
    if (vaultT <= 0) return;
    if (Math.floor(t * 8) % 2) {
      ctx.fillStyle = "rgba(88, 240, 144, 0.55)";
      ctx.fillRect(334, 206, 36, 2);
      ctx.fillRect(334, 238, 36, 2);
      ctx.fillRect(334, 206, 2, 34);
      ctx.fillRect(368, 206, 2, 34);
    }
    ctx.fillStyle = "#ffd166";
    ctx.font = "bold 8px monospace";
    ctx.textAlign = "center";
    ctx.fillText("\u2605 SAVED \u2605", 352, 200);
  }

  function drawOverlays(t) {
    if (bannerT > 0) {
      const slide = Math.min(1, (bannerT > 3.6 ? 4 - bannerT : bannerT) * 3);
      const y = Math.round(-20 + slide * 24);
      const bw = Math.min(150, 20 + bannerText.length * 5);
      ob(ctx, 4, y, bw, 18, "#785030");
      rf(ctx, 6, y + 2, bw - 4, 14, "#F8F0D8");
      rf(ctx, 6, y + 14, bw - 4, 2, "#D8C8A0");
      ctx.fillStyle = "#404040";
      ctx.font = "bold 8px monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(bannerText, 11, y + 9);
    }
    if (jobActive) {
      ob(ctx, W - 64, 4, 60, 14, "#701820");
      ctx.fillStyle = Math.floor(t * 3) % 2 ? "#ff5a5a" : "#ffffff";
      ctx.font = "bold 8px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("\u25CF ON AIR", W - 34, 11);
    }
  }

  function drawNight() {
    if (!nightMode) return;
    ctx.fillStyle = "rgba(14, 16, 48, 0.52)";
    ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = "lighter";
    for (const [lx, ly] of NIGHT_LAMPS) {
      const g = ctx.createRadialGradient(lx, ly, 2, lx, ly, 46);
      g.addColorStop(0, "rgba(255, 196, 120, 0.32)");
      g.addColorStop(1, "rgba(255, 196, 120, 0)");
      ctx.fillStyle = g;
      ctx.fillRect(lx - 46, ly - 46, 92, 92);
    }
    ctx.globalCompositeOperation = "source-over";
  }

  // ------------------------------------------------------------------
  // Main loop (30 FPS, paused when tab hidden)
  // ------------------------------------------------------------------
  let lastMs = 0;
  let clock = 0;

  function frame(nowMs) {
    requestAnimationFrame(frame);
    if (document.hidden) return;
    if (nowMs - lastMs < 33) return;
    const dt = Math.min(0.1, (nowMs - lastMs) / 1000 || 0.033);
    lastMs = nowMs;
    clock += dt;

    if (reactorT > 0) reactorT -= dt;
    if (vaultT > 0) vaultT -= dt;
    if (bannerT > 0) bannerT -= dt;
    if (selectedT > 0) selectedT -= dt;

    for (const id of ORDER) stepWorker(workers[id], dt);

    ctx.drawImage(bg, 0, 0);
    drawScreens(clock);
    drawSteam(clock);
    drawReactor(clock);
    drawVaultFlash(clock);

    // Y-sorted characters (painter's algorithm)
    const sorted = ORDER.map((id) => workers[id]).sort((a, b2) => a.y - b2.y);
    for (const w of sorted) drawCharacter(w, clock);

    drawNight();
    drawOverlays(clock);
  }
  requestAnimationFrame(frame);

  say(
    "PROF. DIRECTOR",
    "Welcome to HATINGGABI LAB! Drop a storyboard in the STORY tab and my team will voice, animate, mix and QA it right here."
  );

  return {
    updateEmployee,
    setJobActive,
    triggerStoryboardDrop,
    setNightMode,
    focusEmployee,
    say,
    getWorker: (id) => workers[id],
  };
}
