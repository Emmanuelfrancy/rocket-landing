/* ==========================================================================
   TriThrust 3D: MuJoCo PPO rocket playback in a custom 3D canvas view
   ========================================================================== */
(() => {
  "use strict";

  const DT = 0.02;
  const HALF_HEIGHT = 1.5;
  const TAU = Math.PI * 2;
  const PILOTS = {
    ppo: { label: "PPO pilot", color: "#68f0c2", trail: "rgba(104, 240, 194, 0.55)" },
    random: { label: "Random pilot", color: "#ff9452", trail: "rgba(255, 148, 82, 0.45)" },
  };
  const REASONS = {
    landed: "Soft landing",
    missed_pad: "Missed the pad",
    too_fast: "Hit too fast",
    sideways_speed: "Sideways impact",
    too_tilted: "Landed tilted",
    out_of_bounds: "Left the zone",
    fell_over: "Fell over",
    timeout: "Out of time",
  };

  const app = {
    metrics: null,
    episode: null,
    pilot: "ppo",
    speed: 2,
    seed: null,
    pos: 0,
    playing: false,
    finished: false,
    effect: null,
    lastTs: 0,
    requestId: 0,
    dragging: false,
    lastX: 0,
    lastY: 0,
    az: 0.72,
    el: 0.34,
    dist: 35,
  };

  const TEST_MODE = new URLSearchParams(window.location.search).has("test");
  const $ = (id) => document.getElementById(id);
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const fract = (value) => value - Math.floor(value);
  const rand = (i, salt) => fract(Math.sin((i + 1) * 127.1 + salt * 311.7) * 43758.5453);

  /* ========================================================================
     3D vector and quaternion helpers
     ======================================================================== */

  const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const vMul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const vCross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const vNorm = (a) => {
    const len = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / len, a[1] / len, a[2] / len];
  };

  function quatRotate(q, v) {
    const [w, x, y, z] = q;
    const [vx, vy, vz] = v;
    const tx = 2 * (y * vz - z * vy);
    const ty = 2 * (z * vx - x * vz);
    const tz = 2 * (x * vy - y * vx);
    return [
      vx + w * tx + (y * tz - z * ty),
      vy + w * ty + (z * tx - x * tz),
      vz + w * tz + (x * ty - y * tx),
    ];
  }

  function quatLerp(a, b, t) {
    const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    const sign = dot < 0 ? -1 : 1;
    const q = [
      a[0] + (b[0] * sign - a[0]) * t,
      a[1] + (b[1] * sign - a[1]) * t,
      a[2] + (b[2] * sign - a[2]) * t,
      a[3] + (b[3] * sign - a[3]) * t,
    ];
    const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
  }

  /* ========================================================================
     Canvas, stars and camera
     ======================================================================== */

  const canvas = $("sky3d");
  const ctx = canvas.getContext("2d");
  let view = { w: 0, h: 0, dpr: 1 };

  const stars = [];
  (() => {
    let state = 20261223;
    const next = () => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 4294967296;
    };
    for (let i = 0; i < 150; i += 1) {
      stars.push({ x: next(), y: next() * 0.82, r: 0.35 + next() * 1.15, base: 0.25 + next() * 0.65, phase: next() * TAU, speed: 0.0007 + next() * 0.0018 });
    }
  })();

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    view = { w, h, dpr };
  }

  function cameraBasis() {
    const target = [0, 0, 6.6];
    const el = clamp(app.el, 0.12, 1.15);
    const d = app.dist;
    const cam = [
      target[0] + d * Math.cos(el) * Math.cos(app.az),
      target[1] + d * Math.cos(el) * Math.sin(app.az),
      target[2] + d * Math.sin(el),
    ];
    const f = vNorm(vSub(target, cam));
    const r = vNorm(vCross(f, [0, 0, 1]));
    const u = vCross(r, f);
    const focal = Math.min(view.w, view.h) * 1.32;
    return { cam, f, r, u, focal, cx: view.w * 0.5, cy: view.h * 0.55 };
  }

  function project(p, c) {
    const rel = vSub(p, c.cam);
    const z = vDot(rel, c.f);
    if (z <= 0.25) return null;
    return {
      x: c.cx + (c.focal * vDot(rel, c.r)) / z,
      y: c.cy - (c.focal * vDot(rel, c.u)) / z,
      z,
      s: c.focal / z,
    };
  }

  function path3d(points, c, close = false) {
    ctx.beginPath();
    let started = false;
    for (const p of points) {
      const q = project(p, c);
      if (!q) continue;
      if (!started) { ctx.moveTo(q.x, q.y); started = true; }
      else ctx.lineTo(q.x, q.y);
    }
    if (close) ctx.closePath();
    return started;
  }

  /* ========================================================================
     Scene drawing
     ======================================================================== */

  function drawBackdrop(now) {
    const { w, h } = view;
    const sky = ctx.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, "#030712");
    sky.addColorStop(0.48, "#07152b");
    sky.addColorStop(1, "#0c1c34");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    const glow = ctx.createRadialGradient(w * 0.74, h * 0.16, 0, w * 0.74, h * 0.16, Math.max(w, h) * 0.5);
    glow.addColorStop(0, "rgba(76, 130, 255, 0.16)");
    glow.addColorStop(0.45, "rgba(60, 110, 220, 0.06)");
    glow.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);

    for (const star of stars) {
      const alpha = clamp(star.base + 0.22 * Math.sin(now * star.speed + star.phase), 0.06, 1);
      ctx.fillStyle = `rgba(210, 228, 255, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(star.x * w, star.y * h * 0.9, star.r, 0, TAU);
      ctx.fill();
    }
  }

  function drawGround(c, now) {
    ctx.save();

    // Grid lines on the ground plane.
    ctx.lineWidth = 1;
    for (let i = -18; i <= 18; i += 3) {
      const alpha = i === 0 ? 0.19 : 0.075;
      ctx.strokeStyle = `rgba(145, 180, 235, ${alpha})`;
      if (path3d([[i, -18, 0], [i, 18, 0]], c)) ctx.stroke();
      if (path3d([[-18, i, 0], [18, i, 0]], c)) ctx.stroke();
    }

    // Landing pad disc.
    const ringPts = [];
    for (let i = 0; i < 56; i += 1) {
      const a = (i / 56) * TAU;
      ringPts.push([Math.cos(a) * 3.5, Math.sin(a) * 3.5, 0.04]);
    }
    if (path3d(ringPts, c, true)) {
      ctx.fillStyle = "rgba(104, 240, 194, 0.10)";
      ctx.fill();
      ctx.strokeStyle = "rgba(104, 240, 194, 0.85)";
      ctx.lineWidth = 2;
      ctx.shadowColor = "rgba(104, 240, 194, 0.8)";
      ctx.shadowBlur = 12;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    const inner = [];
    for (let i = 0; i < 40; i += 1) {
      const a = (i / 40) * TAU;
      inner.push([Math.cos(a) * 2.2, Math.sin(a) * 2.2, 0.05]);
    }
    if (path3d(inner, c, true)) {
      ctx.strokeStyle = "rgba(104, 240, 194, 0.28)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const center = project([0, 0, 0.05], c);
    if (center) {
      const pulse = 0.55 + 0.45 * Math.sin(now * 0.004);
      const radius = 78 * center.s;
      const g = ctx.createRadialGradient(center.x, center.y, 0, center.x, center.y, radius);
      g.addColorStop(0, `rgba(104, 240, 194, ${(0.2 + 0.1 * pulse).toFixed(3)})`);
      g.addColorStop(1, "rgba(104, 240, 194, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(center.x, center.y, radius, radius * 0.42, 0, 0, TAU);
      ctx.fill();

      const label = project([0, -4.9, 0.05], c);
      if (label) {
        ctx.fillStyle = "rgba(165, 200, 235, 0.48)";
        ctx.font = '600 10px "Cascadia Code", Consolas, monospace';
        ctx.textAlign = "center";
        ctx.fillText("3D LANDING PAD", label.x, label.y);
      }
    }
    ctx.restore();
  }

  function stateAt(pos) {
    const ep = app.episode;
    if (!ep) return null;
    const count = ep.actions.length;
    if (app.finished) return ep.states[count];
    const p = clamp(pos, 0, count);
    const i = Math.min(Math.floor(p), Math.max(count - 1, 0));
    const f = p - i;
    const a = ep.states[i];
    const b = ep.states[i + 1];
    const q = quatLerp([a[3], a[4], a[5], a[6]], [b[3], b[4], b[5], b[6]], f);
    return [
      a[0] + (b[0] - a[0]) * f,
      a[1] + (b[1] - a[1]) * f,
      a[2] + (b[2] - a[2]) * f,
      q[0], q[1], q[2], q[3],
      a[7] + (b[7] - a[7]) * f,
      a[8] + (b[8] - a[8]) * f,
      a[9] + (b[9] - a[9]) * f,
      a[10] + (b[10] - a[10]) * f,
    ];
  }

  function drawTrail(c, meta) {
    const ep = app.episode;
    if (!ep) return;
    const count = ep.actions.length;
    const cursor = app.finished ? count : Math.min(app.pos, count);
    if (cursor <= 0.02) return;

    ctx.save();
    ctx.strokeStyle = meta.trail;
    ctx.lineWidth = 1.7;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    let started = false;
    const whole = Math.floor(cursor);
    for (let i = 0; i <= whole; i += 1) {
      const s = ep.states[i];
      const q = project([s[0], s[1], s[2]], c);
      if (!q) continue;
      if (!started) { ctx.moveTo(q.x, q.y); started = true; }
      else ctx.lineTo(q.x, q.y);
    }
    if (whole < count) {
      const s = stateAt(cursor);
      const q = project([s[0], s[1], s[2]], c);
      if (q && started) ctx.lineTo(q.x, q.y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    const start = ep.states[0];
    const q = project([start[0], start[1], start[2]], c);
    if (q) {
      ctx.strokeStyle = meta.trail;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(q.x, q.y, 4, 0, TAU);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawJet(c, origin, dir, strength, color, now, phase) {
    if (strength < 0.02) return;
    const a = project(origin, c);
    const b = project(vAdd(origin, vMul(dir, 0.35 + 1.3 * strength)), c);
    if (!a || !b) return;
    const flicker = 0.82 + 0.18 * Math.sin(now * 0.03 + phase * 4.1);
    const len = Math.hypot(b.x - a.x, b.y - a.y) * flicker;
    const nx = (b.x - a.x) / (len || 1);
    const ny = (b.y - a.y) / (len || 1);
    const w = Math.max(2, 5.5 * a.s * 0.16 + 3 * strength);
    const tipX = a.x + nx * len;
    const tipY = a.y + ny * len;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const glow = ctx.createRadialGradient(a.x, a.y, 0, a.x, a.y, w * 4.5);
    glow.addColorStop(0, `rgba(255, 175, 95, ${(0.45 * strength).toFixed(3)})`);
    glow.addColorStop(1, "rgba(255, 110, 40, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(a.x, a.y, w * 4.5, 0, TAU);
    ctx.fill();

    const grad = ctx.createLinearGradient(a.x, a.y, tipX, tipY);
    grad.addColorStop(0, color);
    grad.addColorStop(0.48, "rgba(255, 150, 70, 0.7)");
    grad.addColorStop(1, "rgba(255, 80, 30, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(a.x - ny * w, a.y + nx * w);
    ctx.quadraticCurveTo(tipX - ny * w * 0.45, tipY + nx * w * 0.45, tipX, tipY);
    ctx.quadraticCurveTo(tipX + ny * w * 0.45, tipY - nx * w * 0.45, a.x + ny * w, a.y - nx * w);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawRocket(c, state, action, meta, now) {
    const pos = [state[0], state[1], state[2]];
    const q = [state[3], state[4], state[5], state[6]];
    const bx = quatRotate(q, [1, 0, 0]);
    const by = quatRotate(q, [0, 1, 0]);
    const bz = quatRotate(q, [0, 0, 1]);

    const base = vAdd(pos, vMul(bz, -HALF_HEIGHT));
    const top = vAdd(pos, vMul(bz, HALF_HEIGHT));
    const nose = vAdd(pos, vMul(bz, 2.3));

    // Shadow on the ground.
    const ground = project([pos[0], pos[1], 0.03], c);
    if (ground) {
      const alpha = clamp(0.32 - (pos[2] - HALF_HEIGHT) * 0.012, 0.05, 0.3);
      ctx.save();
      ctx.fillStyle = `rgba(0, 4, 12, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(ground.x, ground.y, Math.max(8, 0.55 * ground.s), Math.max(3, 0.18 * ground.s), 0, 0, TAU);
      ctx.fill();
      ctx.restore();
    }

    // Flames first, behind the hull.
    if (!app.finished) {
      const main = Number(action[0]) || 0;
      if (main > 0.015) {
        const flicker = 0.9 + 0.1 * Math.sin(now * 0.022) + 0.05 * Math.sin(now * 0.051);
        const tip = vAdd(base, vMul(bz, -(0.9 + 3.4 * Math.sqrt(main)) * flicker));
        const a = project(base, c);
        const b = project(tip, c);
        if (a && b) {
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const len = Math.hypot(dx, dy) || 1;
          const nx = -dy / len;
          const ny = dx / len;
          const w = Math.max(3, 0.30 * a.s * (0.35 + 0.65 * Math.sqrt(main)));

          ctx.save();
          ctx.globalCompositeOperation = "lighter";
          const glow = ctx.createRadialGradient(a.x, a.y, 0, a.x, a.y, w * 5);
          glow.addColorStop(0, `rgba(255, 205, 130, ${(0.4 * main + 0.12).toFixed(3)})`);
          glow.addColorStop(1, "rgba(255, 110, 40, 0)");
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(a.x, a.y, w * 5, 0, TAU);
          ctx.fill();

          const outer = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
          outer.addColorStop(0, "rgba(255, 248, 224, 0.96)");
          outer.addColorStop(0.25, "rgba(255, 190, 95, 0.9)");
          outer.addColorStop(0.7, "rgba(255, 116, 52, 0.58)");
          outer.addColorStop(1, "rgba(255, 80, 30, 0)");
          ctx.fillStyle = outer;
          ctx.beginPath();
          ctx.moveTo(a.x - nx * w, a.y - ny * w);
          ctx.quadraticCurveTo(a.x + dx * 0.42 - nx * w * 0.6, a.y + dy * 0.42 - ny * w * 0.6, b.x, b.y);
          ctx.quadraticCurveTo(a.x + dx * 0.42 + nx * w * 0.6, a.y + dy * 0.42 + ny * w * 0.6, a.x + nx * w, a.y + ny * w);
          ctx.closePath();
          ctx.fill();

          const inner = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
          inner.addColorStop(0, "rgba(255, 255, 245, 0.95)");
          inner.addColorStop(1, "rgba(255, 220, 150, 0)");
          ctx.fillStyle = inner;
          ctx.beginPath();
          ctx.moveTo(a.x - nx * w * 0.42, a.y - ny * w * 0.42);
          ctx.lineTo(b.x, b.y);
          ctx.lineTo(a.x + nx * w * 0.42, a.y + ny * w * 0.42);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }

      // Four small side jets.
      drawJet(c, vAdd(pos, vMul(bx, -0.42)), vMul(bx, -0.7), action[1] || 0, "rgba(180, 210, 255, 0.95)", now, 1.1);
      drawJet(c, vAdd(pos, vMul(bx, 0.42)), vMul(bx, 0.7), action[2] || 0, "rgba(255, 190, 130, 0.95)", now, 2.3);
      drawJet(c, vAdd(pos, vMul(by, -0.42)), vMul(by, -0.7), action[3] || 0, "rgba(200, 170, 255, 0.95)", now, 3.4);
      drawJet(c, vAdd(pos, vMul(by, 0.42)), vMul(by, 0.7), action[4] || 0, "rgba(255, 225, 140, 0.95)", now, 4.6);
    }

    // Pick the body width axis that looks widest from this camera.
    const sideX = project(vAdd(pos, vMul(bx, 0.38)), c);
    const sideY = project(vAdd(pos, vMul(by, 0.38)), c);
    const centerP = project(pos, c);
    let widthAxis = bx;
    if (sideX && sideY && centerP) {
      const dx = Math.hypot(sideX.x - centerP.x, sideX.y - centerP.y);
      const dy = Math.hypot(sideY.x - centerP.x, sideY.y - centerP.y);
      if (dy > dx) widthAxis = by;
    }
    const halfBase = 0.39;
    const halfTop = 0.33;
    const baseA = project(vAdd(base, vMul(widthAxis, -halfBase)), c);
    const baseB = project(vAdd(base, vMul(widthAxis, halfBase)), c);
    const topA = project(vAdd(top, vMul(widthAxis, -halfTop)), c);
    const topB = project(vAdd(top, vMul(widthAxis, halfTop)), c);
    const noseP = project(nose, c);
    if (!baseA || !baseB || !topA || !topB || !noseP) return;

    ctx.save();
    // Body.
    const hull = ctx.createLinearGradient(baseA.x, baseA.y, baseB.x, baseB.y);
    hull.addColorStop(0, "#ffffff");
    hull.addColorStop(0.35, "#e7eff9");
    hull.addColorStop(0.72, "#b6c7dc");
    hull.addColorStop(1, "#7b90aa");
    ctx.fillStyle = hull;
    ctx.strokeStyle = "rgba(4, 10, 22, 0.6)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(baseA.x, baseA.y);
    ctx.lineTo(baseB.x, baseB.y);
    ctx.lineTo(topB.x, topB.y);
    ctx.lineTo(topA.x, topA.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Nose cone.
    const cone = ctx.createLinearGradient(topA.x, topA.y, topB.x, topB.y);
    cone.addColorStop(0, "#ffd7ad");
    cone.addColorStop(0.42, "#ff9b5c");
    cone.addColorStop(1, "#b64d20");
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(topA.x, topA.y);
    ctx.lineTo(topB.x, topB.y);
    ctx.lineTo(noseP.x, noseP.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Orange band across the middle.
    const bandMid = project(vAdd(pos, vMul(bz, -0.35)), c);
    if (bandMid) {
      const bandA = project(vAdd(vAdd(pos, vMul(bz, -0.35)), vMul(widthAxis, -halfBase * 0.98)), c);
      const bandB = project(vAdd(vAdd(pos, vMul(bz, -0.35)), vMul(widthAxis, halfBase * 0.98)), c);
      if (bandA && bandB) {
        ctx.strokeStyle = "#ff9452";
        ctx.lineWidth = Math.max(2.5, 0.16 * bandMid.s);
        ctx.beginPath();
        ctx.moveTo(bandA.x, bandA.y);
        ctx.lineTo(bandB.x, bandB.y);
        ctx.stroke();
      }
    }

    // Porthole.
    const windowP = project(vAdd(pos, vMul(bz, 0.55)), c);
    if (windowP) {
      const radius = Math.max(2.5, 0.17 * windowP.s);
      const glass = ctx.createRadialGradient(windowP.x - radius * 0.3, windowP.y - radius * 0.3, 0, windowP.x, windowP.y, radius);
      glass.addColorStop(0, "#b6efff");
      glass.addColorStop(0.5, "#2e6db5");
      glass.addColorStop(1, "#071b3c");
      ctx.fillStyle = glass;
      ctx.beginPath();
      ctx.arc(windowP.x, windowP.y, radius, 0, TAU);
      ctx.fill();
      ctx.strokeStyle = "rgba(230, 240, 255, 0.7)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Landing legs / fins at the base.
    const baseCenter = project(base, c);
    if (baseCenter) {
      ctx.strokeStyle = "#9db2cc";
      ctx.lineWidth = Math.max(1.4, 0.08 * baseCenter.s);
      for (const side of [-1, 1]) {
        const foot = project(vAdd(vAdd(base, vMul(widthAxis, side * 0.62)), vMul(bz, -0.2)), c);
        if (foot) {
          ctx.beginPath();
          ctx.moveTo(side < 0 ? baseA.x : baseB.x, side < 0 ? baseA.y : baseB.y);
          ctx.lineTo(foot.x, foot.y);
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }

  function drawEffect(c, now) {
    const effect = app.effect;
    if (!effect) return;
    const t = (now - effect.start) / 1000;
    if (effect.type === "success") {
      if (t > 2.4) return;
      const center = project([0, 0, 0.06], c);
      if (!center) return;
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      for (let k = 0; k < 2; k += 1) {
        const tt = Math.max(0, t - k * 0.15);
        const radius = (0.8 + tt * 5.5) * center.s;
        const alpha = Math.max(0, 1 - tt / 1.25) * 0.5;
        if (alpha <= 0) continue;
        ctx.strokeStyle = `rgba(104, 240, 194, ${alpha.toFixed(3)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.ellipse(center.x, center.y, radius, radius * 0.42, 0, 0, TAU);
        ctx.stroke();
      }
      ctx.restore();
    } else if (t <= 2.0) {
      const center = project([effect.x, effect.y, 0.15], c);
      if (!center) return;
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      const fade = Math.max(0, 1 - t / 1.8);
      const flash = ctx.createRadialGradient(center.x, center.y, 0, center.x, center.y, 90 + 90 * Math.min(1, t * 2));
      flash.addColorStop(0, `rgba(255, 248, 225, ${(0.9 * Math.max(0, 1 - t / 0.3)).toFixed(3)})`);
      flash.addColorStop(0.4, `rgba(255, 160, 80, ${(0.55 * fade).toFixed(3)})`);
      flash.addColorStop(1, "rgba(255, 80, 30, 0)");
      ctx.fillStyle = flash;
      ctx.beginPath();
      ctx.arc(center.x, center.y - 12, 95 + 75 * t, 0, TAU);
      ctx.fill();
      const colors = ["255, 224, 150", "255, 160, 80", "255, 105, 55", "255, 245, 220"];
      for (let i = 0; i < 34; i += 1) {
        const angle = (i / 34) * TAU + rand(i, 71) * 0.9;
        const speed = 38 + 96 * rand(i, 91);
        const life = 0.45 + 0.6 * rand(i, 101);
        const alpha = clamp(1 - t / life, 0, 1);
        if (alpha <= 0) continue;
        const px = center.x + Math.cos(angle) * speed * t * center.s * 0.12;
        const py = center.y + Math.sin(angle) * speed * t * center.s * 0.12 + 55 * t * t;
        ctx.fillStyle = `rgba(${colors[i % colors.length]}, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, (1.3 + 2.4 * rand(i, 111)) * (0.5 + 0.5 * alpha), 0, TAU);
        ctx.fill();
      }
      ctx.restore();
    }
  }

  function drawScene(now) {
    if (view.w < 2 || view.h < 2) return;
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.clearRect(0, 0, view.w, view.h);
    drawBackdrop(now);
    const c = cameraBasis();
    drawGround(c, now);

    const ep = app.episode;
    if (!ep) return;
    const meta = PILOTS[ep.pilot] || PILOTS.ppo;
    drawTrail(c, meta);

    const count = ep.actions.length;
    const state = stateAt(app.finished ? count : app.pos);
    if (!state) return;
    let action = [0, 0, 0, 0, 0];
    if (!app.finished) {
      const i = Math.min(Math.floor(clamp(app.pos, 0, count)), Math.max(count - 1, 0));
      action = ep.actions[i] || action;
    }
    drawRocket(c, state, action, meta, now);
    drawEffect(c, now);
  }

  /* ========================================================================
     Telemetry and result toast
     ======================================================================== */

  const ui = {
    statusChip: $("statusChip3d"),
    altValue: $("altValue3d"),
    vsValue: $("vsValue3d"),
    hsValue: $("hsValue3d"),
    tiltValue: $("tiltValue3d"),
    timeValue: $("timeValue3d"),
    fuelValue: $("fuelValue3d"),
    fuelFill: $("fuelFill3d"),
    fuelTrack: $("fuelTrack3d"),
    dropSeed: $("dropSeed3d"),
    toast: $("resultToast3d"),
    stageNote: $("stageNote3d"),
    engines: {
      main: [$("thrMain"), $("thrMainVal")],
      left: [$("thrLeft"), $("thrLeftVal")],
      right: [$("thrRight"), $("thrRightVal")],
      front: [$("thrFront"), $("thrFrontVal")],
      back: [$("thrBack"), $("thrBackVal")],
    },
  };

  function formatSigned(value, digits) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    const rounded = Number(number.toFixed(digits));
    const sign = rounded > 0 ? "+" : rounded < 0 ? "−" : "";
    return sign + Math.abs(rounded).toFixed(digits);
  }

  function setStatus(kind, text) {
    const cls = kind === "success" ? "is-success" : kind === "fail" ? "is-fail" : "is-flying";
    ui.statusChip.className = `status-chip ${cls}`;
    ui.statusChip.textContent = text;
  }

  function setEngine(key, value) {
    const [fill, label] = ui.engines[key];
    const clamped = clamp(Number(value) || 0, 0, 1);
    fill.style.width = `${(clamped * 100).toFixed(1)}%`;
    label.textContent = `${Math.round(clamped * 100)}%`;
  }

  function resetTelemetry(loadingText) {
    ui.altValue.textContent = "—";
    ui.vsValue.textContent = "—";
    ui.hsValue.textContent = "—";
    ui.tiltValue.textContent = "—";
    ui.timeValue.textContent = "—";
    ui.fuelValue.textContent = "—";
    ui.fuelFill.style.width = "0%";
    ui.fuelTrack.setAttribute("aria-valuenow", "0");
    Object.keys(ui.engines).forEach((key) => setEngine(key, 0));
    ui.dropSeed.textContent = "—";
    setStatus("flying", loadingText || "Loading drop");
  }

  function updateTelemetry() {
    const ep = app.episode;
    if (!ep) return;
    const count = ep.actions.length;
    let state;
    let action;
    let elapsed;
    if (app.finished) {
      state = ep.states[count];
      action = [0, 0, 0, 0, 0];
      elapsed = ep.summary.duration;
    } else {
      state = stateAt(app.pos);
      const i = Math.min(Math.floor(clamp(app.pos, 0, count)), Math.max(count - 1, 0));
      action = ep.actions[i] || [0, 0, 0, 0, 0];
      elapsed = clamp(app.pos, 0, count) * DT;
    }
    if (!state) return;

    const altitude = Math.max(0, state[2] - HALF_HEIGHT);
    const vx = state[7];
    const vy = state[8];
    const vz = state[9];
    const bz = quatRotate([state[3], state[4], state[5], state[6]], [0, 0, 1]);
    const tiltRad = Math.acos(clamp(bz[2], -1, 1));

    ui.altValue.textContent = altitude.toFixed(1);
    ui.vsValue.textContent = `${formatSigned(vz, 1)} m/s`;
    ui.hsValue.textContent = `${Math.hypot(vx, vy).toFixed(1)} m/s`;
    ui.tiltValue.textContent = `${((tiltRad * 180) / Math.PI).toFixed(1)}°`;
    ui.timeValue.textContent = `${elapsed.toFixed(1)} s`;

    const fuelPct = clamp(state[10] * 100, 0, 100);
    ui.fuelValue.textContent = `${Math.round(fuelPct)}%`;
    ui.fuelFill.style.width = `${fuelPct.toFixed(1)}%`;
    ui.fuelTrack.setAttribute("aria-valuenow", String(Math.round(fuelPct)));

    setEngine("main", app.finished ? 0 : action[0]);
    setEngine("left", app.finished ? 0 : action[1]);
    setEngine("right", app.finished ? 0 : action[2]);
    setEngine("front", app.finished ? 0 : action[3]);
    setEngine("back", app.finished ? 0 : action[4]);
  }

  function hideToast() {
    ui.toast.hidden = true;
    ui.toast.className = "result-toast";
    ui.toast.replaceChildren();
  }

  function showToast(kind, kicker, title, text) {
    ui.toast.hidden = true;
    ui.toast.className = `result-toast ${kind === "success" ? "is-success" : "is-fail"}`;
    ui.toast.replaceChildren();

    const icon = document.createElement("div");
    icon.className = "toast-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = kind === "success" ? "✓" : "✕";

    const body = document.createElement("div");
    body.className = "toast-body";
    const k = document.createElement("p");
    k.className = "toast-kicker";
    k.textContent = kicker;
    const t = document.createElement("p");
    t.className = "toast-title";
    t.textContent = title;
    const d = document.createElement("p");
    d.className = "toast-text";
    d.textContent = text;
    body.append(k, t, d);

    ui.toast.append(icon, body);
    ui.toast.hidden = false;
    ui.toast.style.animation = "none";
    void ui.toast.offsetWidth;
    ui.toast.style.animation = "";
  }

  function failureText(result) {
    const vz = Math.abs(result.touchdown_vz || 0).toFixed(1);
    const vh = Math.abs(result.touchdown_vh || 0).toFixed(1);
    const tilt = Math.abs(result.touchdown_angle_deg || 0).toFixed(1);
    const distance = Math.abs(result.touchdown_distance || 0).toFixed(1);
    switch (result.reason) {
      case "missed_pad":
        return `Touched down ${distance} m from pad centre. The safe radius is 3.5 m.`;
      case "too_fast":
        return `Hit the surface at ${vz} m/s. The limit is 1.5 m/s.`;
      case "sideways_speed":
        return `Moved sideways at ${vh} m/s on contact. The limit is 0.8 m/s.`;
      case "too_tilted":
        return `Touched down at ${tilt}° of tilt. The limit is 6.9°.`;
      case "fell_over":
        return "The rocket tilted past 69° and tumbled in flight.";
      case "out_of_bounds":
        return "The rocket left the landing zone.";
      case "timeout":
        return "The rocket did not reach the pad within 18 seconds.";
      default:
        return "The rocket could not complete a safe landing.";
    }
  }

  function showResultToast() {
    const ep = app.episode;
    if (!ep) return;
    const r = ep.summary;
    const seedLabel = `drop #${String(ep.seed).padStart(6, "0")}`;
    const kicker = `${ep.pilot_label} · 3D ${seedLabel}`;
    if (r.success) {
      const text = `Score ${Number(r.score).toFixed(1)}. Touchdown ${Math.abs(r.touchdown_vz || 0).toFixed(1)} m/s down, `
        + `${Math.abs(r.touchdown_vh || 0).toFixed(1)} m/s sideways, `
        + `${Math.abs(r.touchdown_angle_deg || 0).toFixed(1)}° tilt.`;
      showToast("success", kicker, `Soft landing · ${ep.pilot_label}`, text);
    } else {
      showToast("fail", kicker, `Crash: ${REASONS[r.reason] || "Unsafe landing"}`, failureText(r));
    }
  }

  /* ========================================================================
     Episode control
     ======================================================================== */

  function randomSeed() {
    return Math.floor(Math.random() * 999_999_999) + 1;
  }

  function pilotNote(pilot) {
    if (pilot === "random") {
      return "The random pilot sends untrained actions. It is the starting baseline.";
    }
    return "PPO chooses main throttle and a wanted lean. The mixer fires the side jets to hold attitude.";
  }

  function syncUrl() {
    const params = new URLSearchParams();
    if (app.pilot !== "ppo") params.set("pilot", app.pilot);
    if (app.seed !== null) params.set("seed", String(app.seed));
    if (app.speed !== 2) params.set("speed", String(app.speed));
    if (TEST_MODE) params.set("test", "1");
    const query = params.toString();
    window.history.replaceState(null, "", query ? `?${query}` : window.location.pathname);
  }

  function updateControls() {
    document.querySelectorAll(".pilot-btn").forEach((btn) => {
      const active = btn.dataset.pilot === app.pilot;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    document.querySelectorAll(".speed-btn").forEach((btn) => {
      const active = Number(btn.dataset.speed) === app.speed;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function finishEpisode(now) {
    const ep = app.episode;
    if (!ep) return;
    const count = ep.actions.length;
    app.pos = count;
    app.playing = false;
    app.finished = true;
    const finalState = ep.states[count];
    app.effect = {
      type: ep.summary.success ? "success" : "fail",
      start: now,
      x: finalState[0],
      y: finalState[1],
    };
    setStatus(ep.summary.success ? "success" : "fail", ep.summary.success ? "Soft landing" : "Crash");
    updateTelemetry();
    showResultToast();
  }

  async function runEpisode() {
    const requestId = app.requestId + 1;
    app.requestId = requestId;
    app.episode = null;
    app.playing = false;
    app.finished = false;
    app.effect = null;
    app.pos = 0;
    hideToast();
    resetTelemetry("Loading drop");
    ui.stageNote.textContent = pilotNote(app.pilot);

    try {
      const response = await fetch("/api/3d/episode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pilot: app.pilot, seed: app.seed }),
      });
      if (!response.ok) {
        let detail = `Request failed with status ${response.status}`;
        try {
          const body = await response.json();
          if (body && body.error) detail = body.error;
        } catch (error) { /* keep the status text */ }
        throw new Error(detail);
      }
      const data = await response.json();
      if (requestId !== app.requestId) return;

      app.episode = data;
      app.pos = 0;
      app.playing = true;
      app.finished = false;
      app.effect = null;
      app.lastTs = performance.now();
      ui.dropSeed.textContent = String(data.seed).padStart(6, "0");
      setStatus("flying", "On approach");
      updateTelemetry();
      syncUrl();
    } catch (error) {
      if (requestId !== app.requestId) return;
      app.episode = null;
      app.playing = false;
      app.finished = false;
      setStatus("fail", "Server error");
      ui.stageNote.textContent = "The 3D simulator did not answer. Check that the server is running and the PPO model is trained.";
      showToast("fail", "Connection error", "The 3D simulation could not load", error.message || "Check the server, then press Replay or New drop.");
    }
  }

  function selectPilot(pilot) {
    if (!PILOTS[pilot] || pilot === app.pilot) return;
    app.pilot = pilot;
    updateControls();
    runEpisode();
  }

  function setSpeed(speed) {
    if (![1, 2, 4].includes(speed)) return;
    app.speed = speed;
    updateControls();
    syncUrl();
  }

  function replayEpisode() {
    if (!app.episode) {
      runEpisode();
      return;
    }
    app.pos = 0;
    app.playing = true;
    app.finished = false;
    app.effect = null;
    app.lastTs = performance.now();
    hideToast();
    resetTelemetry("On approach");
    ui.dropSeed.textContent = String(app.episode.seed).padStart(6, "0");
    setStatus("flying", "On approach");
    updateTelemetry();
  }

  function newDrop() {
    let seed = randomSeed();
    let guard = 0;
    while (seed === app.seed && guard < 5) {
      seed = randomSeed();
      guard += 1;
    }
    app.seed = seed;
    runEpisode();
  }

  /* ========================================================================
     Main animation loop
     ======================================================================== */

  function tick(now) {
    if (app.episode && app.playing) {
      const count = app.episode.actions.length;
      const elapsed = app.lastTs ? Math.min(0.12, (now - app.lastTs) / 1000) : 0;
      app.lastTs = now;
      app.pos = Math.min(count, app.pos + (elapsed * app.speed) / DT);
      if (app.pos >= count) finishEpisode(now);
      else updateTelemetry();
    } else {
      app.lastTs = now;
    }
    drawScene(now);
    window.requestAnimationFrame(tick);
  }

  /* ========================================================================
     Results section (real values from models/ppo3d_metrics.json)
     ======================================================================== */

  const formatPercent = (rate) => `${Math.round(rate * 1000) / 10}%`;
  const formatInt = (value) => Number(value).toLocaleString("en-US");
  const formatSteps = (value) => (value >= 1000 ? `${Math.round(value / 1000)}k` : String(value));

  function tickIndices(count) {
    if (count <= 5) return Array.from({ length: count }, (_, i) => i);
    return [0, Math.round((count - 1) / 3), Math.round((2 * (count - 1)) / 3), count - 1];
  }

  function renderKpis(m) {
    const ppo = m.test.ppo;
    const rnd = m.test.random;
    const training = m.training;

    $("kpiTest3d").textContent = `${ppo.successes} / ${ppo.episodes}`;
    const ci = ppo.success_probability_95ci
      ? ` · 95% range ${formatPercent(ppo.success_probability_95ci[0])}–${formatPercent(ppo.success_probability_95ci[1])}`
      : "";
    $("kpiTestNote3d").textContent = `${formatPercent(ppo.success_rate)} success on unseen drops${ci} · random ${rnd.successes}/${rnd.episodes}`;

    $("kpiScore3d").textContent = Number(ppo.mean_score || 0).toFixed(1);
    $("kpiScoreNote3d").textContent = "out of 100 · gentle, low-fuel 3D landings score higher";

    $("kpiSteps3d").textContent = formatInt(training.timesteps);
    $("kpiStepsNote3d").textContent = `PPO · ${formatInt(training.n_envs)} parallel MuJoCo worlds · ${formatInt(training.n_steps)} steps per rollout`;

    $("kpiParams3d").textContent = formatInt(m.model.parameters);
    $("kpiParamsNote3d").textContent = `${m.model.architecture.join(" → ")} actor · ${m.model.activation} · trained in ${Math.round(training.train_seconds / 60)} min ${Math.round(training.train_seconds % 60)} s`;
  }

  function renderSuccessChart3d(m) {
    const history = m.dev.history || [];
    if (!history.length) return;
    const W = 640;
    const H = 252;
    const padL = 46;
    const padR = 26;
    const padT = 26;
    const padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const stepX = plotW / Math.max(history.length - 1, 1);
    const xAt = (i) => padL + i * stepX;
    const yAt = (fraction) => padT + (1 - fraction) * plotH;

    let grid = "";
    for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
      const y = yAt(tick);
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,178,255,${tick === 0 ? "0.22" : "0.08"})" stroke-width="1" ${tick === 0 ? "" : 'stroke-dasharray="3 5"'} />`;
      grid += `<text x="${padL - 10}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="chart-tick">${Math.round(tick * 100)}%</text>`;
    }

    const points = history.map((r, i) => [xAt(i), yAt(r.dev_success_rate)]);
    const line = points.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
    const area = `${line} L ${points[points.length - 1][0].toFixed(1)} ${yAt(0).toFixed(1)} L ${points[0][0].toFixed(1)} ${yAt(0).toFixed(1)} Z`;

    const labelIdx = new Set(tickIndices(history.length));
    let dots = "";
    let valueLabels = "";
    let xLabels = "";
    points.forEach((p, i) => {
      const rate = history[i].dev_success_rate;
      const dotR = i === points.length - 1 ? 5.4 : 4.2;
      dots += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${dotR}" fill="#07101f" stroke="#68f0c2" stroke-width="2.6" />`;
      if (labelIdx.has(i)) {
        valueLabels += `<text x="${p[0].toFixed(1)}" y="${(p[1] - 12).toFixed(1)}" text-anchor="middle" class="chart-value">${formatPercent(rate)}</text>`;
        xLabels += `<text x="${p[0].toFixed(1)}" y="${(yAt(0) + 21).toFixed(1)}" text-anchor="middle" class="chart-label">t ${formatSteps(history[i].timesteps)}</text>`;
      }
    });

    $("successChart3d").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="presentation" focusable="false">
        <defs>
          <linearGradient id="successArea3d" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#68f0c2" stop-opacity="0.3" />
            <stop offset="100%" stop-color="#68f0c2" stop-opacity="0" />
          </linearGradient>
        </defs>
        ${grid}
        <path d="${area}" fill="url(#successArea3d)" />
        <path d="${line}" fill="none" stroke="#68f0c2" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
        ${dots}
        ${valueLabels}
        ${xLabels}
      </svg>`;
  }

  function renderRewardChart3d(m) {
    const history = m.dev.history || [];
    if (!history.length) return;
    const W = 380;
    const H = 252;
    const padL = 44;
    const padR = 12;
    const padT = 24;
    const padB = 40;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const bottom = padT + plotH;
    const values = history.map((r) => Number(r.mean_reward || 0));
    const minValue = Math.min(...values);
    const maxValue = Math.max(...values);
    const pad = Math.max(20, (maxValue - minValue) * 0.14);
    const low = Math.floor((minValue - pad) / 100) * 100;
    const high = Math.ceil((maxValue + pad) / 100) * 100;
    const span = Math.max(high - low, 1);
    const stepX = plotW / Math.max(history.length - 1, 1);
    const xAt = (i) => padL + i * stepX;
    const yAt = (value) => padT + (1 - (value - low) / span) * plotH;

    let grid = "";
    for (let i = 0; i <= 4; i += 1) {
      const value = low + (span * i) / 4;
      const y = yAt(value);
      const isZero = Math.abs(value) < 1e-6;
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,178,255,${isZero ? "0.22" : "0.08"})" stroke-width="1" ${isZero ? "" : 'stroke-dasharray="3 5"'} />`;
      grid += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="chart-tick">${Math.round(value)}</text>`;
    }

    const points = history.map((r, i) => [xAt(i), yAt(Number(r.mean_reward || 0))]);
    const line = points.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
    const labelIdx = new Set(tickIndices(history.length));
    let dots = "";
    let xLabels = "";
    points.forEach((p, i) => {
      dots += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.6" fill="#07101f" stroke="#ff9452" stroke-width="2.2" />`;
      if (labelIdx.has(i)) {
        xLabels += `<text x="${p[0].toFixed(1)}" y="${(bottom + 21).toFixed(1)}" text-anchor="middle" class="chart-label">t ${formatSteps(history[i].timesteps)}</text>`;
      }
    });

    $("rewardChart3d").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="presentation" focusable="false">
        ${grid}
        <path d="${line}" fill="none" stroke="#ff9452" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />
        ${dots}
        ${xLabels}
      </svg>`;
  }

  function renderTable3d(m) {
    const t = m.test;
    $("testTitle3d").textContent = `Held-out test: ${formatInt(t.episodes)} drops, seeds ${formatInt(t.seed_start)}–${formatInt(t.seed_end)}`;
    const rows = [
      { key: "ppo", name: "PPO pilot", tag: "trained in MuJoCo", result: t.ppo, highlight: true },
      { key: "random", name: "Random pilot", tag: "untrained", result: t.random, highlight: false },
    ];
    const body = $("resultsBody3d");
    body.replaceChildren();
    rows.forEach((row) => {
      const r = row.result;
      const tr = document.createElement("tr");
      if (row.highlight) tr.className = "is-ai";

      const nameCell = document.createElement("td");
      nameCell.textContent = row.name;
      const tag = document.createElement("span");
      tag.className = "row-tag";
      tag.textContent = row.tag;
      nameCell.appendChild(tag);

      const landed = document.createElement("td");
      landed.textContent = `${r.successes} / ${r.episodes}`;

      const success = document.createElement("td");
      success.textContent = formatPercent(r.success_rate);
      if (r.success_rate >= 0.99) success.className = "cell-strong";
      if (r.success_rate === 0) success.className = "cell-fail";

      const score = document.createElement("td");
      score.textContent = typeof r.mean_score === "number" ? r.mean_score.toFixed(1) : "—";

      const fuel = document.createElement("td");
      fuel.textContent = typeof r.mean_fuel_percent === "number" ? `${r.mean_fuel_percent.toFixed(1)}%` : "—";

      const touchdown = document.createElement("td");
      touchdown.textContent = typeof r.worst_touchdown_vz === "number" ? `${r.worst_touchdown_vz.toFixed(2)} m/s` : "—";

      tr.append(nameCell, landed, success, score, fuel, touchdown);
      body.appendChild(tr);
    });

    const describe = (reasons) => Object.entries(reasons || {})
      .map(([reason, count]) => `${REASONS[reason] || reason} ×${count}`)
      .join(" · ") || "—";
    $("tableFoot3d").textContent =
      "Landing score rewards a gentle, upright touchdown near the pad with low fuel use. "
      + `PPO outcomes: ${describe(t.ppo.failure_reasons)}. Random outcomes: ${describe(t.random.failure_reasons)}.`;
  }

  function renderMetrics() {
    const m = app.metrics;
    if (!m || !m.test || !m.dev || !m.training) return;
    try {
      renderKpis(m);
      renderSuccessChart3d(m);
      renderRewardChart3d(m);
      renderTable3d(m);
    } catch (error) {
      $("resultsBody3d").innerHTML = '<tr><td colspan="6">Results could not be drawn.</td></tr>';
    }
  }

  async function loadMetrics() {
    try {
      const response = await fetch("/api/3d/metrics");
      if (!response.ok) throw new Error("metrics request failed");
      app.metrics = await response.json();
      renderMetrics();
    } catch (error) {
      ["kpiTest3d", "kpiScore3d", "kpiSteps3d", "kpiParams3d"].forEach((id) => {
        $(id).textContent = "—";
      });
      $("resultsBody3d").innerHTML = '<tr><td colspan="6">Results could not load. Check that the Python server is running.</td></tr>';
    }
  }

  /* ========================================================================
     Controlled-clock mode for automated UI checks (?test=1)
     ======================================================================== */

  let testNow = null;
  const testQueue = [];

  function testSnapshot() {
    const toast = ui.toast;
    const text = (selector) => {
      const node = toast.querySelector(selector);
      return node ? node.textContent : "";
    };
    return {
      url: window.location.href,
      status: ui.statusChip.textContent,
      statusClass: ui.statusChip.className,
      alt: ui.altValue.textContent,
      vs: ui.vsValue.textContent,
      hs: ui.hsValue.textContent,
      tilt: ui.tiltValue.textContent,
      time: ui.timeValue.textContent,
      fuel: ui.fuelValue.textContent,
      engines: Object.keys(ui.engines).map((key) => ui.engines[key][1].textContent),
      toastHidden: toast.hidden,
      toastTitle: text(".toast-title"),
      toastText: text(".toast-text"),
      toastKicker: text(".toast-kicker"),
      pilot: app.pilot,
      seed: app.seed,
      pos: app.pos,
      finished: app.finished,
      playing: app.playing,
      hasEpisode: Boolean(app.episode),
      episodeSuccess: app.episode ? app.episode.summary.success : null,
      activePilot: document.querySelector(".pilot-btn.is-active")?.dataset.pilot || null,
      activeSpeed: document.querySelector(".speed-btn.is-active")?.dataset.speed || null,
    };
  }

  function enableTestMode() {
    window.requestAnimationFrame = (callback) => {
      testQueue.push(callback);
      return testQueue.length;
    };
    window.__tri3dTest = {
      pump(frames = 1, dtMs = 16.667) {
        if (testNow === null) testNow = performance.now();
        for (let i = 0; i < frames; i += 1) {
          testNow += dtMs;
          const callbacks = testQueue.splice(0, testQueue.length);
          for (const callback of callbacks) callback(testNow);
        }
        return testSnapshot();
      },
      snapshot: testSnapshot,
      resetClock() {
        testNow = null;
        return true;
      },
    };
  }

  /* ========================================================================
     Wiring
     ======================================================================== */

  function readUrlState() {
    const params = new URLSearchParams(window.location.search);
    const pilot = params.get("pilot");
    if (pilot && PILOTS[pilot]) app.pilot = pilot;
    const speed = Number(params.get("speed"));
    if ([1, 2, 4].includes(speed)) app.speed = speed;
    const seed = params.get("seed");
    if (seed !== null && /^\d+$/.test(seed)) app.seed = Number(seed) % 1_000_000_000;
    if (app.seed === null) app.seed = randomSeed();
  }

  function bindControls() {
    document.querySelectorAll(".pilot-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectPilot(btn.dataset.pilot));
    });
    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => setSpeed(Number(btn.dataset.speed)));
    });
    $("replayBtn3d").addEventListener("click", replayEpisode);
    $("newDropBtn3d").addEventListener("click", newDrop);

    canvas.addEventListener("pointerdown", (event) => {
      app.dragging = true;
      app.lastX = event.clientX;
      app.lastY = event.clientY;
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(event.pointerId); } catch (error) { /* ignore */ }
      }
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!app.dragging) return;
      app.az -= (event.clientX - app.lastX) * 0.008;
      app.el = clamp(app.el + (event.clientY - app.lastY) * 0.006, 0.12, 1.15);
      app.lastX = event.clientX;
      app.lastY = event.clientY;
    });
    const stopDrag = () => { app.dragging = false; };
    canvas.addEventListener("pointerup", stopDrag);
    canvas.addEventListener("pointercancel", stopDrag);
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      app.dist = clamp(app.dist + event.deltaY * 0.022, 22, 58);
    }, { passive: false });
  }

  function init() {
    readUrlState();
    updateControls();
    bindControls();
    resizeCanvas();
    if ("ResizeObserver" in window) {
      new ResizeObserver(resizeCanvas).observe(canvas.parentElement);
    } else {
      window.addEventListener("resize", resizeCanvas);
    }
    loadMetrics();
    if (TEST_MODE) enableTestMode();
    window.requestAnimationFrame(tick);
    runEpisode();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
