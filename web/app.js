/* ==========================================================================
   TriThrust dashboard: live episode playback + results rendering
   ========================================================================== */
(() => {
  "use strict";

  const DT = 0.05;
  const TAU = Math.PI * 2;
  const WORLD = { xMin: -66, xMax: 66, yMax: 220 };
  const PILOTS = {
    ai: { label: "Neural pilot", color: "#68f0c2", trail: "rgba(104, 240, 194, 0.38)" },
    expert: { label: "Teacher controller", color: "#7fb3ff", trail: "rgba(127, 179, 255, 0.38)" },
    random: { label: "Random pilot", color: "#ff9452", trail: "rgba(255, 148, 82, 0.34)" },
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
    pilot: "ai",
    speed: 2,
    seed: null,
    pos: 0,
    playing: false,
    finished: false,
    effect: null,
    lastTs: 0,
    requestId: 0,
  };

  // ?test=1 lets automated UI checks step the playback clock by hand.
  // Normal visitors never use this mode.
  const TEST_MODE = new URLSearchParams(window.location.search).has("test");

  const $ = (id) => document.getElementById(id);
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const easeOut = (t) => 1 - Math.pow(1 - clamp(t, 0, 1), 3);
  const fract = (value) => value - Math.floor(value);
  const rand = (i, salt) => fract(Math.sin((i + 1) * 127.1 + salt * 311.7) * 43758.5453);

  /* ========================================================================
     Canvas setup and scene geometry
     ======================================================================== */

  const canvas = $("sky");
  const ctx = canvas.getContext("2d");
  let view = { w: 0, h: 0, dpr: 1 };

  const stars = [];
  (() => {
    let state = 20261223;
    const next = () => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 4294967296;
    };
    for (let i = 0; i < 125; i += 1) {
      stars.push({
        x: next(),
        y: next() * 0.9,
        r: 0.35 + next() * 1.15,
        base: 0.28 + next() * 0.6,
        phase: next() * TAU,
        speed: 0.0007 + next() * 0.0018,
      });
    }
  })();

  function sceneGeom() {
    const w = Math.max(view.w, 1);
    const h = Math.max(view.h, 1);
    const bottom = Math.max(44, h * 0.088);
    const groundY = h - bottom;
    const top = 16;
    const sx = (w - 28) / (WORLD.xMax - WORLD.xMin);
    const sy = (groundY - top - 2) / WORLD.yMax;
    return { w, h, groundY, bottom, top, sx, sy, cx: w / 2 };
  }

  function worldToPx(x, y, g) {
    return {
      x: g.cx + x * g.sx,
      y: g.groundY - clamp(y, 0, WORLD.yMax + 20) * g.sy,
    };
  }

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    view = { w, h, dpr };
  }

  /* ========================================================================
     Drawing helpers
     ======================================================================== */

  function drawSpace(now, g) {
    const { w, h, groundY } = g;

    const sky = ctx.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, "#030711");
    sky.addColorStop(0.48, "#071327");
    sky.addColorStop(1, "#0c1d38");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    // Soft colour clouds in the distance.
    const nebula = ctx.createRadialGradient(w * 0.22, h * 0.34, 0, w * 0.22, h * 0.34, w * 0.42);
    nebula.addColorStop(0, "rgba(64, 104, 220, 0.11)");
    nebula.addColorStop(1, "rgba(64, 104, 220, 0)");
    ctx.fillStyle = nebula;
    ctx.fillRect(0, 0, w, groundY);

    // Stars.
    for (const star of stars) {
      const alpha = clamp(star.base + 0.22 * Math.sin(now * star.speed + star.phase), 0.08, 1);
      ctx.fillStyle = `rgba(210, 228, 255, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(star.x * w, star.y * groundY, star.r, 0, TAU);
      ctx.fill();
    }

    // Earth hanging in the sky.
    const ex = w * 0.875;
    const ey = h * 0.045;
    const er = Math.max(118, h * 0.35);
    ctx.save();
    const glow = ctx.createRadialGradient(ex, ey, er * 0.82, ex, ey, er * 1.48);
    glow.addColorStop(0, "rgba(74, 150, 255, 0.22)");
    glow.addColorStop(1, "rgba(74, 150, 255, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(ex, ey, er * 1.48, 0, TAU);
    ctx.fill();

    ctx.beginPath();
    ctx.arc(ex, ey, er, 0, TAU);
    ctx.clip();

    const ocean = ctx.createRadialGradient(ex - er * 0.36, ey - er * 0.28, er * 0.08, ex, ey, er * 1.06);
    ocean.addColorStop(0, "#70ccff");
    ocean.addColorStop(0.38, "#2e86ea");
    ocean.addColorStop(0.76, "#124296");
    ocean.addColorStop(1, "#071d49");
    ctx.fillStyle = ocean;
    ctx.fillRect(ex - er, ey - er, er * 2, er * 2);

    ctx.save();
    ctx.translate(ex, ey);
    ctx.rotate(-0.5);
    ctx.fillStyle = "rgba(94, 204, 158, 0.36)";
    const lands = [
      [-0.38, -0.22, 0.34, 0.17],
      [0.08, 0.24, 0.3, 0.15],
      [0.38, -0.34, 0.2, 0.1],
      [-0.14, 0.5, 0.22, 0.09],
      [-0.65, 0.22, 0.16, 0.1],
      [0.5, 0.1, 0.12, 0.08],
    ];
    for (const [lx, ly, lrx, lry] of lands) {
      ctx.beginPath();
      ctx.ellipse(lx * er, ly * er, lrx * er, lry * er, 0.2, 0, TAU);
      ctx.fill();
    }
    ctx.fillStyle = "rgba(244, 251, 255, 0.22)";
    const clouds = [
      [-0.25, 0.02, 0.3, 0.045],
      [0.18, -0.12, 0.26, 0.04],
      [0.05, 0.4, 0.23, 0.04],
      [-0.52, -0.35, 0.17, 0.03],
      [0.48, 0.28, 0.18, 0.03],
    ];
    for (const [cx, cy, crx, cry] of clouds) {
      ctx.beginPath();
      ctx.ellipse(cx * er, cy * er, crx * er, cry * er, 0, 0, TAU);
      ctx.fill();
    }
    ctx.restore();

    const shade = ctx.createRadialGradient(ex - er * 0.46, ey - er * 0.42, er * 0.18, ex, ey, er * 1.14);
    shade.addColorStop(0, "rgba(255, 255, 255, 0.13)");
    shade.addColorStop(0.55, "rgba(0, 0, 0, 0)");
    shade.addColorStop(1, "rgba(0, 5, 20, 0.76)");
    ctx.fillStyle = shade;
    ctx.fillRect(ex - er, ey - er, er * 2, er * 2);
    ctx.restore();

    // Faint altitude guides.
    ctx.save();
    ctx.font = '10px "Cascadia Code", "SFMono-Regular", Consolas, monospace';
    ctx.fillStyle = "rgba(170, 200, 240, 0.25)";
    ctx.strokeStyle = "rgba(170, 200, 240, 0.07)";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 6]);
    for (const altitude of [50, 100, 150, 200]) {
      const y = g.groundY - altitude * g.sy;
      ctx.beginPath();
      ctx.moveTo(38, y);
      ctx.lineTo(w - 14, y);
      ctx.stroke();
      ctx.fillText(`${altitude} m`, 10, y + 3);
    }
    ctx.restore();
  }

  function drawGround(now, g) {
    const { w, h, groundY, cx, sx } = g;

    // Low ridge behind the horizon.
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(0, groundY + 1);
    for (let i = 0; i <= 28; i += 1) {
      const x = (w * i) / 28;
      const bump = Math.sin(i * 1.7 + 0.4) * 3.5 + Math.sin(i * 0.53 + 1.3) * 4.5;
      ctx.lineTo(x, groundY - 4 - Math.max(0, bump));
    }
    ctx.lineTo(w, groundY + 1);
    ctx.closePath();
    ctx.fillStyle = "rgba(23, 37, 62, 0.9)";
    ctx.fill();
    ctx.restore();

    const ground = ctx.createLinearGradient(0, groundY, 0, h);
    ground.addColorStop(0, "#1c2a44");
    ground.addColorStop(0.35, "#121d31");
    ground.addColorStop(1, "#070b15");
    ctx.fillStyle = ground;
    ctx.fillRect(0, groundY, w, h - groundY);

    ctx.strokeStyle = "rgba(170, 205, 255, 0.3)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, groundY + 0.5);
    ctx.lineTo(w, groundY + 0.5);
    ctx.stroke();

    // Craters.
    const depth = h - groundY;
    const craters = [
      [0.07, 0.58, 0.033],
      [0.2, 0.86, 0.022],
      [0.32, 0.48, 0.026],
      [0.74, 0.62, 0.05],
      [0.88, 0.36, 0.024],
      [0.95, 0.86, 0.03],
    ];
    ctx.save();
    for (const [fx, fy, frx] of craters) {
      const rx = w * frx;
      const ry = Math.max(3, rx * 0.28);
      const px = fx * w;
      const py = groundY + fy * depth;
      ctx.fillStyle = "rgba(2, 7, 16, 0.34)";
      ctx.beginPath();
      ctx.ellipse(px, py, rx, ry, 0, 0, TAU);
      ctx.fill();
      ctx.strokeStyle = "rgba(170, 205, 255, 0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.ellipse(px, py - 0.5, rx, ry, 0, Math.PI, TAU);
      ctx.stroke();
    }
    ctx.restore();

    // Landing pad.
    const half = 12 * sx;
    const limit = 10.5 * sx;
    const deckH = 9;

    const padGlow = ctx.createRadialGradient(cx, groundY, 0, cx, groundY, Math.max(half * 2, 70));
    padGlow.addColorStop(0, "rgba(104, 240, 194, 0.15)");
    padGlow.addColorStop(1, "rgba(104, 240, 194, 0)");
    ctx.fillStyle = padGlow;
    ctx.fillRect(cx - half * 2, groundY - 95, half * 4, 135);

    ctx.strokeStyle = "rgba(120, 142, 174, 0.38)";
    ctx.lineWidth = 2.5;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(cx + side * half * 0.64, groundY + deckH);
      ctx.lineTo(cx + side * half * 0.64, groundY + deckH + 10);
      ctx.stroke();
    }

    const deck = ctx.createLinearGradient(cx - half, 0, cx + half, 0);
    deck.addColorStop(0, "#dfe9f7");
    deck.addColorStop(0.22, "#a8bad1");
    deck.addColorStop(0.5, "#617590");
    deck.addColorStop(0.78, "#a6b8d0");
    deck.addColorStop(1, "#e4edf9");
    ctx.beginPath();
    ctx.moveTo(cx - half, groundY);
    ctx.lineTo(cx + half, groundY);
    ctx.lineTo(cx + half * 0.93, groundY + deckH);
    ctx.lineTo(cx - half * 0.93, groundY + deckH);
    ctx.closePath();
    ctx.fillStyle = deck;
    ctx.fill();
    ctx.strokeStyle = "rgba(4, 10, 20, 0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.65)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - half * 0.96, groundY + 1.2);
    ctx.lineTo(cx + half * 0.96, groundY + 1.2);
    ctx.stroke();

    const zone = ctx.createLinearGradient(cx - limit, 0, cx + limit, 0);
    zone.addColorStop(0, "rgba(104, 240, 194, 0)");
    zone.addColorStop(0.18, "rgba(104, 240, 194, 0.85)");
    zone.addColorStop(0.82, "rgba(104, 240, 194, 0.85)");
    zone.addColorStop(1, "rgba(104, 240, 194, 0)");
    ctx.strokeStyle = zone;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - limit, groundY + 0.8);
    ctx.lineTo(cx + limit, groundY + 0.8);
    ctx.stroke();

    // Edge beacons.
    const pulse = 0.72 + 0.28 * Math.sin(now * 0.0045);
    ctx.save();
    for (const side of [-1, 1]) {
      ctx.fillStyle = `rgba(104, 240, 194, ${(0.6 + 0.4 * pulse).toFixed(3)})`;
      ctx.shadowColor = "rgba(104, 240, 194, 0.95)";
      ctx.shadowBlur = 8 + 5 * pulse;
      ctx.beginPath();
      ctx.arc(cx + side * limit, groundY - 0.5, 2.2, 0, TAU);
      ctx.fill();
    }
    ctx.restore();

    // Small deck lights.
    for (let i = 0; i < 7; i += 1) {
      const lx = cx + ((i - 3) / 4) * half;
      const on = 0.5 + 0.5 * Math.sin(now * 0.003 + i * 1.3);
      ctx.fillStyle = i % 2 === 0
        ? `rgba(255, 170, 105, ${(0.45 + 0.45 * on).toFixed(3)})`
        : `rgba(210, 235, 255, ${(0.3 + 0.35 * on).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(lx, groundY + 5.6, 1.35, 0, TAU);
      ctx.fill();
    }

    ctx.save();
    ctx.font = `600 ${Math.max(8.5, Math.min(10, w * 0.011))}px "Cascadia Code", "SFMono-Regular", Consolas, monospace`;
    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(170, 195, 230, 0.5)";
    ctx.fillText("L A N D I N G   P A D", cx, groundY + deckH + 23);
    ctx.restore();
  }

  function drawTrail(g, meta) {
    const ep = app.episode;
    if (!ep) return;
    const count = ep.actions.length;
    const cursor = app.finished ? count : Math.min(app.pos, count);
    if (cursor <= 0.02) return;

    ctx.save();
    ctx.beginPath();
    const first = worldToPx(ep.states[0][0], ep.states[0][1], g);
    ctx.moveTo(first.x, first.y);
    const whole = Math.floor(cursor);
    for (let i = 1; i <= whole; i += 1) {
      const p = worldToPx(ep.states[i][0], ep.states[i][1], g);
      ctx.lineTo(p.x, p.y);
    }
    const frac = cursor - whole;
    if (frac > 0.001 && whole < count) {
      const a = ep.states[whole];
      const b = ep.states[whole + 1];
      const x = a[0] + (b[0] - a[0]) * frac;
      const y = a[1] + (b[1] - a[1]) * frac;
      const p = worldToPx(x, y, g);
      ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = meta.trail;
    ctx.lineWidth = 1.6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.setLineDash([2, 5]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Start marker.
    ctx.strokeStyle = meta.trail;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(first.x, first.y, 3.5, 0, TAU);
    ctx.stroke();
    ctx.restore();
  }

  function drawFlame(x, y, throttle, widthScale, maxLen, now, phase) {
    if (throttle < 0.012) return;
    const flicker = 0.9
      + 0.11 * Math.sin(now * 0.022 + phase * 5.3)
      + 0.055 * Math.sin(now * 0.051 + phase * 2.1);
    const len = (10 + maxLen * Math.pow(throttle, 0.75)) * flicker;
    const w = (5.2 + 3.4 * Math.sqrt(throttle)) * widthScale;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    const glowR = (14 + 14 * throttle) * widthScale;
    const glow = ctx.createRadialGradient(x, y + 3, 0, x, y + 3, glowR);
    glow.addColorStop(0, `rgba(255, 205, 130, ${(0.42 * throttle + 0.1).toFixed(3)})`);
    glow.addColorStop(1, "rgba(255, 120, 50, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(x, y + 3, glowR, 0, TAU);
    ctx.fill();

    const outer = ctx.createLinearGradient(x, y, x, y + len);
    outer.addColorStop(0, "rgba(255, 246, 220, 0.95)");
    outer.addColorStop(0.22, "rgba(255, 190, 95, 0.9)");
    outer.addColorStop(0.58, "rgba(255, 116, 52, 0.62)");
    outer.addColorStop(1, "rgba(255, 80, 30, 0)");
    ctx.fillStyle = outer;
    ctx.beginPath();
    ctx.moveTo(x - w, y);
    ctx.quadraticCurveTo(x - w * 0.95, y + len * 0.45, x, y + len);
    ctx.quadraticCurveTo(x + w * 0.95, y + len * 0.45, x + w, y);
    ctx.closePath();
    ctx.fill();

    const innerLen = len * 0.52;
    const innerW = w * 0.42;
    const inner = ctx.createLinearGradient(x, y, x, y + innerLen);
    inner.addColorStop(0, "rgba(255, 255, 245, 0.95)");
    inner.addColorStop(0.6, "rgba(255, 235, 180, 0.65)");
    inner.addColorStop(1, "rgba(255, 220, 150, 0)");
    ctx.fillStyle = inner;
    ctx.beginPath();
    ctx.moveTo(x - innerW, y);
    ctx.quadraticCurveTo(x - innerW * 0.8, y + innerLen * 0.5, x, y + innerLen);
    ctx.quadraticCurveTo(x + innerW * 0.8, y + innerLen * 0.5, x + innerW, y);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawBell(cx, topY, halfTop, halfBottom, height) {
    const bottomY = topY + height;
    const fill = ctx.createLinearGradient(0, topY, 0, bottomY);
    fill.addColorStop(0, "#7a8da7");
    fill.addColorStop(0.55, "#33435b");
    fill.addColorStop(1, "#131d2e");
    ctx.beginPath();
    ctx.moveTo(cx - halfTop, topY);
    ctx.lineTo(cx - halfBottom, bottomY);
    ctx.lineTo(cx + halfBottom, bottomY);
    ctx.lineTo(cx + halfTop, topY);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = "rgba(2, 7, 16, 0.65)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.26)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - halfBottom + 0.8, bottomY - 1.2);
    ctx.lineTo(cx + halfBottom - 0.8, bottomY - 1.2);
    ctx.stroke();
  }

  function drawRocket(px, py, angle, u, enginesOn, meta, now) {
    const rs = clamp(view.w / 820, 0.66, 1.0);
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(angle);
    ctx.scale(rs, rs);

    // Flames first, behind the engines.
    if (enginesOn) {
      drawFlame(0, 4, u[0], 1.0, 62, now, 0);
      drawFlame(-13.2, 3, u[1], 0.68, 40, now, 1.7);
      drawFlame(13.2, 3, u[2], 0.68, 40, now, 3.4);
    }

    // Engine bells.
    drawBell(0, -7, 5.4, 7.0, 10);
    drawBell(-13.2, -5.2, 3.2, 4.3, 7.2);
    drawBell(13.2, -5.2, 3.2, 4.3, 7.2);

    // Side engine pods.
    const podFill = ctx.createLinearGradient(10.5, 0, 18.5, 0);
    podFill.addColorStop(0, "#f2f7ff");
    podFill.addColorStop(0.45, "#b3c4da");
    podFill.addColorStop(1, "#5c708c");
    for (const side of [-1, 1]) {
      const x = side === -1 ? -18.2 : 10.8;
      ctx.beginPath();
      ctx.roundRect(x, -19, 7.4, 15.5, 3);
      ctx.fillStyle = podFill;
      ctx.fill();
      ctx.strokeStyle = "rgba(3, 9, 20, 0.55)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = "#ff9452";
      ctx.fillRect(side === -1 ? x + 1.2 : x + 0.4, -11.5, 5.8, 2.6);
    }

    // Main body.
    const body = ctx.createLinearGradient(-12, 0, 12, 0);
    body.addColorStop(0, "#ffffff");
    body.addColorStop(0.28, "#e9f1fb");
    body.addColorStop(0.64, "#b9c9dd");
    body.addColorStop(1, "#7f93ad");
    ctx.beginPath();
    ctx.roundRect(-12, -56, 24, 48, [5, 5, 3, 3]);
    ctx.fillStyle = body;
    ctx.fill();
    ctx.strokeStyle = "rgba(4, 10, 22, 0.55)";
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Nose cone.
    const nose = ctx.createLinearGradient(-12, 0, 12, 0);
    nose.addColorStop(0, "#ffd7ad");
    nose.addColorStop(0.3, "#ff9b5c");
    nose.addColorStop(0.7, "#e36e2f");
    nose.addColorStop(1, "#a94518");
    ctx.beginPath();
    ctx.moveTo(-12, -55.5);
    ctx.bezierCurveTo(-11.5, -67, -5, -79, 0, -87);
    ctx.bezierCurveTo(5, -79, 11.5, -67, 12, -55.5);
    ctx.closePath();
    ctx.fillStyle = nose;
    ctx.fill();
    ctx.strokeStyle = "rgba(4, 10, 22, 0.5)";
    ctx.lineWidth = 1.1;
    ctx.stroke();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(-7.8, -58);
    ctx.quadraticCurveTo(-6.8, -69, -1.2, -80);
    ctx.stroke();

    ctx.strokeStyle = "rgba(5, 12, 24, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-12, -55.5);
    ctx.lineTo(12, -55.5);
    ctx.stroke();

    // Porthole.
    const glass = ctx.createRadialGradient(-2.2, -44.2, 0.5, 0, -42, 7);
    glass.addColorStop(0, "#b6efff");
    glass.addColorStop(0.45, "#2e6db5");
    glass.addColorStop(1, "#071b3c");
    ctx.beginPath();
    ctx.arc(0, -42, 6.2, 0, TAU);
    ctx.fillStyle = glass;
    ctx.fill();
    ctx.strokeStyle = "#5d7593";
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(0, -42, 4.2, -2.55, -1.15);
    ctx.stroke();

    // Orange band and panel seams.
    ctx.fillStyle = "#ff9452";
    ctx.fillRect(-12, -25.5, 24, 4.4);
    ctx.strokeStyle = "rgba(5, 12, 24, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-11.5, -26);
    ctx.lineTo(11.5, -26);
    ctx.moveTo(-11.5, -17.5);
    ctx.lineTo(11.5, -17.5);
    ctx.stroke();

    // Small highlight along the body.
    ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(-7.5, -52);
    ctx.lineTo(-7.5, -30);
    ctx.stroke();

    ctx.restore();
  }

  function drawSuccessEffect(effect, now, g) {
    const t = (now - effect.start) / 1000;
    if (t > 2.4) return;
    const base = worldToPx(effect.x, 0, g);
    const cx = base.x;
    const cy = g.groundY;
    const fade = Math.max(0, 1 - t / 2.2);

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (let k = 0; k < 2; k += 1) {
      const tt = Math.max(0, t - k * 0.14);
      const radius = 14 + tt * 74;
      const alpha = Math.max(0, 1 - tt / 1.15) * 0.42;
      if (alpha <= 0) continue;
      ctx.strokeStyle = `rgba(104, 240, 194, ${alpha.toFixed(3)})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(cx, cy - 1, radius, radius * 0.27, 0, 0, TAU);
      ctx.stroke();
    }
    const glow = ctx.createRadialGradient(cx, cy - 5, 0, cx, cy - 5, 85 + 35 * t);
    glow.addColorStop(0, `rgba(140, 255, 220, ${(0.24 * fade).toFixed(3)})`);
    glow.addColorStop(1, "rgba(104, 240, 194, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy - 5, 90, 0, TAU);
    ctx.fill();
    ctx.restore();

    ctx.save();
    for (let i = 0; i < 16; i += 1) {
      const dir = i % 2 === 0 ? 1 : -1;
      const speed = 22 + 58 * rand(i, 11);
      const px = cx + dir * (10 + speed * t + 18 * t * t);
      const lift = (10 + 30 * rand(i, 23)) * Math.sin(Math.min(1, t * 1.3) * Math.PI * 0.5)
        * Math.max(0.2, 1 - t * 0.35);
      const py = cy - 2 - lift;
      const radius = (5 + 9 * rand(i, 37)) * (0.7 + t * 0.8);
      const life = 1.2 + 0.5 * rand(i, 41);
      const alpha = Math.max(0, 1 - t / life) * 0.16;
      if (alpha <= 0) continue;
      ctx.fillStyle = `rgba(198, 212, 232, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(px, py, radius * 1.6, radius, 0, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawCrashEffect(effect, now, g) {
    const t = (now - effect.start) / 1000;
    if (t > 2.2) return;
    const rs = clamp(view.w / 820, 0.66, 1.0);
    const base = worldToPx(effect.x, Math.max(effect.y, 1.2), g);
    const cx = base.x;
    const cy = g.groundY - Math.max(effect.y, 0) * g.sy - 18 * rs;

    // Scorch mark on the ground.
    if (effect.y <= 0.4) {
      const scorch = Math.max(0.14, 0.46 - t * 0.09);
      ctx.save();
      ctx.fillStyle = `rgba(0, 0, 0, ${scorch.toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(worldToPx(effect.x, 0, g).x, g.groundY + 2, 26 + 5 * Math.min(t, 1.5), 5.5, 0, 0, TAU);
      ctx.fill();
      ctx.restore();
    }

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    const flashAlpha = Math.max(0, 1 - t / 0.32);
    if (flashAlpha > 0) {
      const radius = 70 + 70 * easeOut(t / 0.32);
      const flash = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius);
      flash.addColorStop(0, `rgba(255, 250, 230, ${(0.95 * flashAlpha).toFixed(3)})`);
      flash.addColorStop(0.35, `rgba(255, 170, 85, ${(0.6 * flashAlpha).toFixed(3)})`);
      flash.addColorStop(1, "rgba(255, 90, 40, 0)");
      ctx.fillStyle = flash;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, TAU);
      ctx.fill();
    }

    if (t < 0.62) {
      const k = t / 0.62;
      ctx.strokeStyle = `rgba(255, 190, 120, ${(0.65 * (1 - k)).toFixed(3)})`;
      ctx.lineWidth = 2.2 * (1 - k) + 0.4;
      ctx.beginPath();
      ctx.arc(cx, cy, 12 + 150 * easeOut(k), 0, TAU);
      ctx.stroke();
    }

    if (t < 0.72) {
      const k = t / 0.72;
      for (let i = 0; i < 9; i += 1) {
        const angle = (i / 9) * TAU + rand(i, 5) * 0.7;
        const dist = (10 + 34 * rand(i, 9)) * easeOut(k);
        const bx = cx + Math.cos(angle) * dist;
        const by = cy + Math.sin(angle) * dist * 0.8 - 16 * k;
        const radius = (8 + 13 * rand(i, 13)) * (0.6 + 0.7 * Math.sin(Math.min(1, k * 1.2) * Math.PI));
        const alpha = (1 - k) * 0.5;
        const blob = ctx.createRadialGradient(bx, by, 0, bx, by, radius);
        blob.addColorStop(0, `rgba(255, 240, 200, ${alpha.toFixed(3)})`);
        blob.addColorStop(0.5, `rgba(255, 150, 70, ${(alpha * 0.8).toFixed(3)})`);
        blob.addColorStop(1, "rgba(255, 80, 30, 0)");
        ctx.fillStyle = blob;
        ctx.beginPath();
        ctx.arc(bx, by, radius, 0, TAU);
        ctx.fill();
      }
    }

    const sparkColors = ["255, 224, 150", "255, 160, 80", "255, 105, 55", "255, 245, 220"];
    for (let i = 0; i < 36; i += 1) {
      const angle = (i / 36) * TAU + rand(i, 71) * 0.9;
      const speed = 45 + 118 * rand(i, 91);
      const life = 0.5 + 0.65 * rand(i, 101);
      const alpha = clamp(1 - t / life, 0, 1);
      if (alpha <= 0) continue;
      const sx = cx + Math.cos(angle) * speed * t;
      const sy = cy + Math.sin(angle) * speed * t + 72 * t * t;
      const radius = (1.3 + 2.7 * rand(i, 111)) * (0.5 + 0.5 * alpha);
      ctx.fillStyle = `rgba(${sparkColors[i % sparkColors.length]}, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(sx, sy, radius, 0, TAU);
      ctx.fill();
    }
    ctx.restore();

    ctx.save();
    for (let i = 0; i < 11; i += 1) {
      const angle = (i / 11) * TAU + rand(i, 151) * 0.8;
      const dist = (14 + 42 * rand(i, 161)) * t;
      const sx = cx + Math.cos(angle) * dist;
      const sy = cy + Math.sin(angle) * dist * 0.7 - 22 * t;
      const radius = (10 + 16 * rand(i, 171)) * (0.6 + t * 0.55);
      const alpha = Math.max(0, 1 - t / 1.8) * 0.16;
      if (alpha <= 0) continue;
      ctx.fillStyle = `rgba(132, 148, 172, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(sx, sy, radius, radius * 0.8, 0, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawScene(now) {
    if (view.w < 2 || view.h < 2) return;
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.clearRect(0, 0, view.w, view.h);

    const g = sceneGeom();
    drawSpace(now, g);
    drawGround(now, g);

    const ep = app.episode;
    if (!ep) return;

    const meta = PILOTS[ep.pilot] || PILOTS.ai;
    drawTrail(g, meta);

    const count = ep.actions.length;
    let state;
    let action;
    if (app.finished) {
      state = ep.states[count];
      action = [0, 0, 0];
    } else {
      const pos = clamp(app.pos, 0, count);
      const i = Math.min(Math.floor(pos), Math.max(count - 1, 0));
      const frac = pos - i;
      const a = ep.states[i];
      const b = ep.states[i + 1];
      state = a.map((value, k) => value + (b[k] - value) * frac);
      action = ep.actions[i] || [0, 0, 0];
    }

    const pos = worldToPx(state[0], state[1], g);
    const failed = app.finished && !ep.summary.success;
    const rocketGone = failed && app.effect && now - app.effect.start > 95;

    if (!rocketGone) {
      drawRocket(pos.x, pos.y, state[4], action, !app.finished, meta, now);
    }

    if (app.effect) {
      if (app.effect.type === "success") drawSuccessEffect(app.effect, now, g);
      else drawCrashEffect(app.effect, now, g);
    }
  }

  /* ========================================================================
     Telemetry and result toast
     ======================================================================== */

  const ui = {
    statusChip: $("statusChip"),
    altValue: $("altValue"),
    vsValue: $("vsValue"),
    hsValue: $("hsValue"),
    tiltValue: $("tiltValue"),
    timeValue: $("timeValue"),
    fuelValue: $("fuelValue"),
    fuelFill: $("fuelFill"),
    fuelTrack: $("fuelTrack"),
    thrCentre: $("thrCentre"),
    thrCentreVal: $("thrCentreVal"),
    thrLeft: $("thrLeft"),
    thrLeftVal: $("thrLeftVal"),
    thrRight: $("thrRight"),
    thrRightVal: $("thrRightVal"),
    dropSeed: $("dropSeed"),
    toast: $("resultToast"),
    stageNote: $("stageNote"),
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

  function setEngine(name, value) {
    const fill = { centre: ui.thrCentre, left: ui.thrLeft, right: ui.thrRight }[name];
    const label = { centre: ui.thrCentreVal, left: ui.thrLeftVal, right: ui.thrRightVal }[name];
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
    setEngine("centre", 0);
    setEngine("left", 0);
    setEngine("right", 0);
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
      action = [0, 0, 0];
      elapsed = ep.summary.duration;
    } else {
      const pos = clamp(app.pos, 0, count);
      const i = Math.min(Math.floor(pos), Math.max(count - 1, 0));
      const frac = pos - i;
      const a = ep.states[i];
      const b = ep.states[i + 1];
      state = a.map((value, k) => value + (b[k] - value) * frac);
      action = ep.actions[i] || [0, 0, 0];
      elapsed = pos * DT;
    }

    ui.altValue.textContent = Math.max(0, state[1]).toFixed(1);
    ui.vsValue.textContent = `${formatSigned(state[3], 1)} m/s`;
    ui.hsValue.textContent = `${formatSigned(state[2], 1)} m/s`;
    ui.tiltValue.textContent = `${formatSigned((state[4] * 180) / Math.PI, 1)}°`;
    ui.timeValue.textContent = `${elapsed.toFixed(1)} s`;

    const fuelMax = ep.world.fuel_mass;
    const fuelPct = clamp((state[6] / fuelMax) * 100, 0, 100);
    ui.fuelValue.textContent = `${Math.round(fuelPct)}% · ${Math.round(state[6])} kg`;
    ui.fuelFill.style.width = `${fuelPct.toFixed(1)}%`;
    ui.fuelTrack.setAttribute("aria-valuenow", String(Math.round(fuelPct)));

    setEngine("centre", app.finished ? 0 : action[0]);
    setEngine("left", app.finished ? 0 : action[1]);
    setEngine("right", app.finished ? 0 : action[2]);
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
    const vy = Math.abs(result.touchdown_vy || 0).toFixed(1);
    const vx = Math.abs(result.touchdown_vx || 0).toFixed(1);
    const tilt = Math.abs(result.touchdown_angle_deg || 0).toFixed(1);
    const x = Math.abs(result.touchdown_x || 0).toFixed(1);
    switch (result.reason) {
      case "missed_pad":
        return `Touched down ${x} m from pad centre. The safe zone ends at 10.5 m.`;
      case "too_fast":
        return `Hit the surface at ${vy} m/s downward. The limit is 2.5 m/s.`;
      case "sideways_speed":
        return `Drifted sideways at ${vx} m/s on contact. The limit is 1.0 m/s.`;
      case "too_tilted":
        return `Touched down at ${tilt}° of tilt. The limit is 5.7°.`;
      case "fell_over":
        return "The rocket tilted past 69° and tumbled in flight.";
      case "out_of_bounds":
        return "The rocket left the landing zone.";
      case "timeout":
        return "The rocket did not reach the pad within 60 seconds.";
      default:
        return "The rocket could not complete a safe landing.";
    }
  }

  function showResultToast() {
    const ep = app.episode;
    if (!ep) return;
    const r = ep.summary;
    const seedLabel = `drop #${String(ep.seed).padStart(6, "0")}`;
    const kicker = `${ep.pilot_label} · ${seedLabel}`;
    if (r.success) {
      const text = `Score ${r.score.toFixed(1)}. Touchdown ${Math.abs(r.touchdown_vy || 0).toFixed(1)} m/s down, `
        + `${Math.abs(r.touchdown_vx || 0).toFixed(1)} m/s sideways, `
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
    if (pilot === "expert") {
      return "The hand-coded teacher controller is flying. It is not a learned model.";
    }
    if (pilot === "random") {
      return "The random pilot sends untrained throttle commands. It is the baseline.";
    }
    return "The neural pilot reads position, speed, tilt and spin, then sets thrust and lean. The mixer fires the side engines.";
  }

  function syncUrl() {
    const params = new URLSearchParams();
    if (app.pilot !== "ai") params.set("pilot", app.pilot);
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
      const response = await fetch("/api/episode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pilot: app.pilot, seed: app.seed }),
      });
      if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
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
      setStatus("fail", "Server offline");
      ui.stageNote.textContent = "The simulator did not answer. Start the app with \"python app.py\" and reload.";
      showToast(
        "fail",
        "Connection error",
        "The simulation could not load",
        "Check that the Python server is still running, then press Replay or New drop.",
      );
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
     Results section (real values from models/metrics.json)
     ======================================================================== */

  const formatPercent = (rate) => `${Math.round(rate * 1000) / 10}%`;
  const formatInt = (value) => Number(value).toLocaleString("en-US");

  function tickIndices(count) {
    if (count <= 5) return Array.from({ length: count }, (_, i) => i);
    return [0, Math.round((count - 1) / 3), Math.round((2 * (count - 1)) / 3), count - 1];
  }

  function renderKpis(m) {
    const ai = m.test.ai;
    const expert = m.test.expert;
    const training = m.training;

    $("kpiTest").textContent = `${ai.successes} / ${ai.episodes}`;
    $("kpiTestNote").textContent = `${formatPercent(ai.success_rate)} success on unseen drops · teacher ${expert.successes}/${expert.episodes}`;

    $("kpiScore").textContent = Number(ai.mean_score).toFixed(1);
    $("kpiScoreNote").textContent = `out of 100 · teacher ${Number(expert.mean_score).toFixed(1)} · gentle landings score higher`;

    const perRound = 2 * training.directions * training.rollouts_per_direction;
    $("kpiSamples").textContent = formatInt(training.training_episodes);
    $("kpiSamplesNote").textContent = `${formatInt(training.iterations)} rounds × ${formatInt(perRound)} trial drops from random weights`;

    $("kpiParams").textContent = formatInt(m.model.parameters);
    const modelLabel = m.model.motor_mixer ? "network + motor mixer" : "network";
    $("kpiParamsNote").textContent = `${m.model.architecture.join(" → ")} ${modelLabel} · trained in ${Math.round(training.train_seconds / 60)} min ${Math.round(training.train_seconds % 60)} s`;
  }

  function renderSuccessChart(m) {
    const rounds = m.dev.history;
    const W = 640;
    const H = 252;
    const padL = 46;
    const padR = 26;
    const padT = 26;
    const padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const stepX = plotW / Math.max(rounds.length - 1, 1);
    const xAt = (i) => padL + i * stepX;
    const yAt = (fraction) => padT + (1 - fraction) * plotH;

    let grid = "";
    for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
      const y = yAt(tick);
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,178,255,${tick === 0 ? "0.22" : "0.08"})" stroke-width="1" ${tick === 0 ? "" : 'stroke-dasharray="3 5"'} />`;
      grid += `<text x="${padL - 10}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="chart-tick">${Math.round(tick * 100)}%</text>`;
    }

    const points = rounds.map((r, i) => [xAt(i), yAt(r.dev_success_rate)]);
    const line = points.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
    const area = `${line} L ${points[points.length - 1][0].toFixed(1)} ${yAt(0).toFixed(1)} L ${points[0][0].toFixed(1)} ${yAt(0).toFixed(1)} Z`;

    const labelIdx = new Set(tickIndices(rounds.length));
    let dots = "";
    let valueLabels = "";
    let xLabels = "";
    points.forEach((p, i) => {
      const rate = rounds[i].dev_success_rate;
      const dotR = i === points.length - 1 ? 5.4 : 4.4;
      dots += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${dotR}" fill="#07101f" stroke="#68f0c2" stroke-width="2.6" />`;
      if (labelIdx.has(i)) {
        valueLabels += `<text x="${p[0].toFixed(1)}" y="${(p[1] - 12).toFixed(1)}" text-anchor="middle" class="chart-value">${formatPercent(rate)}</text>`;
        xLabels += `<text x="${p[0].toFixed(1)}" y="${(yAt(0) + 21).toFixed(1)}" text-anchor="middle" class="chart-label">it ${rounds[i].iteration}</text>`;
      }
    });

    $("successChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="presentation" focusable="false">
        <defs>
          <linearGradient id="successArea" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#68f0c2" stop-opacity="0.3" />
            <stop offset="100%" stop-color="#68f0c2" stop-opacity="0" />
          </linearGradient>
        </defs>
        ${grid}
        <path d="${area}" fill="url(#successArea)" />
        <path d="${line}" fill="none" stroke="#68f0c2" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
        ${dots}
        ${valueLabels}
        ${xLabels}
      </svg>`;
  }

  function renderRewardChart(m) {
    const rounds = m.dev.history;
    const W = 380;
    const H = 252;
    const padL = 44;
    const padR = 12;
    const padT = 24;
    const padB = 40;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const bottom = padT + plotH;
    const values = rounds.map((r) => r.dev_reward);
    const low = Math.floor(Math.min(...values, 0) / 200) * 200;
    const high = Math.ceil(Math.max(...values, 100) / 200) * 200;
    const span = Math.max(high - low, 1);
    const stepX = plotW / Math.max(rounds.length - 1, 1);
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

    const points = rounds.map((r, i) => [xAt(i), yAt(r.dev_reward)]);
    const line = points.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");

    const labelIdx = new Set(tickIndices(rounds.length));
    let dots = "";
    let xLabels = "";
    points.forEach((p, i) => {
      dots += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.6" fill="#07101f" stroke="#ff9452" stroke-width="2.2" />`;
      if (labelIdx.has(i)) {
        xLabels += `<text x="${p[0].toFixed(1)}" y="${(bottom + 21).toFixed(1)}" text-anchor="middle" class="chart-label">it ${rounds[i].iteration}</text>`;
      }
    });

    $("rewardChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="presentation" focusable="false">
        ${grid}
        <path d="${line}" fill="none" stroke="#ff9452" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />
        ${dots}
        ${xLabels}
      </svg>`;
  }

  function renderTable(m) {
    const t = m.test;
    const rows = [
      { key: "ai", name: "Neural pilot", tag: "learned", result: t.ai, highlight: true },
      { key: "expert", name: "Teacher controller", tag: "hand-coded", result: t.expert },
      { key: "random", name: "Random pilot", tag: "untrained", result: t.random },
    ];

    const body = $("resultsBody");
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
      touchdown.textContent = typeof r.worst_touchdown_vy === "number" ? `${r.worst_touchdown_vy.toFixed(2)} m/s` : "—";

      tr.append(nameCell, landed, success, score, fuel, touchdown);
      body.appendChild(tr);
    });

    const randomReasons = Object.entries(t.random.failure_reasons)
      .map(([reason, count]) => `${REASONS[reason] || reason} ×${count}`)
      .join(" · ");
    $("tableFoot").textContent =
      "Fuel used is averaged over landed drops. Worst touchdown speed is the largest downward speed at contact among landed drops; the safe limit is 2.5 m/s. "
      + `Random pilot failures: ${randomReasons}.`;
  }

  function renderMetrics() {
    const m = app.metrics;
    if (!m || !m.test || !m.dev) return;
    renderKpis(m);
    renderSuccessChart(m);
    renderRewardChart(m);
    renderTable(m);
  }

  async function loadMetrics() {
    try {
      const response = await fetch("/api/metrics");
      if (!response.ok) throw new Error("metrics request failed");
      app.metrics = await response.json();
      renderMetrics();
    } catch (error) {
      const kpis = ["kpiTest", "kpiScore", "kpiSamples", "kpiParams"];
      kpis.forEach((id) => {
        $(id).textContent = "—";
      });
      $("resultsBody").innerHTML = '<tr><td colspan="6">Results could not load. Check that the Python server is running.</td></tr>';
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
      engines: [ui.thrCentreVal.textContent, ui.thrLeftVal.textContent, ui.thrRightVal.textContent],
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
      pressedPilots: Array.from(document.querySelectorAll(".pilot-btn")).map((b) => b.getAttribute("aria-pressed")),
      pressedSpeeds: Array.from(document.querySelectorAll(".speed-btn")).map((b) => b.getAttribute("aria-pressed")),
    };
  }

  function enableTestMode() {
    window.requestAnimationFrame = (callback) => {
      testQueue.push(callback);
      return testQueue.length;
    };
    window.__triTest = {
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
      inject(payload) {
        app.requestId += 1;
        app.episode = payload;
        app.pilot = PILOTS[payload.pilot] ? payload.pilot : app.pilot;
        app.seed = payload.seed;
        app.pos = 0;
        app.playing = true;
        app.finished = false;
        app.effect = null;
        app.lastTs = performance.now();
        testNow = null;
        hideToast();
        updateControls();
        ui.dropSeed.textContent = String(payload.seed).padStart(6, "0");
        ui.stageNote.textContent = pilotNote(app.pilot);
        setStatus("flying", "On approach");
        updateTelemetry();
        syncUrl();
        return testSnapshot();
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
    $("replayBtn").addEventListener("click", replayEpisode);
    $("newDropBtn").addEventListener("click", newDrop);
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
