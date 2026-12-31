// Virtual desktop rendered on a canvas. The model only ever sees screenshots
// of this canvas and drives it through computer_action tool calls.

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function rr(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function fmtNumber(n) {
  if (!Number.isFinite(n)) return '错误';
  const s = String(Math.round(n * 1e10) / 1e10);
  if (s.length > 12) return n.toExponential(5);
  return s;
}

export class VirtualDesktop {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.W = canvas.width;
    this.H = canvas.height;
    this.windows = {
      notes: { id: 'notes', title: '备忘录', open: false, x: 206, y: 88, w: 380, h: 314, accent: '#f59e0b', bar: '#fde68a' },
      calc: { id: 'calc', title: '计算器', open: false, x: 630, y: 78, w: 294, h: 424, accent: '#10b981', bar: '#bbf7d0' },
    };
    this.order = ['notes', 'calc'];
    this.focused = null;
    this.notes = '';
    this.calc = { display: '0', expr: '', acc: null, op: null, waiting: false };
    this.regions = [];
    this.agentBusy = false;
    this._bindPointer();
    this.draw();
  }

  _bindPointer() {
    const toXY = (e) => {
      const r = this.canvas.getBoundingClientRect();
      return [(e.clientX - r.left) * (this.W / r.width), (e.clientY - r.top) * (this.H / r.height)];
    };
    this.canvas.addEventListener('mousemove', (e) => {
      if (this.agentBusy) { this.canvas.style.cursor = 'default'; return; }
      const [x, y] = toXY(e);
      const hit = this._hitTest(x, y);
      this.canvas.style.cursor = hit ? 'pointer' : 'default';
    });
    this.canvas.addEventListener('click', (e) => {
      if (this.agentBusy) return;
      const [x, y] = toXY(e);
      this.click(Math.round(x), Math.round(y));
    });
  }

  _hitTest(x, y) {
    for (let i = this.regions.length - 1; i >= 0; i--) {
      const r = this.regions[i];
      if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) return r;
    }
    return null;
  }

  click(x, y) {
    const hit = this._hitTest(x, y);
    if (!hit) return null;
    hit.fn();
    return hit.label || '点击';
  }

  openApp(id, { focusOnly = false } = {}) {
    const w = this.windows[id];
    if (!w) return;
    if (!focusOnly) w.open = true;
    this.focused = id;
    this.order = this.order.filter((k) => k !== id);
    this.order.push(id);
    this.draw();
  }

  focusWindow(id) {
    if (!this.windows[id]?.open) return;
    this.focused = id;
    this.order = this.order.filter((k) => k !== id);
    this.order.push(id);
    this.draw();
  }

  closeApp(id) {
    const w = this.windows[id];
    if (!w) return;
    w.open = false;
    if (this.focused === id) {
      this.focused = this.order.filter((k) => k !== id && this.windows[k].open).pop() || null;
    }
    this.draw();
  }

  reset() {
    this.notes = '';
    this.calc = { display: '0', expr: '', acc: null, op: null, waiting: false };
    this.order = ['notes', 'calc'];
    this.focused = null;
    this.agentBusy = false;
    for (const w of Object.values(this.windows)) w.open = false;
    this.draw();
  }

  get uiState() {
    const open = this.order.filter((k) => this.windows[k].open).map((k) => this.windows[k].title);
    const notes = this.notes.length > 160 ? this.notes.slice(-160) + '…' : this.notes;
    const c = this.calc;
    return [
      `打开的窗口：${open.length ? open.join('、') : '无'}`,
      `当前焦点：${this.focused ? this.windows[this.focused].title : '无'}`,
      `备忘录内容：${this.notes ? JSON.stringify(notes) : '（空）'}`,
      `计算器显示：${c.display}${c.expr ? `（表达式 ${c.expr}）` : ''}`,
    ].join('；');
  }

  screenshot() {
    return this.canvas.toDataURL('image/png');
  }

  // ── drawing ──────────────────────────────────────────────────────
  draw() {
    const ctx = this.ctx;
    this.regions = [];
    const { W, H } = this;

    // wallpaper
    const g = ctx.createLinearGradient(0, 0, W, H);
    g.addColorStop(0, '#070c18');
    g.addColorStop(0.55, '#101b35');
    g.addColorStop(1, '#1b1440');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
    // soft glows
    const glow = (x, y, r, color) => {
      const rg = ctx.createRadialGradient(x, y, 0, x, y, r);
      rg.addColorStop(0, color);
      rg.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = rg;
      ctx.fillRect(x - r, y - r, r * 2, r * 2);
    };
    glow(760, 130, 260, 'rgba(99,102,241,0.22)');
    glow(170, 470, 240, 'rgba(34,211,238,0.12)');
    // dotted grid
    ctx.fillStyle = 'rgba(148,163,184,0.10)';
    for (let y = 64; y < H - 50; y += 36) {
      for (let x = 132; x < W; x += 36) ctx.fillRect(x, y, 1.5, 1.5);
    }
    // top bar
    ctx.fillStyle = 'rgba(3,7,18,0.72)';
    ctx.fillRect(0, 0, W, 34);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 14px "PingFang SC", system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText('MiniCPM-o OS', 18, 17);
    ctx.fillStyle = '#64748b';
    ctx.font = '12px ui-monospace, monospace';
    ctx.fillText('virtual desktop · 960×600', 130, 17);
    const now = new Date();
    ctx.textAlign = 'right';
    ctx.fillStyle = '#94a3b8';
    ctx.font = '13px ui-monospace, monospace';
    ctx.fillText(`${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`, W - 18, 17);

    this._drawIcons();
    for (const id of this.order) {
      const w = this.windows[id];
      if (w.open) this._drawWindow(w);
    }
    this._drawTaskbar();
  }

  _drawIcons() {
    const ctx = this.ctx;
    const icon = (id, x, y, glyph, color, label) => {
      const s = 64;
      // soft shadow tile
      ctx.save();
      ctx.shadowColor = 'rgba(0,0,0,0.45)';
      ctx.shadowBlur = 16;
      ctx.shadowOffsetY = 6;
      rr(ctx, x, y, s, s, 16);
      const gg = ctx.createLinearGradient(x, y, x + s, y + s);
      gg.addColorStop(0, color[0]);
      gg.addColorStop(1, color[1]);
      ctx.fillStyle = gg;
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = 'rgba(8,13,25,0.82)';
      ctx.font = '700 30px "PingFang SC", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(glyph, x + s / 2, y + s / 2 + 1);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '13px "PingFang SC", system-ui, sans-serif';
      ctx.fillText(label, x + s / 2, y + s + 18);
      this.regions.push({
        x: x - 8, y: y - 6, w: s + 16, h: s + 34,
        label: `打开${label}`,
        fn: () => this.openApp(id),
      });
    };
    icon('notes', 40, 76, '记', ['#fde68a', '#f59e0b'], '备忘录');
    icon('calc', 40, 202, '算', ['#a7f3d0', '#10b981'], '计算器');
    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(148,163,184,0.7)';
    ctx.font = '12px "PingFang SC", system-ui, sans-serif';
    ctx.fillText('单击 / 双击图标即可打开', 34, 304);
  }

  _drawWindow(w) {
    const ctx = this.ctx;
    const { x, y, width: ww, height: hh, w: wwv } = { ...w, width: w.w, height: w.h };
    const W = w.w;
    const H = w.h;
    // shadow + body
    ctx.save();
    ctx.shadowColor = 'rgba(0,0,0,0.55)';
    ctx.shadowBlur = 28;
    ctx.shadowOffsetY = 12;
    rr(ctx, x, y, W, H, 14);
    ctx.fillStyle = w.id === 'calc' ? '#0b1220' : '#fffdf5';
    ctx.fill();
    ctx.restore();

    // focus outline
    if (this.focused === w.id) {
      rr(ctx, x - 1.5, y - 1.5, W + 3, H + 3, 15);
      ctx.strokeStyle = w.accent;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // title bar
    ctx.save();
    rr(ctx, x, y, W, 36, 14);
    ctx.clip();
    ctx.fillStyle = w.bar;
    ctx.fillRect(x, y, W, 36);
    ctx.restore();
    // traffic dots
    const dots = ['#ef4444', '#f59e0b', '#22c55e'];
    dots.forEach((c, i) => {
      ctx.beginPath();
      ctx.arc(x + 18 + i * 17, y + 18, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = c;
      ctx.fill();
    });
    // title
    ctx.fillStyle = '#0f172a';
    ctx.font = '700 14px "PingFang SC", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(w.title, x + W / 2, y + 18);

    // whole-window focus region (earlier than child controls)
    this.regions.push({ x, y, w: W, h: H, label: `聚焦${w.title}`, fn: () => this.focusWindow(w.id) });

    if (w.id === 'notes') this._drawNotes(w);
    else if (w.id === 'calc') this._drawCalc(w);
  }

  _drawNotes(w) {
    const ctx = this.ctx;
    const { x, y } = w;
    const W = w.w;
    const H = w.h;
    // ruled lines
    ctx.save();
    rr(ctx, x, y + 36, W, H - 36, 0);
    ctx.clip();
    ctx.strokeStyle = 'rgba(180,83,9,0.14)';
    ctx.lineWidth = 1;
    for (let ly = y + 78; ly < y + H - 8; ly += 30) {
      ctx.beginPath();
      ctx.moveTo(x + 18, ly + 0.5);
      ctx.lineTo(x + W - 18, ly + 0.5);
      ctx.stroke();
    }
    // text
    ctx.font = '19px "Kaiti SC","STKaiti","PingFang SC",system-ui,sans-serif';
    ctx.fillStyle = '#3f2d1d';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    const maxWidth = W - 44;
    const lines = [];
    for (const para of String(this.notes).split('\n')) {
      if (!para) { lines.push(''); continue; }
      let line = '';
      for (const ch of para) {
        if (ctx.measureText(line + ch).width > maxWidth) { lines.push(line); line = ch; } else line += ch;
      }
      lines.push(line);
    }
    const maxLines = Math.floor((H - 48 - 14) / 30);
    const visible = lines.slice(-maxLines);
    const startY = y + 66;
    visible.forEach((line, i) => ctx.fillText(line, x + 22, startY + i * 30));
    if (!this.notes) {
      ctx.fillStyle = 'rgba(120,113,108,0.5)';
      ctx.font = '17px "Kaiti SC","STKaiti","PingFang SC",sans-serif';
      ctx.fillText('在这里输入文字…', x + 22, startY);
    } else if (this.focused === 'notes') {
      const last = visible[visible.length - 1] || '';
      const tw = ctx.measureText(last).width;
      ctx.fillStyle = '#b45309';
      ctx.fillRect(x + 22 + tw + 2, startY + (visible.length - 1) * 30 - 17, 2, 22);
    }
    ctx.restore();
  }

  _calcEval(a, b, op) {
    switch (op) {
      case '÷': return b === 0 ? NaN : a / b;
      case '×': return a * b;
      case '−': return a - b;
      case '+': return a + b;
      default: return b;
    }
  }

  _drawCalc(w) {
    const ctx = this.ctx;
    const { x, y } = w;
    const W = w.w;
    const H = w.h;
    // display
    const dx = x + 16;
    const dy = y + 52;
    const dw = W - 32;
    const dh = 76;
    rr(ctx, dx, dy, dw, dh, 12);
    ctx.fillStyle = '#020617';
    ctx.fill();
    rr(ctx, dx, dy, dw, dh, 12);
    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();
    // expression
    ctx.textAlign = 'right';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '13px ui-monospace, monospace';
    ctx.fillStyle = '#64748b';
    ctx.fillText(this.calc.expr || ' ', dx + dw - 14, dy + 24);
    // display value
    ctx.font = '700 36px ui-monospace, "SF Mono", monospace';
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(this.calc.display, dx + dw - 14, dy + dh - 16);

    // buttons
    const labels = [
      ['7', '8', '9', '÷'],
      ['4', '5', '6', '×'],
      ['1', '2', '3', '−'],
      ['C', '0', '=', '+'],
    ];
    const padX = 16;
    const top = y + 146;
    const bottom = y + H - 16;
    const gap = 8;
    const bw = (W - padX * 2 - gap * 3) / 4;
    const bh = (bottom - top - gap * 3) / 4;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    labels.forEach((row, ri) => {
      row.forEach((label, ci) => {
        const bx = x + padX + ci * (bw + gap);
        const by = top + ri * (bh + gap);
        let bg = '#1e293b';
        let fg = '#e2e8f0';
        if ('÷×−+'.includes(label)) { bg = '#0e7490'; fg = '#ecfeff'; }
        if (label === '=') { bg = '#4f46e5'; fg = '#eef2ff'; }
        if (label === 'C') { bg = '#7f1d1d'; fg = '#fee2e2'; }
        rr(ctx, bx, by, bw, bh, Math.min(12, bh / 4));
        ctx.fillStyle = bg;
        ctx.fill();
        ctx.fillStyle = fg;
        ctx.font = '700 20px ui-monospace, "SF Mono", monospace';
        ctx.fillText(label, bx + bw / 2, by + bh / 2 + 1);
        this.regions.push({
          x: bx, y: by, w: bw, h: bh,
          label: `计算器按键 ${label}`,
          fn: () => { this._pressCalc(label); this.draw(); },
        });
      });
    });
  }

  _pressCalc(label) {
    const c = this.calc;
    if (label === 'C') {
      Object.assign(c, { display: '0', expr: '', acc: null, op: null, waiting: false });
      return;
    }
    if ('÷×−+'.includes(label)) {
      if (c.op !== null && !c.waiting) {
        c.acc = this._calcEval(Number(c.acc), Number(c.display), c.op);
        c.display = fmtNumber(c.acc);
      } else {
        c.acc = Number(c.display);
      }
      c.op = label;
      c.waiting = true;
      c.expr = `${fmtNumber(c.acc)} ${label}`;
      return;
    }
    if (label === '=') {
      if (c.op !== null) {
        const a = Number(c.acc);
        const b = Number(c.display);
        c.expr = `${fmtNumber(a)} ${c.op} ${fmtNumber(b)} =`;
        c.acc = this._calcEval(a, b, c.op);
        c.display = fmtNumber(c.acc);
        c.op = null;
        c.waiting = true;
      }
      return;
    }
    if (/^[0-9]$/.test(label)) {
      if (c.waiting || c.display === '0') {
        c.display = label;
        c.waiting = false;
        if (c.op === null) c.expr = '';
      } else if (c.display.length < 12) {
        c.display += label;
      }
    }
  }

  _drawTaskbar() {
    const ctx = this.ctx;
    const { W, H } = this;
    const top = H - 42;
    ctx.fillStyle = 'rgba(3,7,18,0.82)';
    ctx.fillRect(0, top, W, 42);
    ctx.strokeStyle = 'rgba(148,163,184,0.14)';
    ctx.beginPath();
    ctx.moveTo(0, top + 0.5);
    ctx.lineTo(W, top + 0.5);
    ctx.stroke();
    // start orb
    ctx.beginPath();
    ctx.arc(28, top + 21, 13, 0, Math.PI * 2);
    const g = ctx.createLinearGradient(15, top + 8, 41, top + 34);
    g.addColorStop(0, '#22d3ee');
    g.addColorStop(1, '#6366f1');
    ctx.fillStyle = g;
    ctx.fill();
    ctx.fillStyle = '#0b1220';
    ctx.font = '700 14px "PingFang SC", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('M', 28, top + 22);

    const app = (id, x, label, glyph) => {
      const w = this.windows[id];
      rr(ctx, x, top + 7, 92, 28, 8);
      ctx.fillStyle = w.open ? 'rgba(99,102,241,0.35)' : 'rgba(30,41,59,0.7)';
      ctx.fill();
      if (w.open) {
        ctx.fillStyle = w.accent;
        ctx.fillRect(x + 12, top + 37, 68, 2);
      }
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '13px "PingFang SC", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`${glyph} ${label}`, x + 46, top + 21.5);
      this.regions.push({ x, y: top + 7, w: 92, h: 28, label: `任务栏打开${label}`, fn: () => this.openApp(id) });
    };
    app('notes', 52, '备忘录', '记');
    app('calc', 152, '计算器', '算');

    // clock / hint
    ctx.textAlign = 'right';
    ctx.fillStyle = '#94a3b8';
    ctx.font = '14px ui-monospace, monospace';
    const now = new Date();
    ctx.fillText(`${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`, W - 18, top + 21);
    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(148,163,184,0.65)';
    ctx.font = '12px "PingFang SC", system-ui, sans-serif';
    ctx.fillText(this.agentBusy ? '● 自动操作中' : '○ 空闲 · 可手动点击', 280, top + 21);
  }

  // ── model actions ────────────────────────────────────────────────
  async execute(args) {
    if (!args || typeof args !== 'object') return { ok: false, error: '参数不是对象' };
    const action = String(args.action || '').toLowerCase();
    let x = Number(args.x);
    let y = Number(args.y);
    // Be forgiving when a model packs both coordinates into x ("79,126").
    if ((action === 'click' || action === 'double_click') && !Number.isFinite(y) && typeof args.x === 'string' && args.x.includes(',')) {
      const parts = args.x.split(',').map((v) => Number(v.trim()));
      if (parts.every(Number.isFinite)) { x = parts[0]; y = parts[1]; }
    }
    try {
      if (action === 'click' || action === 'double_click') {
        if (!Number.isFinite(x) || !Number.isFinite(y)) return { ok: false, error: `${action} 需要数值坐标 x, y` };
        const label = this.click(Math.round(x), Math.round(y));
        return { ok: true, message: label ? `${label}` : `点击了 (${Math.round(x)}, ${Math.round(y)})，该处无控件` };
      }
      if (action === 'type') {
        const text = String(args.text ?? '');
        if (this.focused === 'notes' && this.windows.notes.open) {
          this.notes += text;
          this.draw();
          return { ok: true, message: `已在备忘录输入 ${text.length} 个字符` };
        }
        if (this.focused === 'calc' && this.windows.calc.open) {
          for (const ch of text) {
            if (/[0-9]/.test(ch)) this._pressCalc(ch);
            else if ('+-*/'.includes(ch)) this._pressCalc({ '*': '×', '/': '÷', '-': '−', '+': '+' }[ch]);
            else if (ch === '=') this._pressCalc('=');
          }
          this.draw();
          return { ok: true, message: '已向计算器输入' };
        }
        return { ok: false, error: '没有可输入文本的焦点窗口。请先双击“备忘录”图标。' };
      }
      if (action === 'key') {
        const key = String(args.key || '');
        if (key === 'Escape') {
          if (this.focused) { const id = this.focused; this.closeApp(id); return { ok: true, message: '已关闭当前窗口' }; }
          return { ok: true, message: '没有打开的窗口' };
        }
        if (this.focused === 'notes' && this.windows.notes.open) {
          if (key === 'Enter') this.notes += '\n';
          else if (key === 'Backspace') this.notes = this.notes.slice(0, -1);
          else if (key === 'Tab') this.notes += '  ';
          this.draw();
          return { ok: true, message: `已按下 ${key}` };
        }
        if (this.focused === 'calc' && this.windows.calc.open) {
          if (key === 'Enter') { this._pressCalc('='); this.draw(); return { ok: true, message: '已按下 Enter（=）' }; }
          return { ok: false, error: `计算器不支持按键 ${key}` };
        }
        return { ok: false, error: '没有焦点窗口，按键被忽略' };
      }
      if (action === 'scroll') {
        return { ok: true, message: '桌面不需要滚动，已忽略' };
      }
      if (action === 'wait') {
        const ms = Math.min(3000, Math.max(0, Number(args.ms) || 300));
        await sleep(ms);
        return { ok: true, message: `等待 ${ms}ms` };
      }
      return { ok: false, error: `未知动作 "${args.action}"，可用：click / double_click / type / key / scroll / wait` };
    } catch (e) {
      return { ok: false, error: String(e?.message || e) };
    }
  }
}
