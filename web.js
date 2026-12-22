// Gradio owns the host. Keep the video surface mounted while stream messages arrive.
const root = element.attachShadow({mode: 'open'});
root.innerHTML = props.layout;
const get = id => root.getElementById(id);
root.querySelector('.topbar .env-tag').textContent = 'LOCAL · GRADIO ' + location.host;

const canvas = get('trackingCanvas');
const ctx = canvas.getContext('2d');
const viewport = get('videoViewport');
const roadPhoto = get('roadPhoto');

const btnStart = get('btnStart');
const btnStop = get('btnStop');
const btnSetLine = get('btnSetLine');
const btnResetLine = get('btnResetLine');
const btnCsvSummary = get('btnCsvSummary');
const btnCsvFrames = get('btnCsvFrames');

const projectVideoSelect = get('projectVideoSelect');
const videoUpload = get('videoUpload');
const methodSelect = get('methodSelect');
const minAreaRange = get('minAreaRange');
const minAreaVal = get('minAreaVal');
const durationRange = get('durationRange');
const durationVal = get('durationVal');
const yoloToggle = get('yoloToggle');

const activeFilename = get('activeFilename');
const lineHint = get('lineHint');
const statusDot = get('statusDot');
const statusText = get('statusText');
const hudActive = get('hudActive');
const hudAB = get('hudAB');
const hudBA = get('hudBA');
const hudTimer = get('hudTimer');
const logList = get('logList');
const logCount = get('logCount');

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function drawCornerBox(x, y, w, h, color, tickLen) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, h);

  ctx.lineWidth = 2;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + tickLen); ctx.lineTo(x, y); ctx.lineTo(x + tickLen, y);
  // Top-right
  ctx.moveTo(x + w - tickLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + tickLen);
  // Bottom-left
  ctx.moveTo(x, y + h - tickLen); ctx.lineTo(x, y + h); ctx.lineTo(x + tickLen, y + h);
  // Bottom-right
  ctx.moveTo(x + w - tickLen, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - tickLen);
  ctx.stroke();
}

function drawFrame() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.translate(left, topOffset);

  const useYolo = yoloToggle.checked;

  // 1. Trajectories
  tracks.forEach(t => {
    if (t.trail.length < 2) return;
    ctx.beginPath();
    t.trail.forEach((pt, idx) => {
      const px = pt.x * width;
      const py = pt.y * height;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = t.crossed ? 'rgba(108, 213, 233, 0.55)' : 'rgba(53, 80, 92, 0.85)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });

  // 2. Counting Line A -> B and B -> A
  const activeLine = line || (pendingA && hoverPt ? { a: pendingA, b: hoverPt } : null);
  if (activeLine) {
    const ax = activeLine.a.x * width;
    const ay = activeLine.a.y * height;
    const bx = activeLine.b.x * width;
    const by = activeLine.b.y * height;

    ctx.save();
    ctx.setLineDash([7, 5]);
    ctx.strokeStyle = lineFlash > 0.1 ? '#6cd5e9' : 'rgba(58, 178, 197, 0.9)';
    ctx.lineWidth = lineFlash > 0.1 ? 2.5 : 1.75;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.restore();

    // Endpoints A and B
    [{ x: ax, y: ay, label: 'A' }, { x: bx, y: by, label: 'B' }].forEach(p => {
      p.x = Math.min(width - 11, Math.max(11, p.x));
      p.y = Math.min(height - 11, Math.max(11, p.y));
      ctx.fillStyle = '#040d13';
      ctx.strokeStyle = '#6cd5e9';
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#edf4f6';
      ctx.font = '500 10px "Roboto Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(p.label, p.x, p.y + 0.5);
    });

    // Direction labels A -> B and B -> A on normal vector
    const mx = (ax + bx) / 2;
    const my = (ay + by) / 2;
    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;

    const drawDirPill = (px, py, text) => {
      ctx.font = '500 10px "Roboto Mono", monospace';
      const tw = ctx.measureText(text).width + 12;
      const th = 18;
      ctx.fillStyle = 'rgba(4, 13, 19, 0.85)';
      ctx.strokeStyle = 'rgba(58, 178, 197, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(px - tw / 2, py - th / 2, tw, th, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#6cd5e9';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, px, py + 0.5);
    };

    drawDirPill(mx + nx * 22, my + ny * 22, 'A → B');
    drawDirPill(mx - nx * 22, my - ny * 22, 'B → A');
  }

  // 3. Bounding Boxes, Crosshairs & ID Labels
  tracks.forEach(t => {
    const cx = t.x * width;
    const cy = t.y * height;
    const bw = t.w * width;
    const bh = t.h * height;
    const bx = t.left * width;
    const by = t.top * height;

    const boxColor = t.crossed ? '#6cd5e9' : '#395662';
    drawCornerBox(bx, by, bw, bh, boxColor, 9);

    // Center crosshair
    ctx.strokeStyle = '#2c4650';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - 5, cy); ctx.lineTo(cx + 5, cy);
    ctx.moveTo(cx, cy - 5); ctx.lineTo(cx, cy + 5);
    ctx.stroke();

  });

  // Draw labels last so nearby boxes cannot cover another track's ID.
  const labels = [];
  for (const t of tracks) {
    const clsText = !useYolo || t.kind === 'unknown' ? '' : (t.kind === 'car' ? ' · CAR' : ' · PERSON');
    const label = `TRACK ${t.id}${clsText}`;
    ctx.font = '400 10px "Roboto Mono", monospace';
    const lw = ctx.measureText(label).width + 12;
    const lh = 18;
    const lx = Math.max(0, Math.min(t.left * width, width - lw));
    const above = Math.max(4, t.top * height - lh - 4);
    const below = (t.top + t.h) * height + 4;
    const positions = [above, below, above - lh - 4, below + lh + 4];
    const ly = positions.find(y => y >= 0 && y + lh <= height &&
      !labels.some(box => lx < box.right && lx + lw > box.left && Math.abs(y - box.y) < lh + 2)
    ) ?? above;
    labels.push({left: lx, right: lx + lw, y: ly});

    ctx.fillStyle = t.crossed ? '#3a4855' : '#182834';
    ctx.beginPath();
    ctx.roundRect(lx, ly, lw, lh, 5);
    ctx.fill();

    ctx.fillStyle = '#edf4f6';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, lx + 6, ly + lh / 2 + 0.5);
  }
  ctx.restore();
}


let clip = null;
let line = null;
let pendingA = null;
let hoverPt = null;
let lineFlash = 0;
let width = 0, height = 0, left = 0, topOffset = 0;
let tracks = [];
let busy = false;
let stopping = false;
let downloads = null;
let lastFrame = -1;
let warmupFrames = 0;
let stats;
const crossed = new Set();
const controls = [projectVideoSelect, videoUpload, methodSelect, minAreaRange, durationRange,
                  yoloToggle, btnSetLine, btnResetLine];

function setStatus(text, locked = false, canStop = false) {
  busy = locked;
  for (const control of controls) control.disabled = locked;
  yoloToggle.disabled = locked || !props.yolo;
  btnStart.disabled = locked || !line || !clip;
  btnSetLine.disabled = btnResetLine.disabled = locked || !clip;
  btnStop.disabled = !canStop || stopping;
  statusDot.classList.toggle('paused', !canStop);
  statusText.textContent = text;
  canvas.style.cursor = locked ? 'default' : 'crosshair';
}

function resizeCanvas() {
  const rect = viewport.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (!clip) return;
  const scale = Math.min(rect.width / clip.width, rect.height / clip.height);
  width = clip.width * scale;
  height = clip.height * scale;
  left = (rect.width - width) / 2;
  topOffset = (rect.height - height) / 2;
  drawFrame();
}

function showTime(frame) {
  const seconds = Number(durationRange.value);
  durationVal.textContent = seconds ? seconds + ' сек' : 'Всё видео';
  const length = clip?.frames ? clip.frames / clip.fps : 0;
  const total = seconds && length ? Math.min(seconds, length) : seconds || length;
  hudTimer.textContent = formatTime(clip ? frame / clip.fps : 0) + ' / ' + (total ? formatTime(Math.ceil(total)) : '—');
}

function renderTable() {
  const rows = root.querySelectorAll('.stats-table tbody tr');
  rows.forEach((row, i) => {
    row.querySelectorAll('.num').forEach((cell, j) => {
      cell.textContent = !yoloToggle.checked && j < 2 ? '—' : stats[i][j];
    });
  });
  hudAB.textContent = String(stats[0][3]).padStart(2, '0');
  hudBA.textContent = String(stats[1][3]).padStart(2, '0');
  const count = stats[2][3];
  const form = new Intl.PluralRules('ru').select(count);
  logCount.textContent = count + ' ' + ({one: 'событие', few: 'события', many: 'событий'}[form] || 'событий');
}

function resetResults() {
  downloads = null;
  lastFrame = -1;
  tracks = [];
  crossed.clear();
  stats = Array.from({length: 3}, () => [0, 0, 0, 0]);
  logList.innerHTML = '<div class="log-empty">Пересечений пока нет</div>';
  btnCsvSummary.disabled = btnCsvFrames.disabled = true;
  hudActive.textContent = '00';
  if (clip) roadPhoto.src = clip.image;
  renderTable();
  showTime(0);
  drawFrame();
}

function addEvent(event) {
  const dir = event.direction === 'neg_to_pos' ? 0 : 1;
  const category = {person: 0, car: 1, unknown: 2}[event.kind];
  if (!stats[2][3]) logList.replaceChildren();
  for (const index of [dir, 2]) {
    stats[index][category]++;
    stats[index][3]++;
  }
  crossed.add(event.id);
  const row = document.createElement('div');
  row.className = 'log-row';
  row.title = 'Кадр ' + event.frame + ' · ' + event.time.toFixed(2) + ' с';
  const values = [formatTime(event.time), 'ID ' + event.id, event.label, dir ? 'B → A' : 'A → B'];
  ['time', 'id', 'class', dir ? 'dir ba' : 'dir'].forEach((name, i) => {
    const cell = document.createElement('span');
    cell.className = 'log-' + name;
    cell.textContent = values[i];
    row.append(cell);
  });
  logList.prepend(row);
}

function point([x, y]) {
  return {x: x / clip.width, y: y / clip.height};
}

function displayFrame(data) {
  if (data.frame <= lastFrame) return;
  lastFrame = data.frame;
  roadPhoto.src = data.image;
  if (data.events.length) {
    data.events.forEach(addEvent);
    renderTable();
    lineFlash = 1;
    setTimeout(() => { lineFlash = 0; drawFrame(); }, 350);
  }
  tracks = data.tracks.map(t => ({
    ...point(t.center), id: t.id, kind: t.kind, crossed: crossed.has(t.id),
    left: t.bbox[0] / clip.width, top: t.bbox[1] / clip.height,
    w: t.bbox[2] / clip.width, h: t.bbox[3] / clip.height, trail: t.trail.map(point)
  }));
  hudActive.textContent = String(tracks.length).padStart(2, '0');
  if (!stopping) {
    if (data.frame < warmupFrames) {
      statusText.textContent = 'Обучение фона · ' + (data.frame + 1) + '/' + warmupFrames;
    } else if (data.settling) {
      statusText.textContent = 'Смена освещения · настройка фона';
    } else {
      statusText.textContent = 'Анализ · ' + data.fps + ' FPS';
    }
  }
  showTime(data.frame + 1);
  drawFrame();
}

function restoreLine() {
  pendingA = hoverPt = null;
  line = {a: point(clip.line[0]), b: point(clip.line[1])};
  btnSetLine.classList.remove('active');
  lineHint.textContent = 'Линия A–B активна';
  resetResults();
  setStatus('Готов к анализу');
}

function receive(data) {
  if (data.kind === 'source') {
    clip = data;
    if (![...projectVideoSelect.options].some(o => o.value === clip.key)) {
      projectVideoSelect.add(new Option(clip.key, clip.key));
    }
    projectVideoSelect.value = clip.key;
    activeFilename.textContent = clip.name;
    activeFilename.title = clip.width + ' × ' + clip.height + ' · ' + clip.fps.toFixed(2) + ' FPS';
    roadPhoto.hidden = false;
    durationRange.max = clip.frames ? Math.ceil(clip.frames / clip.fps) : 300;
    durationRange.value = 0;
    restoreLine();
    resizeCanvas();
  } else if (data.kind === 'starting') {
    warmupFrames = data.warmup;
    setStatus(data.classify ? 'Загрузка YOLO…' : 'Анализ…', true, true);
  } else if (data.kind === 'frame') {
    displayFrame(data);
  } else if (data.kind === 'done') {
    downloads = data;
    stats = data.table.map(row => row.slice(1));
    renderTable();
    btnCsvSummary.disabled = btnCsvFrames.disabled = false;
    setStatus((data.stopped ? 'Остановлен' : 'Готово') + ' · ' + data.fps + ' FPS');
    statusText.title = 'Обработано кадров — ' + data.frames;
  } else if (data.kind === 'error') {
    setStatus('Ошибка');
    if (!clip) lineHint.textContent = 'Выберите видео';
    window.alert(data.message);
  }
}

function loadSource(key, uploaded = '') {
  clip = line = pendingA = hoverPt = null;
  activeFilename.textContent = key.split('/').pop();
  roadPhoto.removeAttribute('src');
  lineHint.textContent = 'Загрузка…';
  resetResults();
  setStatus('Загрузка…', true);
  trigger('choose_video', {key, uploaded});
}

function beginLine(first = null) {
  if (!clip || busy) return;
  line = hoverPt = null;
  pendingA = first;
  btnSetLine.classList.add('active');
  lineHint.textContent = first ? 'Кликните точку B' : 'Кликните точку A';
  resetResults();
  setStatus('Настройка линии');
}

function mousePoint(event) {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left - left) / width;
  const y = (event.clientY - rect.top - topOffset) / height;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? {x, y} : null;
}

function pixel(pt) {
  return [Math.min(clip.width - 1, Math.round(pt.x * clip.width)),
          Math.min(clip.height - 1, Math.round(pt.y * clip.height))];
}

canvas.addEventListener('click', e => {
  const pt = mousePoint(e);
  if (!clip || busy || !pt) return;
  if (!pendingA) return beginLine(pt);
  const [x, y] = pixel(pt);
  const [startX, startY] = pixel(pendingA);
  if (x === startX && y === startY) return;
  line = {a: pendingA, b: pt};
  pendingA = hoverPt = null;
  btnSetLine.classList.remove('active');
  lineHint.textContent = 'Линия A–B задана';
  setStatus('Готов к анализу');
  drawFrame();
});
canvas.addEventListener('mousemove', e => {
  if (!pendingA) return;
  hoverPt = mousePoint(e);
  drawFrame();
});
btnSetLine.onclick = () => beginLine();
btnResetLine.onclick = () => { if (clip) restoreLine(); };
projectVideoSelect.onchange = () => loadSource(projectVideoSelect.value);
videoUpload.onchange = async () => {
  const file = videoUpload.files[0];
  if (!file || busy) return;
  setStatus('Загрузка…', true);
  try {
    const result = await upload(file);
    loadSource(file.name, result.path);
  } catch (err) {
    setStatus('Ошибка загрузки');
    console.error(err);
  } finally {
    videoUpload.value = '';
  }
};
for (const input of [methodSelect, minAreaRange, durationRange, yoloToggle]) {
  input.oninput = () => {
    minAreaVal.textContent = minAreaRange.value + ' px²';
    resetResults();
    setStatus('Готов к анализу');
  };
}

btnStart.onclick = () => {
  if (!clip || !line || busy) return;
  stopping = false;
  resetResults();
  setStatus('Запуск…', true);
  trigger('analyze_video', {
    points: [pixel(line.a), pixel(line.b)], method: methodSelect.value,
    area: Number(minAreaRange.value), seconds: Number(durationRange.value), classify: yoloToggle.checked
  });
};
btnStop.onclick = () => {
  stopping = true;
  setStatus('Остановка…', true);
  trigger('stop_analysis');
};

function downloadCSV(path) {
  const link = document.createElement('a');
  link.href = '/gradio_api/file=' + encodeURIComponent(path);
  link.download = path.split('/').pop();
  link.click();
}
btnCsvSummary.onclick = () => downloadCSV(downloads.summary);
btnCsvFrames.onclick = () => downloadCSV(downloads.statistics);

new ResizeObserver(resizeCanvas).observe(viewport);
watch('value', () => receive(JSON.parse(props.value)));
if (!props.yolo) root.querySelector('.yolo-sub').textContent = 'Установите пакет ultralytics';
for (const name of props.sources) projectVideoSelect.add(new Option(name, name));
if (props.sources.length) {
  loadSource(props.sources[0]);
} else {
  resetResults();
  lineHint.textContent = 'Загрузите видео';
  setStatus('Загрузите видео');
}
