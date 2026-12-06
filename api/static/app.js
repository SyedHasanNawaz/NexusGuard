const $ = (id) => document.getElementById(id);
let currentImage = null;
let currentJob = null;

function apiKeyHeaders() {
  const key = $('api-key').value.trim();
  return key ? { 'X-API-Key': key } : {};
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...apiKeyHeaders(), ...(options.headers || {}) },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || JSON.stringify(body));
  return body;
}

function flatten(arr) {
  return Array.isArray(arr && arr[0]) ? arr.flat() : arr;
}

function renderImage(canvasId, arr) {
  arr = flatten(arr);
  const c = $(canvasId);
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.max(0, Math.min(1, arr[i]));
    img.data[i * 4] = v * 255;
    img.data[i * 4 + 1] = v * 255;
    img.data[i * 4 + 2] = v * 255;
    img.data[i * 4 + 3] = 255;
  }
  const tmp = document.createElement('canvas');
  tmp.width = 28; tmp.height = 28;
  tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, 0, 0, 112, 112);
}

function renderHeatmap(canvasId, values) {
  values = flatten(values);
  const c = $(canvasId);
  const img = c.getContext('2d').createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.max(0, Math.min(1, values[i]));
    img.data[i * 4] = Math.round(255 * Math.min(1, v * 2));
    img.data[i * 4 + 1] = Math.round(255 * Math.max(0, 1 - Math.abs(v - 0.5) * 2));
    img.data[i * 4 + 2] = Math.round(255 * Math.min(1, (1 - v) * 2));
    img.data[i * 4 + 3] = 255;
  }
  const tmp = document.createElement('canvas');
  tmp.width = 28; tmp.height = 28;
  tmp.getContext('2d').putImageData(img, 0, 0);
  c.getContext('2d').drawImage(tmp, 0, 0, 112, 112);
}

function showBars(result) {
  const root = $('confidence-bars');
  root.innerHTML = '';
  result.probabilities.forEach((p, i) => {
    const row = document.createElement('div');
    row.className = 'bar' + (i === result.predicted_class ? ' top' : '');
    row.innerHTML = `<span>${i}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span>${(p * 100).toFixed(1)}%</span>`;
    root.appendChild(row);
  });
}

// ---- drawing canvas ----
const drawCanvas = $('draw');
const dctx = drawCanvas.getContext('2d');
dctx.fillStyle = '#000'; dctx.fillRect(0, 0, 112, 112);
dctx.strokeStyle = '#fff'; dctx.lineWidth = 12; dctx.lineCap = 'round'; dctx.lineJoin = 'round';
let drawing = false;
function pos(e) {
  const r = drawCanvas.getBoundingClientRect();
  return [(e.clientX - r.left) * 112 / r.width, (e.clientY - r.top) * 112 / r.height];
}
drawCanvas.addEventListener('pointerdown', (e) => { drawing = true; dctx.beginPath(); dctx.moveTo(...pos(e)); });
drawCanvas.addEventListener('pointermove', (e) => { if (drawing) { dctx.lineTo(...pos(e)); dctx.stroke(); } });
window.addEventListener('pointerup', () => {
  if (drawing) { drawing = false; captureDrawing(); }
});
function captureDrawing() {
  const tmp = document.createElement('canvas');
  tmp.width = 28; tmp.height = 28;
  const tctx = tmp.getContext('2d');
  tctx.imageSmoothingEnabled = true;
  tctx.drawImage(drawCanvas, 0, 0, 28, 28);
  const data = tctx.getImageData(0, 0, 28, 28).data;
  currentImage = [];
  for (let i = 0; i < 784; i++) currentImage.push(data[i * 4] / 255);
  renderImage('digit', currentImage);
}
$('clear').onclick = () => {
  dctx.fillStyle = '#000'; dctx.fillRect(0, 0, 112, 112);
  dctx.strokeStyle = '#fff';
  currentImage = null;
  $('prediction-result').textContent = 'Canvas cleared.';
};
$('sample').onclick = async () => {
  const s = await api('/sample?index=' + Math.floor(Math.random() * 900));
  currentImage = s.image;
  renderImage('draw', currentImage);
  renderImage('digit', currentImage);
  renderImage('original', currentImage);
  $('prediction-result').textContent = `Loaded test sample (true label ${s.label}).`;
};
$('upload-btn').onclick = () => $('upload').click();
$('upload').onchange = async (e) => {
  const form = new FormData();
  form.append('file', e.target.files[0]);
  const res = await fetch('/predict/upload', { method: 'POST', body: form });
  const result = await res.json();
  currentImage = null;
  $('prediction-result').innerHTML = `Uploaded image → <b>${result.predicted_class}</b> (${(result.confidence * 100).toFixed(1)}%)`;
  showBars(result);
};

async function refreshStatus() {
  try {
    const health = await api('/health');
    $('health-dot').classList.add('ok');
    $('health-text').textContent = 'healthy';
    $('model-version').textContent = 'v' + health.model_version;
    $('explanation-method').textContent = health.explanation_method;
    $('drift-score').textContent = health.drift.drift_score.toFixed(3);
    $('drift-state').textContent = health.drift.breached ? 'BREACH' : 'normal';
    const mins = Math.floor(health.uptime_seconds / 60);
    $('uptime').textContent = mins + 'm';
    const info = await api('/model/info');
    $('model-name').textContent = info.model_name;
    $('score').textContent = info.benchmark?.robustness_score?.toFixed(3) || '—';
    $('registry-info').textContent = JSON.stringify(info, null, 2);
  } catch (e) {
    $('health-text').textContent = 'offline: ' + e.message;
  }
}

$('predict').onclick = async () => {
  if (!currentImage) return $('prediction-result').textContent = 'Draw or load a sample first.';
  const r = await api('/predict', { method: 'POST', body: JSON.stringify({ image: currentImage }) });
  const sec = r.security || {};
  $('prediction-result').innerHTML = `Predicted <b>${r.predicted_class}</b> with <b>${(r.confidence * 100).toFixed(1)}%</b> confidence · suspicion <b>${(sec.suspicion_score ?? 0).toFixed(3)}</b> ${sec.suspicious ? '⚠ FLAGGED' : '✓'}`;
  showBars(r);
};
$('explain').onclick = async () => {
  if (!currentImage) return $('prediction-result').textContent = 'Draw or load a sample first.';
  const r = await api('/explain', { method: 'POST', body: JSON.stringify({ image: currentImage }) });
  renderHeatmap('heatmap', r.shap_values);
  $('prediction-result').innerHTML = `Prediction <b>${r.predicted_class}</b> · explanation via <b>${r.method}</b>`;
  showBars(r);
};
$('epsilon').oninput = (e) => $('epsilon-value').textContent = e.target.value;
$('run-attack').onclick = async () => {
  if (!currentImage) return $('attack-result').textContent = 'Draw or load a sample first.';
  renderImage('original', currentImage);
  const r = await api('/attack', {
    method: 'POST',
    body: JSON.stringify({ image: currentImage, attack: $('attack-type').value, epsilon: parseFloat($('epsilon').value) }),
  });
  renderImage('adversarial', r.adversarial_image);
  $('attack-result').innerHTML = `<b>${r.attack}</b> ε=${r.epsilon} · class ${r.original.predicted_class} → <b>${r.adversarial.predicted_class}</b> · confidence drop <b>${r.confidence_drop.toFixed(3)}</b> · changed: ${r.prediction_changed} · detector: <b>${(r.security?.suspicion_score ?? 0).toFixed(3)}</b> ${r.security?.suspicious ? '⚠' : '✓'}`;
};
$('simulate').onclick = async () => {
  const r = await api('/demo/simulate-drift', {
    method: 'POST', body: JSON.stringify({ shift_type: $('shift-type').value }),
  });
  $('drift-result').innerHTML = `Shift <b>${r.shift_type}</b> · champion accuracy ${r.clean_accuracy} → <b>${r.drifted_accuracy}</b> (drop <b>${r.accuracy_drop}</b>)`;
  const d = await api('/drift/check', { method: 'POST', body: '{}' });
  $('drift-result').innerHTML += `<br>Drift score <b>${d.drift_score}</b> / threshold ${d.threshold} · consecutive breaches ${d.consecutive}`;
  refreshStatus();
};
$('check-drift').onclick = async () => {
  const d = await api('/drift/check', { method: 'POST', body: '{}' });
  $('drift-result').innerHTML = `Drift score <b>${d.drift_score}</b> · breached: <b>${d.breached}</b> · samples: ${d.samples}`;
  refreshStatus();
};
$('retrain').onclick = async () => {
  const r = await api('/demo/retrain', { method: 'POST', body: JSON.stringify({ shift_type: $('shift-type').value }) });
  currentJob = r.job_id;
  $('job-result').innerHTML = `Retraining started · job <b>${r.job_id}</b>`;
  pollJob();
};
async function pollJob() {
  if (!currentJob) return;
  const job = await api('/demo/job/' + currentJob);
  if (job.status === 'running') {
    $('job-result').innerHTML = `Retraining <b>running</b> · log: ${job.log}`;
    setTimeout(pollJob, 3000);
  } else if (job.status === 'completed') {
    const d = job.result.decision;
    $('job-result').innerHTML = ` challenger v${d.challenger_version} · action <b>${d.action}</b> · gates passed: <b>${d.verdict.passed}</b>`;
    currentJob = null;
    refreshStatus();
  } else {
    $('job-result').innerHTML = `Job <b>failed</b>: ${job.error}`;
    currentJob = null;
  }
}
$('rollback').onclick = async () => {
  const r = await api('/rollback', { method: 'POST', body: '{}' });
  $('job-result').innerHTML = `Rolled back to v${r.version} · active champion v${r.active_version}`;
  refreshStatus();
};
$('refresh').onclick = refreshStatus;
refreshStatus();
