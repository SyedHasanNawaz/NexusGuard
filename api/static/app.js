const $ = (id) => document.getElementById(id);
let currentImage = null;
let currentJob = null;
let jobStartedAt = null;
let pollErrors = 0;

// Resolve Grafana link dynamically for both localhost and remote EC2 deployments
(() => {
  const gLink = $('grafana-link');
  if (gLink && location.hostname) {
    gLink.href = `${location.protocol}//${location.hostname}:3001`;
  }
  const savedKey = sessionStorage.getItem('nexusguard_api_key');
  if (savedKey && $('api-key')) $('api-key').value = savedKey;
  $('api-key')?.addEventListener('input', (e) => {
    sessionStorage.setItem('nexusguard_api_key', e.target.value);
  });
  (async () => {
    try {
      const cfg = await fetch('/ui-config').then((r) => r.json());
      const row = $('api-key-row');
      const note = $('auth-note');
      if (cfg.api_key_required) {
        if (row) row.hidden = false;
        if (note) note.hidden = true;
      } else {
        if (row) row.hidden = true;
        if (note) note.hidden = false;
      }
    } catch (_) { /* default: hidden */ }
  })();
})();

function apiKeyHeaders() {
  const key = $('api-key')?.value.trim() || '';
  return key ? { 'X-API-Key': key } : {};
}

function showToast(msg, kind = 'info') {
  const root = $('toast-container');
  if (!root) return;
  const el = document.createElement('div');
  el.className = `toast ${kind === 'ok' ? 'ok' : kind === 'err' ? 'err' : ''}`;
  el.textContent = msg;
  root.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

function setResult(id, html, mode = '') {
  const el = $(id);
  if (!el) return;
  el.classList.remove('error', 'success');
  if (mode) el.classList.add(mode);
  el.innerHTML = html;
}

async function withButtonLoading(btnId, busyText, resultId, fn) {
  const btn = $(btnId);
  const origHtml = btn ? btn.innerHTML : '';
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> ${busyText}`;
  }
  try {
    return await fn();
  } catch (err) {
    const msg = err?.message || String(err);
    if (resultId) setResult(resultId, `<span class="badge badge-danger">Error</span> ${escapeHtml(msg)}`, 'error');
    showToast(msg, 'err');
    return null;
  } finally {
    if (btn && !(btnId === 'retrain' && currentJob)) {
      btn.disabled = false;
      btn.innerHTML = origHtml;
    }
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function api(path, options = {}) {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs || 25000;
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(path, {
      ...options,
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json', ...apiKeyHeaders(), ...(options.headers || {}) },
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}: ${JSON.stringify(body)}`);
    return body;
  } catch (err) {
    if (err.name === 'AbortError') throw new Error(`Request timed out (${path})`);
    throw err;
  } finally {
    clearTimeout(timer);
  }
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

function renderGateBreakdown(decision) {
  const root = $('gate-breakdown');
  if (!root || !decision?.verdict?.checks) return;
  root.hidden = false;
  root.innerHTML = '';
  const checks = decision.verdict.checks;
  Object.entries(checks).forEach(([key, val]) => {
    const item = document.createElement('div');
    item.className = `gate-item ${val.passed ? 'pass' : 'fail'}`;
    const label = key.replace('no_regression:', '').replace(/_/g, ' ');
    const metricVal = typeof val.candidate === 'number' ? val.candidate.toFixed(4) : String(val.passed);
    item.innerHTML = `<span class="g-name">${escapeHtml(label)}</span><span class="g-val">${metricVal} ${val.passed ? '✓' : '✗'}</span>`;
    root.appendChild(item);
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
  $('confidence-bars').innerHTML = '';
  setResult('prediction-result', 'Canvas cleared.');
};

$('sample').onclick = () => withButtonLoading('sample', 'Loading…', 'prediction-result', async () => {
  const s = await api('/sample?index=' + Math.floor(Math.random() * 900));
  currentImage = s.image;
  renderImage('draw', currentImage);
  renderImage('digit', currentImage);
  renderImage('original', currentImage);
  setResult('prediction-result', `Loaded test sample (true label <b>${s.label}</b>).`);
});

$('upload-btn').onclick = () => $('upload').click();
$('upload').onchange = (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  withButtonLoading('upload-btn', 'Uploading…', 'prediction-result', async () => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch('/predict/upload', { method: 'POST', headers: apiKeyHeaders(), body: form });
    const result = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(result.detail || `Upload failed (${res.status})`);
    currentImage = null;
    setResult('prediction-result', `Uploaded image → <b>${result.predicted_class}</b> (${(result.confidence * 100).toFixed(1)}%)`, 'success');
    showBars(result);
  });
};

function stat(label, value, tone = '') {
  return `<div class="stat ${tone}"><span class="v">${escapeHtml(String(value))}</span><span class="l">${escapeHtml(label)}</span></div>`;
}

function renderRegistry(info) {
  const m = info.metrics || {};
  const b = info.benchmark?.metrics || {};
  const d = info.promotion_decision || {};
  const champ = $('champion-summary');
  const bench = $('benchmark-summary');
  const dec = $('decision-summary');
  if (champ) champ.innerHTML = [
    stat('Version', 'v' + info.champion_version, 'accent'),
    stat('Clean accuracy', (m.test_clean_accuracy ?? 0).toFixed(4), 'ok'),
    stat('FGSM accuracy', (m.test_fgsm_accuracy ?? 0).toFixed(4)),
    stat('PGD accuracy', (m.test_pgd_accuracy ?? 0).toFixed(4)),
    stat('Latency', (m.latency_ms_per_sample ?? 0).toFixed(3) + ' ms'),
  ].join('');
  if (bench) bench.innerHTML = [
    stat('Robustness score', info.benchmark?.robustness_score?.toFixed(4) || '—', 'accent'),
    stat('Clean accuracy', (b.test_clean_accuracy ?? 0).toFixed(4)),
    stat('FGSM', (b.test_fgsm_accuracy ?? 0).toFixed(4)),
    stat('PGD', (b.test_pgd_accuracy ?? 0).toFixed(4)),
    stat('Test hash', (info.benchmark?.frozen_test_sha256 || '').slice(0, 12) + '…'),
  ].join('');
  if (dec) {
    const action = d.action || 'no decision yet';
    const passed = d.verdict?.passed;
    const tone = action === 'promote' ? 'promote' : action === 'rollback' ? 'rollback' : '';
    dec.innerHTML = `
      <div class="decision-line">
        <span class="decision-badge ${tone}">${escapeHtml(action.toUpperCase())}</span>
        <span class="decision-meta">Last challenger evaluated: <b>v${d.challenger_version ?? '—'}</b>
        · serving champion: <b>v${info.champion_version}</b>
        · gates ${passed ? 'passed' : 'failed'}</span>
      </div>
      <p class="decision-reason">${escapeHtml(d.reason || 'No promotion decision recorded yet.')}</p>`;
    renderGateBreakdown(d);
  }
}

async function refreshStatus() {
  try {
    const health = await api('/health');
    $('health-dot').classList.add('ok');
    $('health-text').textContent = 'healthy';
    $('model-version').textContent = 'v' + health.model_version;
    $('explanation-method').textContent = health.explanation_method;
    $('drift-score').textContent = health.drift.drift_score.toFixed(3);
    const breached = Boolean(health.drift.breached);
    $('drift-state').textContent = breached ? 'BREACH' : 'normal';
    $('drift-state').className = 'metric-value ' + (breached ? 'breach' : 'ok');
    $('nexus-card')?.classList.toggle('breach', breached);
    const mins = Math.floor(health.uptime_seconds / 60);
    $('uptime').textContent = mins + 'm';

    const info = await api('/model/info');
    $('model-name').textContent = info.model_name;
    $('score').textContent = info.benchmark?.robustness_score?.toFixed(3) || '—';
    renderRegistry(info);
    if ($('registry-updated')) {
      $('registry-updated').textContent = `Updated ${new Date().toLocaleTimeString()}`;
    }
  } catch (e) {
    $('health-dot').classList.remove('ok');
    $('health-text').textContent = 'offline: ' + e.message;
  }
}

$('predict').onclick = () => withButtonLoading('predict', 'Predicting…', 'prediction-result', async () => {
  if (!currentImage) {
    setResult('prediction-result', 'Draw or load a sample first.');
    return;
  }
  const r = await api('/predict', { method: 'POST', body: JSON.stringify({ image: currentImage }) });
  const sec = r.security || {};
  const badge = sec.suspicious
    ? '<span class="badge badge-warn">⚠ FLAGGED</span>'
    : '<span class="badge badge-ok">✓ CLEAN</span>';
  setResult(
    'prediction-result',
    `Predicted <b>${r.predicted_class}</b> with <b>${(r.confidence * 100).toFixed(1)}%</b> confidence · suspicion <b>${(sec.suspicion_score ?? 0).toFixed(3)}</b> ${badge}`,
    'success'
  );
  showBars(r);
});

$('explain').onclick = () => withButtonLoading('explain', 'Explaining…', 'prediction-result', async () => {
  if (!currentImage) {
    setResult('prediction-result', 'Draw or load a sample first.');
    return;
  }
  const r = await api('/explain', { method: 'POST', body: JSON.stringify({ image: currentImage }) });
  renderHeatmap('heatmap', r.shap_values);
  setResult('prediction-result', `Prediction <b>${r.predicted_class}</b> · explanation via <b>${escapeHtml(r.method)}</b>`, 'success');
  showBars(r);
});

$('epsilon').oninput = (e) => { $('epsilon-value').textContent = e.target.value; };

$('run-attack').onclick = () => withButtonLoading('run-attack', 'Attacking…', 'attack-result', async () => {
  if (!currentImage) {
    setResult('attack-result', 'Draw or load a sample first.');
    return;
  }
  renderImage('original', currentImage);
  const r = await api('/attack', {
    method: 'POST',
    body: JSON.stringify({ image: currentImage, attack: $('attack-type').value, epsilon: parseFloat($('epsilon').value) }),
  });
  renderImage('adversarial', r.adversarial_image);
  const detBadge = r.security?.suspicious
    ? '<span class="badge badge-warn">⚠ DETECTOR FLAGGED</span>'
    : '<span class="badge badge-ok">✓</span>';
  setResult(
    'attack-result',
    `<b>${escapeHtml(r.attack)}</b> ε=${r.epsilon} · class ${r.original.predicted_class} → <b>${r.adversarial.predicted_class}</b> · confidence drop <b>${r.confidence_drop.toFixed(3)}</b> · changed: <b>${r.prediction_changed}</b> · detector: <b>${(r.security?.suspicion_score ?? 0).toFixed(3)}</b> ${detBadge}`,
    r.prediction_changed ? '' : 'success'
  );
});

$('simulate').onclick = () => withButtonLoading('simulate', 'Simulating…', 'drift-result', async () => {
  const r = await api('/demo/simulate-drift', {
    method: 'POST',
    body: JSON.stringify({ shift_type: $('shift-type').value }),
    timeoutMs: 45000,
  });
  const d = await api('/drift/check', { method: 'POST', body: '{}' });
  const badge = d.breached
    ? '<span class="badge badge-danger">BREACH</span>'
    : '<span class="badge badge-ok">NORMAL</span>';
  setResult(
    'drift-result',
    `Shift <b>${escapeHtml(r.shift_type)}</b> · champion accuracy ${r.clean_accuracy} → <b>${r.drifted_accuracy}</b> (drop <b>${r.accuracy_drop}</b>)<br>Drift score <b>${d.drift_score}</b> / threshold ${d.threshold} · consecutive breaches ${d.consecutive} ${badge}`
  );
  showToast(`Drift simulated (${r.shift_type}): score ${d.drift_score}`, d.breached ? 'err' : 'ok');
  await refreshStatus();
});

$('check-drift').onclick = () => withButtonLoading('check-drift', 'Checking…', 'drift-result', async () => {
  const d = await api('/drift/check', { method: 'POST', body: '{}' });
  const badge = d.breached
    ? '<span class="badge badge-danger">BREACH</span>'
    : '<span class="badge badge-ok">NORMAL</span>';
  setResult('drift-result', `Drift score <b>${d.drift_score}</b> · breached: <b>${d.breached}</b> · samples: ${d.samples} ${badge}`);
  await refreshStatus();
});

$('retrain').onclick = () => withButtonLoading('retrain', 'Starting…', 'job-result', async () => {
  if (currentJob) return;
  $('gate-breakdown').hidden = true;
  $('job-log').hidden = true;
  const r = await api('/demo/retrain', {
    method: 'POST',
    body: JSON.stringify({ shift_type: $('shift-type').value }),
  });
  currentJob = r.job_id;
  jobStartedAt = Date.now();
  pollErrors = 0;
  const btn = $('retrain');
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" aria-hidden="true"></span> Retraining…';
  }
  setResult('job-result', `Retraining started · job <b>${escapeHtml(r.job_id)}</b>`);
  setTimeout(pollJob, 1500);
});

async function pollJob() {
  if (!currentJob) return;
  const btn = $('retrain');
  try {
    const job = await api('/demo/job/' + currentJob);
    pollErrors = 0;
    if (job.log_tail) {
      $('job-log').hidden = false;
      $('job-log').textContent = job.log_tail;
      $('job-log').scrollTop = $('job-log').scrollHeight;
    }
    const elapsed = Math.round((Date.now() - (jobStartedAt || Date.now())) / 1000);
    if (job.status === 'running') {
      setResult('job-result', `Retraining <span class="badge badge-warn">running · ${elapsed}s</span> · log: <code>${escapeHtml(job.log)}</code>`);
      setTimeout(pollJob, 2500);
      return;
    }
    if (job.status === 'completed') {
      const d = job.result.decision;
      const promoted = d.action === 'promote';
      const badge = promoted
        ? '<span class="badge badge-ok">PROMOTED</span>'
        : '<span class="badge badge-warn">CHAMPION RETAINED</span>';
      setResult(
        'job-result',
        `Challenger <b>v${d.challenger_version}</b> · ${badge} · gates passed: <b>${d.verdict.passed}</b><br>Drifted acc: ${d.champion_drifted_accuracy} → <b>${d.challenger_drifted_accuracy}</b> · ${escapeHtml(d.reason || '')}`,
        promoted ? 'success' : ''
      );
      renderGateBreakdown(d);
      showToast(
        promoted ? `Challenger v${d.challenger_version} promoted to Champion!` : `Challenger v${d.challenger_version} retained champion safely`,
        promoted ? 'ok' : 'info'
      );
    } else {
      setResult('job-result', `<span class="badge badge-danger">Failed</span> ${escapeHtml(job.error || 'Unknown error')}`, 'error');
      showToast(`Retraining failed: ${job.error || 'Unknown error'}`, 'err');
    }
    currentJob = null;
    if (btn) { btn.disabled = false; btn.textContent = '2 · Trigger retraining'; }
    await refreshStatus();
  } catch (err) {
    pollErrors += 1;
    if (pollErrors <= 5) {
      setResult('job-result', `Retraining running (reconnecting ${pollErrors}/5)…`);
      setTimeout(pollJob, 3000);
    } else {
      setResult('job-result', `<span class="badge badge-danger">Polling failed</span> ${escapeHtml(err.message)}`, 'error');
      currentJob = null;
      if (btn) { btn.disabled = false; btn.textContent = '2 · Trigger retraining'; }
    }
  }
}

$('rollback').onclick = () => withButtonLoading('rollback', 'Rolling back…', 'job-result', async () => {
  const r = await api('/rollback', { method: 'POST', body: '{}' });
  setResult('job-result', `<span class="badge badge-warn">ROLLED BACK</span> to <b>v${r.version}</b> · active champion <b>v${r.active_version}</b>`);
  showToast(`Rolled back to champion v${r.active_version}`, 'ok');
  await refreshStatus();
});

$('refresh').onclick = () => withButtonLoading('refresh', 'Refreshing…', null, refreshStatus);

refreshStatus();
setInterval(refreshStatus, 30000);
