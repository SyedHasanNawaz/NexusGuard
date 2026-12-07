const $ = (id) => document.getElementById(id);

async function refreshMetrics() {
  try {
    const h = await fetch('/health').then((r) => r.json());
    const cards = [
      ['Status', h.status],
      ['Champion', 'v' + h.model_version],
      ['Explanation', h.explanation_method],
      ['Drift score', Number(h.drift.drift_score).toFixed(3)],
      ['Drift status', h.drift.breached ? 'BREACH' : 'normal'],
      ['Uptime', Math.floor(h.uptime_seconds / 60) + ' min'],
    ];
    const root = $('health-cards');
    if (root) {
      root.innerHTML = cards.map(([k, v]) =>
        `<div class="stat"><span class="v">${v}</span><span class="l">${k}</span></div>`).join('');
    }
    const txt = await fetch('/metrics').then((r) => r.text());
    const box = $('metrics-text');
    if (box) box.innerHTML = `<pre>${txt.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</pre>`;
    const updated = $('updated');
    if (updated) updated.textContent = 'updated ' + new Date().toLocaleTimeString();
    const stamp = $('stamp');
    if (stamp) stamp.textContent = 'live';
  } catch (e) {
    const updated = $('updated');
    if (updated) updated.textContent = 'offline: ' + e.message;
  }
}

refreshMetrics();
setInterval(refreshMetrics, 5000);
