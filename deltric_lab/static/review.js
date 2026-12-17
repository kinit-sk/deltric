'use strict';
const VERDICTS = [
  ['follows', 'Follows structure'],
  ['partly', 'Partly'],
  ['none', 'No structure'],
  ['unsure', "Can't tell"],
];
const TITLES = { umap: 'UMAP', tsne: 't-SNE', raw: 'Raw coordinates (2-D)' };
const $ = (id) => document.getElementById(id);
const state = { sets: [], verdicts: {}, current: null, filter: localStorage.getItem('rv-split-filter') || 'review' };

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const fmt = (n) => Number(n).toLocaleString('en-US');
const annotator = () => $('annotator').value.trim();

async function api(path, body) {
  const res = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function visible() {
  if (state.filter === 'all') return state.sets;
  const review = state.sets.filter((s) => s.review);
  return state.filter === 'open' ? review.filter((s) => !state.verdicts[s.id]?.verdict) : review;
}

function renderList() {
  const sets = visible();
  const review = state.sets.filter((s) => s.review);
  const done = review.filter((s) => state.verdicts[s.id]?.verdict).length;
  $('progress').textContent = `${done} of ${review.length} sets to review have a verdict`;
  $('bar').style.width = review.length ? `${(100 * done) / review.length}%` : '0';
  $('filter').options[0].textContent = `Train + holdout (${review.length})`;
  $('filter').options[1].textContent = `Including reserve (${state.sets.length})`;
  $('list').innerHTML = sets
    .map((s) => `<li data-id="${esc(s.id)}" class="${s.id === state.current ? 'active' : ''}"><span class="dot ${esc(state.verdicts[s.id]?.verdict || '')}"></span><span class="name" title="${esc(s.dataset)}">${esc(label(s))}</span></li>`)
    .join('') || '<li>Nothing left in this filter.</li>';
}

const label = (s) => s.dataset.replace(/\.npz$/, '').replace(/^candidates\/colleague\/(training|validation)\//, '').replace(/^(testing|holdout)\//, '');

function renderView() {
  const s = state.sets.find((x) => x.id === state.current);
  if (!s) {
    $('view').innerHTML = state.sets.length ? '<p>Pick a set on the left.</p>' : '<p>No plots have been generated yet.</p>';
    return;
  }
  const v = state.verdicts[s.id] || {};
  const k = s.classes.length;
  const pct = s.n_anomaly ? ` (${((100 * s.n_anomaly) / s.n_plot).toFixed(1)}%)` : '';
  const sampled = s.n_plot < s.n_full ? `${fmt(s.n_plot)} of ${fmt(s.n_full)} rows (stratified sample)` : `${fmt(s.n_full)} rows`;
  const plots = ['umap', 'tsne', 'raw']
    .filter((m) => s.images[m])
    .map((m) => {
      const src = `/label-review/img/${encodeURIComponent(s.images[m])}`;
      return `<figure><figcaption>${TITLES[m]}<a href="${src}" target="_blank" rel="noopener">open full size</a></figcaption><img src="${src}" alt="${TITLES[m]} of ${esc(s.dataset)} colored by truth class" loading="lazy" /></figure>`;
    })
    .join('');
  const legend = (k <= 40 ? s.classes.map((c) => `<span><span class="sw" style="background:${esc(c.color)}"></span>class ${c.label} · ${fmt(c.count)}</span>`).join('') : `<span>${k} classes, colors cycle</span>`) +
    (s.n_anomaly ? `<span><span class="x">×</span>anomaly · ${fmt(s.n_anomaly)}</span>` : '');
  const idx = visible().findIndex((x) => x.id === s.id);
  $('view').innerHTML = `
    <div class="rv-head"><h1>${esc(label(s))}</h1><span class="count">${idx >= 0 ? `${idx + 1} / ${visible().length}` : ''}</span></div>
    <div class="chips">
      <span class="chip">${esc(s.domain)}</span><span class="chip">${esc(s.kind)}</span>
      <span class="chip">${sampled}</span><span class="chip">d = ${fmt(s.d)}</span>
      <span class="chip">${k} class${k === 1 ? '' : 'es'}</span>
      <span class="chip">${s.n_anomaly ? `${fmt(s.n_anomaly)} anomalies${pct}` : 'no labelled anomalies'}</span>
    </div>
    <div class="plots">${plots}</div>
    <div class="legend">${legend}</div>
    <div class="verdict">
      <div class="choices">${VERDICTS.map(([key, text], i) => `<button class="v ${key} ${v.verdict === key ? 'on' : ''}" data-v="${key}"><kbd>${i + 1}</kbd>${text}</button>`).join('')}</div>
      <div class="nav"><button id="prev">← Previous</button><button id="next">Next →</button></div>
      <textarea id="comment" placeholder="Optional comment: which classes mix, what looks odd…">${esc(v.comment || '')}</textarea>
      <div class="status" id="status">${v.updated ? `Saved ${new Date(v.updated).toLocaleString()}` : ''}</div>
    </div>`;
}

function render() {
  renderList();
  renderView();
}

function select(id) {
  state.current = id;
  history.replaceState(null, '', `#${encodeURIComponent(id)}`);
  render();
  window.scrollTo({ top: 0 });
}

function step(delta) {
  const sets = visible();
  if (!sets.length) return;
  const i = sets.findIndex((s) => s.id === state.current);
  select(sets[(i + delta + sets.length) % sets.length].id);
}

async function save(patch) {
  const id = state.current;
  if (!annotator()) {
    $('annotator').classList.add('missing');
    $('annotator').focus();
    setStatus('Enter your name at the top right first.', true);
    return false;
  }
  const prev = state.verdicts[id] || {};
  const box = $('comment');
  const row = { verdict: prev.verdict ?? null, comment: box ? box.value.trim() : prev.comment ?? '', ...patch };
  try {
    const res = await api('/api/label-review', { annotator: annotator(), id, verdict: row.verdict, comment: row.comment });
    state.verdicts = res.verdicts;
    if (id === state.current) render();
    return true;
  } catch (error) {
    setStatus(`Not saved: ${error.message}`, true);
    return false;
  }
}

function setStatus(text, err) {
  const el = $('status');
  if (el) {
    el.textContent = text;
    el.classList.toggle('err', !!err);
  }
}

async function load() {
  const who = annotator();
  const data = await api(`/api/label-review${who ? `?annotator=${encodeURIComponent(who)}` : ''}`);
  state.sets = data.sets.sort((a, b) => a.order - b.order);
  state.verdicts = data.verdicts || {};
  $('foot').innerHTML = `Plots: ${esc(data.method || '')}. <a href="/api/label-review/export.csv">Download all verdicts (CSV)</a>.` +
    (data.missing?.length ? ` Not yet available: ${data.missing.map(esc).join(', ')}.` : '');
  const fromHash = decodeURIComponent(location.hash.slice(1));
  const sets = visible();
  const target = state.current || fromHash;
  state.current = sets.some((s) => s.id === target) ? target : sets[0]?.id;
  render();
}

$('annotator').value = localStorage.getItem('rv-annotator') || '';
$('filter').value = state.filter;
if (localStorage.getItem('rv-intro') === 'closed') $('intro').open = false;
$('intro').addEventListener('toggle', () => localStorage.setItem('rv-intro', $('intro').open ? 'open' : 'closed'));
$('annotator').addEventListener('change', () => {
  localStorage.setItem('rv-annotator', annotator());
  $('annotator').classList.toggle('missing', !annotator());
  load().catch((e) => setStatus(e.message, true));
});
$('filter').addEventListener('change', () => {
  state.filter = $('filter').value;
  localStorage.setItem('rv-split-filter', state.filter);
  const sets = visible();
  if (!sets.some((s) => s.id === state.current)) state.current = sets[0]?.id;
  render();
});
$('list').addEventListener('click', (e) => {
  const li = e.target.closest('li[data-id]');
  if (li) select(li.dataset.id);
});
$('view').addEventListener('click', async (e) => {
  const v = e.target.closest('button.v');
  if (v) {
    const same = state.verdicts[state.current]?.verdict === v.dataset.v;
    await save({ verdict: same ? null : v.dataset.v });
  } else if (e.target.id === 'prev') step(-1);
  else if (e.target.id === 'next') step(1);
  else if (e.target.tagName === 'IMG') {
    $('lightbox').querySelector('img').src = e.target.src;
    $('lightbox').classList.add('open');
  }
});
$('view').addEventListener('change', (e) => {
  if (e.target.id === 'comment') save({ comment: e.target.value.trim() });
});
$('lightbox').addEventListener('click', () => $('lightbox').classList.remove('open'));
document.addEventListener('keydown', async (e) => {
  if (e.key === 'Escape') return $('lightbox').classList.remove('open');
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'ArrowRight' || e.key === 'j') step(1);
  else if (e.key === 'ArrowLeft' || e.key === 'k') step(-1);
  else if (/^[1-4]$/.test(e.key) && state.current) {
    if (await save({ verdict: VERDICTS[Number(e.key) - 1][0] })) setTimeout(() => step(1), 250);
  }
});
load().catch((e) => {
  $('view').innerHTML = `<p class="status err">Could not load: ${esc(e.message)}</p>`;
});
