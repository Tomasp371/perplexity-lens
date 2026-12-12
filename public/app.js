const SAMPLES = {
  policyTight: "Planning should establish what regional water boards cannot verify through routine inspections. The commission could consult local utilities and ask testing labs to outline equipment, staffing, and calibration costs. Public hearings would let affected residents challenge the pilot’s scope. The commission would publish the findings and objections so cities could decide whether the pilot’s added benefits justify its budget requirements.",
  policyLoose: "Early planning needs to pin down the gaps that regional water boards cannot catch through standard inspections. The commission would work directly with those local utilities and testing labs to put together an estimate of costs associated with equipment, staffing, and calibration.",
  human: "We tried swapping the Postgres queue worker to Redis Streams last Tuesday after three nightly timeouts in a row. Bad call. Memory spiked past 14 GB within forty minutes because the consumer group never acked dead-letter payloads from legacy v1 sensors. Rolling back took six minutes, and for now we are keeping the ugly cron sweeper until firmware 4.2 ships in May.",
  uniform: "Modern organizations must prioritize scalable infrastructure to ensure long-term operational resilience and efficiency. By leveraging robust cloud architectures, engineering teams can streamline deployment workflows while maintaining rigorous security standards. Furthermore, comprehensive monitoring solutions enable stakeholders to identify potential bottlenecks proactively, thereby optimizing overall system performance and reducing unexpected downtime."
};

const STORAGE_BACKEND_KEY = 'perplexity_lens_backend_url';

const state = {
  mode: 'single',
  colorMode: 'perplexity',
  chartMode: 'perplexity',
  model: 'smollm2-pair',
  classifier: 'modernbert',
  backendBaseUrl: '',
  engineName: 'Local',
  singleResult: null,
  selectedTokenIdx: null,
  highlightedSentences: new Set(),
  resultA: null,
  resultB: null,
  controllers: { single: null, a: null, b: null }
};

const els = {
  modeSingleBtn: document.getElementById('modeSingleBtn'),
  modeCompareBtn: document.getElementById('modeCompareBtn'),
  singleView: document.getElementById('singleView'),
  compareView: document.getElementById('compareView'),
  colorModeSelect: document.getElementById('colorModeSelect'),
  modelSelect: document.getElementById('modelSelect'),
  classifierSelect: document.getElementById('classifierSelect'),
  legendBar: document.getElementById('legendBar'),
  legendLow: document.getElementById('legendLow'),
  legendHigh: document.getElementById('legendHigh'),
  statusBar: document.getElementById('statusBar'),
  statusText: document.getElementById('statusText'),
  remoteBar: document.getElementById('remoteBar'),
  remoteUrlInput: document.getElementById('remoteUrlInput'),
  remoteConnectBtn: document.getElementById('remoteConnectBtn'),
  remoteResetBtn: document.getElementById('remoteResetBtn'),
  remoteCloseBtn: document.getElementById('remoteCloseBtn'),
  engineToggleBtn: document.getElementById('engineToggleBtn'),

  editorInput: document.getElementById('editorInput'),
  presetSelect: document.getElementById('presetSelect'),
  clearBtn: document.getElementById('clearBtn'),
  editorCounts: document.getElementById('editorCounts'),
  editorTiming: document.getElementById('editorTiming'),
  findingList: document.getElementById('findingList'),
  stylometrySub: document.getElementById('stylometrySub'),

  heatmapTitle: document.getElementById('heatmapTitle'),
  heatmapHint: document.getElementById('heatmapHint'),
  statPpl: document.getElementById('statPpl'),
  statPplLabel: document.getElementById('statPplLabel'),
  statCurv: document.getElementById('statCurv'),
  statCurvLabel: document.getElementById('statCurvLabel'),
  statBino: document.getElementById('statBino'),
  statBinoLabel: document.getElementById('statBinoLabel'),
  statClf: document.getElementById('statClf'),
  statClfLabel: document.getElementById('statClfLabel'),
  statBurst: document.getElementById('statBurst'),
  statTop10: document.getElementById('statTop10'),

  heatmapOutput: document.getElementById('heatmapOutput'),
  tokenInspector: document.getElementById('tokenInspector'),
  burstChart: document.getElementById('burstChart'),
  chartCaption: document.getElementById('chartCaption'),
  chartBtns: Array.from(document.querySelectorAll('[data-chart]')),

  inputA: document.getElementById('inputA'),
  inputB: document.getElementById('inputB'),
  heatmapA: document.getElementById('heatmapA'),
  heatmapB: document.getElementById('heatmapB'),
  pplA: document.getElementById('pplA'),
  curvA: document.getElementById('curvA'),
  binoA: document.getElementById('binoA'),
  clfA: document.getElementById('clfA'),
  pplB: document.getElementById('pplB'),
  curvB: document.getElementById('curvB'),
  binoB: document.getElementById('binoB'),
  clfB: document.getElementById('clfB'),
  timingA: document.getElementById('timingA'),
  timingB: document.getElementById('timingB'),
  compareSummary: document.getElementById('compareSummary'),
  loadP1P2CompareBtn: document.getElementById('loadP1P2CompareBtn')
};

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function rgbStr(r, g, b) {
  return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

// Diverging palette: t = 0 (vivid red, AI-like / predictable) -> 0.5 (paper white) -> 1 (deep cobalt blue, human-like / surprising)
function divergingColor(t) {
  const clamped = Math.max(0, Math.min(1, t));
  const stops = [
    { p: 0.00, rgb: [214, 39, 40] },
    { p: 0.16, rgb: [239, 68, 68] },
    { p: 0.32, rgb: [248, 113, 113] },
    { p: 0.44, rgb: [254, 202, 202] },
    { p: 0.52, rgb: [248, 250, 252] },
    { p: 0.66, rgb: [191, 219, 254] },
    { p: 0.82, rgb: [96, 165, 250] },
    { p: 1.00, rgb: [29, 78, 216] }
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const s0 = stops[i];
    const s1 = stops[i + 1];
    if (clamped >= s0.p && clamped <= s1.p) {
      const f = (clamped - s0.p) / (s1.p - s0.p || 1);
      const r = lerp(s0.rgb[0], s1.rgb[0], f);
      const g = lerp(s0.rgb[1], s1.rgb[1], f);
      const b = lerp(s0.rgb[2], s1.rgb[2], f);
      const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      return {
        bg: rgbStr(r, g, b),
        fg: lum < 0.53 ? '#ffffff' : '#111827'
      };
    }
  }
  return { bg: '#1d4ed8', fg: '#ffffff' };
}

function colorForBits(bits, modelId) {
  if (bits == null || Number.isNaN(bits)) return { bg: '#f1f5f9', fg: '#4b5563' };
  // Larger 3B/7B models have lower average entropy than 124M/135M models
  const isLargeModel = typeof modelId === 'string' && /(?:3b|7b|8b|14b)/i.test(modelId);
  const maxBits = isLargeModel ? 10.5 : 15.2;
  return divergingColor(bits / maxBits);
}

function colorForCurvature(curv) {
  if (curv == null || Number.isNaN(curv)) return { bg: '#f1f5f9', fg: '#4b5563' };
  // Positive curvature (+1.4 = safer than expected -> blue), negative curvature (-2.6 = more surprising -> red)
  const t = (1.3 - curv) / 4.0;
  return divergingColor(t);
}

function colorForBinoculars(ratio) {
  if (ratio == null || Number.isNaN(ratio)) return { bg: '#f1f5f9', fg: '#4b5563' };
  // Lower ratio (<0.85 -> blue/AI-like), around 1.05 neutral, >1.35 -> red/human-like
  const t = (ratio - 0.15) / 2.25;
  return divergingColor(t);
}

function colorForClassifierProb(aiProb) {
  if (aiProb == null || Number.isNaN(aiProb)) return { bg: '#f1f5f9', fg: '#4b5563' };
  // 1.0 (100% AI) -> deep blue (t=0.05), 0.5 -> neutral (t=0.52), 0.0 (Human) -> red (t=0.92)
  const t = 0.05 + (1 - aiProb) * 0.87;
  return divergingColor(t);
}

function colorForRank(rank) {
  if (rank == null) return { bg: '#f1f5f9', fg: '#4b5563' };
  if (rank <= 10) return { bg: '#dc2626', fg: '#ffffff' };
  if (rank <= 100) return { bg: '#fca5a5', fg: '#111827' };
  if (rank <= 1000) return { bg: '#93c5fd', fg: '#111827' };
  return { bg: '#1d4ed8', fg: '#ffffff' };
}

function getTokenStyle(tok, result) {
  if (tok.isFirst && state.colorMode !== 'classifier' && state.colorMode !== 'sentence') {
    return { bg: '#f1f5f9', fg: '#5b6472' };
  }
  const modelId = result?.model || state.model;
  const s = result.sentences && result.sentences[tok.sentenceIndex];
  switch (state.colorMode) {
    case 'curvature':
      return colorForCurvature(tok.curvature);
    case 'binoculars':
      return tok.binoRatio != null ? colorForBinoculars(tok.binoRatio) : colorForBits(tok.bits, modelId);
    case 'classifier':
      return s && s.classifierAiProb != null
        ? colorForClassifierProb(s.classifierAiProb)
        : { bg: '#f1f5f9', fg: '#5b6472' };
    case 'rank':
      return colorForRank(tok.rank);
    case 'sentence':
      return s && s.perplexity != null
        ? colorForBits(Math.log2(Math.max(1, s.perplexity)), modelId)
        : { bg: '#f1f5f9', fg: '#5b6472' };
    case 'perplexity':
    default:
      return colorForBits(tok.bits, modelId);
  }
}

function formatTokenVisible(text) {
  if (!text) return '""';
  return text
    .replace(/\n/g, '\\n')
    .replace(/\t/g, '\\t')
    .replace(/^ /, '\u00b7');
}

function formatPpl(v) {
  if (v == null || !Number.isFinite(v)) return '--';
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  if (v >= 100) return v.toFixed(0);
  return v.toFixed(1);
}

function formatSigned(v, decimals = 2) {
  if (v == null || !Number.isFinite(v)) return '--';
  return `${v >= 0 ? '+' : ''}${v.toFixed(decimals)}`;
}

function setStatus(message, isError = false) {
  if (!message) {
    els.statusBar.hidden = true;
    els.statusBar.classList.remove('error');
    return;
  }
  els.statusText.textContent = message;
  els.statusBar.classList.toggle('error', isError);
  els.statusBar.hidden = false;
}

function updateLegendAndHeader() {
  const mode = state.colorMode;
  els.legendBar.classList.toggle('rank-mode', mode === 'rank');

  const meta = {
    perplexity: { title: 'Perplexity heatmap', low: 'Low PPL', high: 'High PPL' },
    curvature: { title: 'Fast-DetectGPT curvature', low: 'Safe (+c)', high: 'Surprising (-c)' },
    binoculars: { title: 'Binoculars cross-perplexity', low: 'AI-like (<0.9)', high: 'Human (>1.2)' },
    classifier: { title: 'Classifier sentence heatmap', low: 'AI (100%)', high: 'Human (0%)' },
    rank: { title: 'Top-K token rank (GLTR)', low: 'Top 10', high: '> 1,000' },
    sentence: { title: 'Sentence perplexity heatmap', low: 'Low PPL', high: 'High PPL' }
  }[mode] || { title: 'Perplexity heatmap', low: 'Low PPL', high: 'High PPL' };

  els.heatmapTitle.textContent = meta.title;
  els.legendLow.textContent = meta.low;
  els.legendHigh.textContent = meta.high;

  if (mode === 'binoculars' && state.singleResult && !state.singleResult.supportsBinoculars) {
    els.heatmapHint.textContent = 'Select SmolLM2 (Base + Instruct) for Binoculars ratio; showing perplexity';
  } else if (mode === 'classifier' && state.classifier === 'none') {
    els.heatmapHint.textContent = 'Enable a classifier in the top bar to shade sentences';
  } else {
    els.heatmapHint.textContent = 'Click any token to inspect predictions';
  }
}

function normalizeBaseUrl(raw) {
  const s = (raw || '').trim().replace(/\/+$/, '');
  if (!s) return '';
  if (!/^https?:\/\//i.test(s)) return `http://${s}`;
  return s;
}

function apiUrl(pathname) {
  return state.backendBaseUrl ? `${state.backendBaseUrl}${pathname}` : pathname;
}

async function analyzeText(text, slot) {
  if (state.controllers[slot]) {
    state.controllers[slot].abort();
  }
  const controller = new AbortController();
  state.controllers[slot] = controller;

  const res = await fetch(apiUrl('/api/analyze'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, model: state.model, classifier: state.classifier }),
    signal: controller.signal
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    throw new Error(err.error || err.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

function renderHeatmap(container, result, options = {}) {
  container.innerHTML = '';
  if (!result || !result.tokens || result.tokens.length === 0) {
    const p = document.createElement('p');
    p.className = 'heatmap-empty';
    p.textContent = 'Start typing or pick a sample to visualize token predictability.';
    container.appendChild(p);
    return;
  }

  const frag = document.createDocumentFragment();
  result.tokens.forEach((tok, idx) => {
    const span = document.createElement('span');
    span.className = 'tok' + (tok.isFirst ? ' tok-first' : '');
    if (options.interactive && state.selectedTokenIdx === idx) {
      span.classList.add('tok-selected');
    }
    if (options.interactive && state.highlightedSentences.has(tok.sentenceIndex)) {
      span.classList.add('sent-highlight');
    }
    const { bg, fg } = getTokenStyle(tok, result);
    span.style.backgroundColor = bg;
    span.style.color = fg;
    span.textContent = tok.text;
    span.dataset.idx = String(idx);
    span.dataset.sent = String(tok.sentenceIndex);

    if (tok.isFirst) {
      span.title = 'First token (no prior context)';
    } else {
      const binoPart = tok.binoRatio != null ? ` | Bino ${tok.binoRatio.toFixed(2)}` : '';
      span.title = `PPL ${formatPpl(tok.perplexity)} | Curv ${formatSigned(tok.curvature)}${binoPart} | Rank #${tok.rank}`;
    }

    if (options.interactive) {
      span.addEventListener('mouseenter', () => {
        if (state.selectedTokenIdx === null) {
          renderInspector(tok, result);
        }
      });
      span.addEventListener('click', () => {
        if (state.selectedTokenIdx === idx) {
          state.selectedTokenIdx = null;
        } else {
          state.selectedTokenIdx = idx;
          renderInspector(tok, result);
        }
        updateTokenHighlightClasses(container);
      });
    }
    frag.appendChild(span);
  });

  container.appendChild(frag);
}

function updateTokenHighlightClasses(container) {
  const spans = container.querySelectorAll('.tok');
  spans.forEach((el) => {
    const idx = Number(el.dataset.idx);
    const sent = Number(el.dataset.sent);
    el.classList.toggle('tok-selected', state.selectedTokenIdx === idx);
    el.classList.toggle('sent-highlight', state.highlightedSentences.has(sent));
  });
}

function renderInspector(tok, result) {
  if (!tok) {
    els.tokenInspector.innerHTML = '<div class="inspector-empty">Hover or click any highlighted token above to inspect its perplexity, Fast-DetectGPT curvature, Binoculars ratio, rank, and top 5 model predictions.</div>';
    return;
  }

  if (tok.isFirst) {
    els.tokenInspector.innerHTML = `
      <div class="inspector-empty">
        Token <code>${escapeHtml(formatTokenVisible(tok.text))}</code> is the first token in the document, so the language model has no prior context to score it.
      </div>`;
    return;
  }

  const { bg, fg } = getTokenStyle(tok, result || state.singleResult || {});
  const sent = result?.sentences?.[tok.sentenceIndex];
  const sentClfNote = sent && sent.classifierAiProb != null
    ? ` (Sentence AI: ${(sent.classifierAiProb * 100).toFixed(0)}%)`
    : '';

  const topListHtml = (tok.topK || []).map((cand) => {
    const pct = Math.max(0.1, cand.prob * 100);
    const isActual = cand.id === tok.id;
    return `
      <li class="pred-item">
        <span class="pred-tok ${isActual ? 'is-actual' : ''}" title="${escapeHtml(cand.text)}">${escapeHtml(formatTokenVisible(cand.text))}</span>
        <span class="pred-bar-track"><span class="pred-bar-fill ${isActual ? 'is-actual' : ''}" style="width: ${Math.min(100, pct).toFixed(1)}%"></span></span>
        <span class="pred-prob">${pct >= 10 ? pct.toFixed(1) : pct.toFixed(2)}%</span>
      </li>`;
  }).join('');

  els.tokenInspector.innerHTML = `
    <div class="inspector-grid">
      <div>
        <div class="inspector-token-head">
          <span class="inspector-token-text" style="background:${bg};color:${fg};border-color:transparent">${escapeHtml(formatTokenVisible(tok.text))}</span>
          <span class="chart-sub">Sentence ${tok.sentenceIndex + 1}${escapeHtml(sentClfNote)}</span>
        </div>
        <div class="inspector-stats">
          <div><span class="inspector-stat-k">Perplexity: </span><span class="inspector-stat-v">${formatPpl(tok.perplexity)}</span></div>
          <div><span class="inspector-stat-k">Probability: </span><span class="inspector-stat-v">${(tok.prob * 100).toFixed(2)}%</span></div>
          <div><span class="inspector-stat-k">Curvature (c): </span><span class="inspector-stat-v">${formatSigned(tok.curvature)}</span></div>
          <div><span class="inspector-stat-k">Binoculars: </span><span class="inspector-stat-v">${tok.binoRatio != null ? tok.binoRatio.toFixed(2) : 'N/A'}</span></div>
          <div><span class="inspector-stat-k">Model rank: </span><span class="inspector-stat-v">#${tok.rank.toLocaleString()}</span></div>
          <div><span class="inspector-stat-k">Surprisal: </span><span class="inspector-stat-v">${tok.bits.toFixed(2)} bits</span></div>
        </div>
      </div>
      <div>
        <p class="pred-title">Top model predictions at this position</p>
        <ul class="pred-list">${topListHtml}</ul>
      </div>
    </div>`;
}

function renderStylometry(stylometry) {
  els.findingList.innerHTML = '';
  if (!stylometry || !stylometry.findings || stylometry.findings.length === 0) {
    els.findingList.innerHTML = '<li class="finding-empty">Enter text to check sentence cadence, length uniformity, lexical reuse, and stock transitions.</li>';
    return;
  }

  const s = stylometry.summary;
  if (s) {
    els.stylometrySub.textContent = `Length CV ${s.lengthCv.toFixed(2)} (${s.minLen}-${s.maxLen} w), content reuse ${Math.round(s.contentReuseRatio * 100)}%`;
  }

  const frag = document.createDocumentFragment();
  stylometry.findings.forEach((f) => {
    const li = document.createElement('li');
    const hasSents = Array.isArray(f.sentenceIndices) && f.sentenceIndices.length > 0;
    li.className = `finding-item sev-${f.severity}${hasSents ? ' clickable' : ''}`;
    li.innerHTML = `
      <div class="finding-top">
        <span class="finding-label">${escapeHtml(f.label)}</span>
        <span class="finding-metric">${escapeHtml(f.metric)}</span>
      </div>
      <p class="finding-detail">${escapeHtml(f.detail)}</p>`;

    if (hasSents) {
      li.addEventListener('mouseenter', () => {
        state.highlightedSentences = new Set(f.sentenceIndices);
        updateTokenHighlightClasses(els.heatmapOutput);
      });
      li.addEventListener('mouseleave', () => {
        state.highlightedSentences = new Set();
        updateTokenHighlightClasses(els.heatmapOutput);
      });
      li.addEventListener('click', () => {
        const firstIdx = f.sentenceIndices[0];
        const target = els.heatmapOutput.querySelector(`.tok[data-sent="${firstIdx}"]`);
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });
    }
    frag.appendChild(li);
  });
  els.findingList.appendChild(frag);
}

function renderSentenceChart(result) {
  const svg = els.burstChart;
  svg.innerHTML = '';

  if (!result || !result.sentences || result.sentences.length === 0) {
    els.chartCaption.textContent = 'Per-sentence signal across the draft';
    return;
  }

  const mode = state.chartMode;
  const sents = result.sentences.filter((s) => {
    if (mode === 'classifier') return s.classifierAiProb != null;
    if (mode === 'curvature') return s.curvature != null;
    return s.perplexity != null;
  });

  if (sents.length === 0) {
    els.chartCaption.textContent = mode === 'classifier'
      ? 'Enable a classifier above to view per-sentence AI probabilities'
      : 'Not enough scored tokens for sentence chart';
    return;
  }

  const width = Math.max(420, sents.length * 46);
  const height = 138;
  const padL = 44;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const slotW = plotW / sents.length;
  const barW = Math.max(10, Math.min(34, slotW * 0.68));

  const bindBarEvents = (rect, sentIdx) => {
    rect.addEventListener('mouseenter', () => {
      state.highlightedSentences = new Set([sentIdx]);
      updateTokenHighlightClasses(els.heatmapOutput);
    });
    rect.addEventListener('mouseleave', () => {
      state.highlightedSentences = new Set();
      updateTokenHighlightClasses(els.heatmapOutput);
    });
    rect.addEventListener('click', () => {
      const target = els.heatmapOutput.querySelector(`.tok[data-sent="${sentIdx}"]`);
      if (target) target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  };

  if (mode === 'curvature') {
    els.chartCaption.textContent = `${sents.length} sentences: positive red = safer than context entropy, negative blue = surprising`;
    const maxAbs = Math.max(2.5, ...sents.map((s) => Math.abs(s.curvature)));
    const bound = Math.ceil(maxAbs * 1.15 * 2) / 2;
    const yScale = (val) => padT + ((bound - val) / (2 * bound)) * plotH;
    const zeroY = yScale(0);

    [-bound, 0, bound].forEach((tick) => {
      const y = yScale(tick);
      svg.appendChild(createSvgEl('line', {
        x1: padL, x2: width - padR, y1: y, y2: y,
        stroke: tick === 0 ? '#6b7280' : '#e5e7eb',
        'stroke-width': tick === 0 ? 1.2 : 1
      }));
      const lbl = createSvgEl('text', {
        x: padL - 6, y: y + 4, 'text-anchor': 'end', fill: '#6b7280', 'font-size': '11', 'font-family': 'IBM Plex Mono, monospace'
      });
      lbl.textContent = tick === 0 ? '0' : `${tick > 0 ? '+' : ''}${tick.toFixed(1)}`;
      svg.appendChild(lbl);
    });

    sents.forEach((s, i) => {
      const x = padL + i * slotW + (slotW - barW) / 2;
      const valY = yScale(s.curvature);
      const y = Math.min(zeroY, valY);
      const barH = Math.max(3, Math.abs(valY - zeroY));
      const { bg } = colorForCurvature(s.curvature);
      const rect = createSvgEl('rect', {
        x, y, width: barW, height: barH, rx: 2,
        fill: bg === 'rgb(248, 250, 252)' ? '#94a3b8' : bg,
        stroke: 'rgba(17,24,39,0.16)', 'stroke-width': 0.75,
        class: 'burst-bar'
      });
      const title = createSvgEl('title');
      title.textContent = `Sentence ${s.index + 1}: Curvature z = ${formatSigned(s.curvature)} (${s.wordCount} words)`;
      rect.appendChild(title);
      bindBarEvents(rect, s.index);
      svg.appendChild(rect);
      appendSentenceTick(svg, sents.length, i, s.index, x + barW / 2, height - 7);
    });
    return;
  }

  if (mode === 'classifier') {
    const hasDelta = sents.some((s) => s.classifierDelta != null);
    els.chartCaption.textContent = hasDelta
      ? `${sents.length} sentences: standalone AI % (hover bar for leave-one-out impact)`
      : `${sents.length} sentences: classifier AI probability (0-100%)`;

    const yScale = (pct) => padT + plotH - (pct / 100) * plotH;
    [0, 50, 100].forEach((tick) => {
      const y = yScale(tick);
      svg.appendChild(createSvgEl('line', {
        x1: padL, x2: width - padR, y1: y, y2: y,
        stroke: tick === 50 ? '#6b7280' : '#e5e7eb',
        'stroke-width': 1,
        ...(tick === 50 ? { 'stroke-dasharray': '4 3' } : {})
      }));
      const lbl = createSvgEl('text', {
        x: padL - 6, y: y + 4, 'text-anchor': 'end', fill: '#6b7280', 'font-size': '11', 'font-family': 'IBM Plex Mono, monospace'
      });
      lbl.textContent = `${tick}%`;
      svg.appendChild(lbl);
    });

    sents.forEach((s, i) => {
      const pct = s.classifierAiProb * 100;
      const x = padL + i * slotW + (slotW - barW) / 2;
      const y = yScale(pct);
      const barH = Math.max(3, padT + plotH - y);
      const { bg } = colorForClassifierProb(s.classifierAiProb);
      const rect = createSvgEl('rect', {
        x, y, width: barW, height: barH, rx: 2,
        fill: bg === 'rgb(248, 250, 252)' ? '#94a3b8' : bg,
        stroke: 'rgba(17,24,39,0.16)', 'stroke-width': 0.75,
        class: 'burst-bar'
      });
      const deltaStr = s.classifierDelta != null
        ? ` | Leave-one-out impact: ${s.classifierDelta >= 0 ? '+' : ''}${(s.classifierDelta * 100).toFixed(1)} pp`
        : '';
      const title = createSvgEl('title');
      title.textContent = `Sentence ${s.index + 1}: AI ${pct.toFixed(1)}%${deltaStr}`;
      rect.appendChild(title);
      bindBarEvents(rect, s.index);
      svg.appendChild(rect);
      appendSentenceTick(svg, sents.length, i, s.index, x + barW / 2, height - 7);
    });
    return;
  }

  // Default: Perplexity bars
  els.chartCaption.textContent = `${sents.length} ${sents.length === 1 ? 'sentence' : 'sentences'} scored (hover a bar to highlight in text)`;
  const rawMax = Math.max(...sents.map((s) => s.perplexity), result.metrics?.perplexity || 0);
  const maxPpl = Math.max(40, Math.ceil((rawMax * 1.12) / 10) * 10);
  const yScale = (val) => padT + plotH - (Math.min(val, maxPpl) / maxPpl) * plotH;

  [0, Math.round(maxPpl / 2), maxPpl].forEach((tick) => {
    const y = yScale(tick);
    svg.appendChild(createSvgEl('line', { x1: padL, x2: width - padR, y1: y, y2: y, stroke: '#e5e7eb', 'stroke-width': 1 }));
    const lbl = createSvgEl('text', {
      x: padL - 6, y: y + 4, 'text-anchor': 'end', fill: '#6b7280', 'font-size': '11', 'font-family': 'IBM Plex Mono, monospace'
    });
    lbl.textContent = tick >= 1000 ? `${(tick / 1000).toFixed(1)}k` : String(tick);
    svg.appendChild(lbl);
  });

  sents.forEach((s, i) => {
    const x = padL + i * slotW + (slotW - barW) / 2;
    const y = yScale(s.perplexity);
    const barH = Math.max(3, padT + plotH - y);
    const { bg } = colorForBits(Math.log2(Math.max(1, s.perplexity)), result.model);
    const rect = createSvgEl('rect', {
      x, y, width: barW, height: barH, rx: 2,
      fill: bg === 'rgb(248, 250, 252)' ? '#94a3b8' : bg,
      stroke: 'rgba(17,24,39,0.16)', 'stroke-width': 0.75,
      class: 'burst-bar'
    });
    const title = createSvgEl('title');
    title.textContent = `Sentence ${s.index + 1}: PPL ${formatPpl(s.perplexity)} (${s.wordCount} words)`;
    rect.appendChild(title);
    bindBarEvents(rect, s.index);
    svg.appendChild(rect);
    appendSentenceTick(svg, sents.length, i, s.index, x + barW / 2, height - 7);
  });

  if (result.metrics && result.metrics.perplexity != null) {
    const meanY = yScale(result.metrics.perplexity);
    svg.appendChild(createSvgEl('line', {
      x1: padL, x2: width - padR, y1: meanY, y2: meanY,
      stroke: '#111827', 'stroke-width': 1.25, 'stroke-dasharray': '4 3', opacity: 0.75
    }));
  }
}

function appendSentenceTick(svg, total, idx, sentIndex, cx, y) {
  if (total <= 24 || idx % Math.ceil(total / 20) === 0) {
    const xLbl = createSvgEl('text', {
      x: cx, y, 'text-anchor': 'middle', fill: '#6b7280', 'font-size': '11', 'font-family': 'IBM Plex Mono, monospace'
    });
    xLbl.textContent = `S${sentIndex + 1}`;
    svg.appendChild(xLbl);
  }
}

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function updateSingleMetrics(result) {
  if (!result || !result.metrics) {
    els.statPpl.textContent = '--';
    els.statPplLabel.textContent = '';
    els.statCurv.textContent = '--';
    els.statCurvLabel.textContent = '';
    els.statBino.textContent = '--';
    els.statBinoLabel.textContent = '';
    els.statClf.textContent = '--';
    els.statClfLabel.textContent = '';
    els.statBurst.textContent = '--';
    els.statTop10.textContent = '';
    return;
  }
  const m = result.metrics;

  // 1. Perplexity
  els.statPpl.textContent = formatPpl(m.perplexity);
  els.statPplLabel.className = 'metric-hint';
  if (m.perplexity < 25) {
    els.statPplLabel.textContent = 'Predictable';
    els.statPplLabel.classList.add('uniform');
  } else if (m.perplexity < 65) {
    els.statPplLabel.textContent = 'Moderate';
  } else {
    els.statPplLabel.textContent = 'High';
    els.statPplLabel.classList.add('bursty');
  }

  // 2. Fast-DetectGPT Curvature (z-score)
  els.statCurv.textContent = formatSigned(m.curvature);
  els.statCurvLabel.className = 'metric-hint';
  if (m.curvature != null) {
    if (m.curvature > 0.25) {
      els.statCurvLabel.textContent = 'AI-like';
      els.statCurvLabel.classList.add('uniform');
    } else if (m.curvature > -1.2) {
      els.statCurvLabel.textContent = 'Borderline';
    } else {
      els.statCurvLabel.textContent = 'Human-like';
      els.statCurvLabel.classList.add('bursty');
    }
  } else {
    els.statCurvLabel.textContent = '';
  }

  // 3. Binoculars cross-perplexity ratio
  els.statBinoLabel.className = 'metric-hint';
  if (m.binoculars != null) {
    els.statBino.textContent = m.binoculars.toFixed(2);
    if (m.binoculars < 0.96) {
      els.statBinoLabel.textContent = 'AI-like';
      els.statBinoLabel.classList.add('uniform');
    } else if (m.binoculars < 1.10) {
      els.statBinoLabel.textContent = 'Borderline';
    } else {
      els.statBinoLabel.textContent = 'Human-like';
      els.statBinoLabel.classList.add('bursty');
    }
  } else {
    els.statBino.textContent = '--';
    els.statBinoLabel.textContent = 'Single LM';
  }

  // 4. Supervised Classifier AI %
  els.statClfLabel.className = 'metric-hint';
  if (m.classifierAiProb != null) {
    const pct = m.classifierAiProb * 100;
    els.statClf.textContent = `${pct.toFixed(0)}%`;
    if (pct >= 70) {
      els.statClfLabel.textContent = 'AI flagged';
      els.statClfLabel.classList.add('uniform');
    } else if (pct >= 35) {
      els.statClfLabel.textContent = 'Mixed';
    } else {
      els.statClfLabel.textContent = 'Human';
      els.statClfLabel.classList.add('bursty');
    }
  } else {
    els.statClf.textContent = '--';
    els.statClfLabel.textContent = 'Off';
  }

  // 5. Burstiness + Top-10 token share
  els.statBurst.textContent = m.burstiness != null ? formatPpl(m.burstiness) : '--';
  els.statTop10.textContent = m.top10Ratio != null ? `Top-10: ${(m.top10Ratio * 100).toFixed(0)}%` : '';
}

function updateWordCount() {
  const text = els.editorInput.value;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const toks = state.singleResult ? state.singleResult.tokens.length : 0;
  els.editorCounts.textContent = `${words} ${words === 1 ? 'word' : 'words'}, ${toks} ${toks === 1 ? 'token' : 'tokens'}`;
}

let singleTimer = null;
function scheduleSingleAnalysis(delay = 320) {
  clearTimeout(singleTimer);
  updateWordCount();
  const text = els.editorInput.value;
  if (!text.trim()) {
    state.singleResult = null;
    state.selectedTokenIdx = null;
    state.highlightedSentences = new Set();
    updateSingleMetrics(null);
    renderHeatmap(els.heatmapOutput, null, { interactive: true });
    renderInspector(null, null);
    renderSentenceChart(null);
    renderStylometry(null);
    els.editorTiming.textContent = 'Ready';
    return;
  }

  singleTimer = setTimeout(async () => {
    els.editorTiming.textContent = 'Scoring...';
    els.heatmapOutput.classList.add('heatmap-loading');
    try {
      const data = await analyzeText(text, 'single');
      state.singleResult = data;
      state.selectedTokenIdx = null;
      state.highlightedSentences = new Set();
      setStatus('');
      updateLegendAndHeader();
      updateSingleMetrics(data);
      renderHeatmap(els.heatmapOutput, data, { interactive: true });
      renderSentenceChart(data);
      renderStylometry(data.stylometry);
      updateWordCount();
      els.editorTiming.textContent = `${data.elapsedMs} ms`;
      if (data.tokens.length > 1) {
        const peak = data.tokens.slice(1).reduce((best, cur) => (cur.bits > best.bits ? cur : best), data.tokens[1]);
        renderInspector(peak, data);
      }
    } catch (err) {
      if (err.name === 'AbortError') return;
      setStatus(err.message, true);
      els.editorTiming.textContent = 'Error';
    } finally {
      els.heatmapOutput.classList.remove('heatmap-loading');
    }
  }, delay);
}

const compareTimers = { a: null, b: null };
function scheduleCompareAnalysis(side, delay = 340) {
  clearTimeout(compareTimers[side]);
  const input = side === 'a' ? els.inputA : els.inputB;
  const heatmap = side === 'a' ? els.heatmapA : els.heatmapB;
  const timingEl = side === 'a' ? els.timingA : els.timingB;
  const text = input.value;

  if (!text.trim()) {
    if (side === 'a') state.resultA = null;
    else state.resultB = null;
    heatmap.innerHTML = '<p class="heatmap-empty">Enter text above to compare.</p>';
    updateComparePanel(side, null);
    updateCompareDelta();
    return;
  }

  compareTimers[side] = setTimeout(async () => {
    timingEl.textContent = 'Scoring...';
    heatmap.classList.add('heatmap-loading');
    try {
      const data = await analyzeText(text, side);
      if (side === 'a') state.resultA = data;
      else state.resultB = data;
      setStatus('');
      updateComparePanel(side, data);
      renderHeatmap(heatmap, data, { interactive: false });
      timingEl.textContent = `${data.elapsedMs} ms`;
      updateCompareDelta();
    } catch (err) {
      if (err.name === 'AbortError') return;
      setStatus(err.message, true);
      timingEl.textContent = 'Error';
    } finally {
      heatmap.classList.remove('heatmap-loading');
    }
  }, delay);
}

function updateComparePanel(side, data) {
  const pplEl = side === 'a' ? els.pplA : els.pplB;
  const curvEl = side === 'a' ? els.curvA : els.curvB;
  const binoEl = side === 'a' ? els.binoA : els.binoB;
  const clfEl = side === 'a' ? els.clfA : els.clfB;
  if (!data || !data.metrics) {
    pplEl.textContent = '--';
    curvEl.textContent = '--';
    binoEl.textContent = '--';
    clfEl.textContent = '--';
    return;
  }
  const m = data.metrics;
  pplEl.textContent = formatPpl(m.perplexity);
  curvEl.textContent = formatSigned(m.curvature);
  binoEl.textContent = m.binoculars != null ? m.binoculars.toFixed(2) : '--';
  clfEl.textContent = m.classifierAiProb != null ? `${(m.classifierAiProb * 100).toFixed(0)}%` : '--';
}

function updateCompareDelta() {
  const a = state.resultA?.metrics;
  const b = state.resultB?.metrics;
  if (!a || !b) {
    els.compareSummary.textContent = 'Edit either side to compare perplexity, curvature, Binoculars, and classifier scores side by side.';
    return;
  }
  const parts = [];
  const pplDiff = ((b.perplexity - a.perplexity) / Math.max(0.01, a.perplexity)) * 100;
  parts.push(`perplexity <strong>${pplDiff >= 0 ? '+' : ''}${pplDiff.toFixed(1)}%</strong> (${formatPpl(a.perplexity)} vs ${formatPpl(b.perplexity)})`);
  if (a.curvature != null && b.curvature != null) {
    const dc = b.curvature - a.curvature;
    parts.push(`curvature <strong>${dc >= 0 ? '+' : ''}${dc.toFixed(2)}</strong> (${formatSigned(a.curvature)} vs ${formatSigned(b.curvature)})`);
  }
  if (a.binoculars != null && b.binoculars != null) {
    const db = b.binoculars - a.binoculars;
    parts.push(`Binoculars <strong>${db >= 0 ? '+' : ''}${db.toFixed(2)}</strong> (${a.binoculars.toFixed(2)} vs ${b.binoculars.toFixed(2)})`);
  }
  if (a.classifierAiProb != null && b.classifierAiProb != null) {
    const dp = (b.classifierAiProb - a.classifierAiProb) * 100;
    parts.push(`classifier AI <strong>${dp >= 0 ? '+' : ''}${dp.toFixed(1)} pp</strong> (${(a.classifierAiProb * 100).toFixed(0)}% vs ${(b.classifierAiProb * 100).toFixed(0)}%)`);
  }
  els.compareSummary.innerHTML = `Draft B vs Draft A: ${parts.join(', ')}.`;
}

function rerenderActiveHeatmaps() {
  updateLegendAndHeader();
  if (state.singleResult) {
    renderHeatmap(els.heatmapOutput, state.singleResult, { interactive: true });
    if (state.selectedTokenIdx != null && state.singleResult.tokens[state.selectedTokenIdx]) {
      renderInspector(state.singleResult.tokens[state.selectedTokenIdx], state.singleResult);
    }
  }
  if (state.resultA) renderHeatmap(els.heatmapA, state.resultA, { interactive: false });
  if (state.resultB) renderHeatmap(els.heatmapB, state.resultB, { interactive: false });
}

function switchMode(mode) {
  state.mode = mode;
  els.modeSingleBtn.setAttribute('aria-pressed', String(mode === 'single'));
  els.modeCompareBtn.setAttribute('aria-pressed', String(mode === 'compare'));
  els.singleView.hidden = mode !== 'single';
  els.compareView.hidden = mode !== 'compare';

  if (mode === 'compare' && !els.inputA.value && !els.inputB.value) {
    els.inputA.value = SAMPLES.policyTight;
    els.inputB.value = SAMPLES.policyLoose;
    scheduleCompareAnalysis('a', 0);
    scheduleCompareAnalysis('b', 0);
  }
}

function triggerActiveRefresh(statusMsg) {
  if (statusMsg) setStatus(statusMsg);
  if (state.mode === 'single') {
    scheduleSingleAnalysis(0);
  } else {
    scheduleCompareAnalysis('a', 0);
    scheduleCompareAnalysis('b', 0);
  }
}

// Event bindings
els.modeSingleBtn.addEventListener('click', () => switchMode('single'));
els.modeCompareBtn.addEventListener('click', () => switchMode('compare'));

els.colorModeSelect.addEventListener('change', () => {
  state.colorMode = els.colorModeSelect.value;
  rerenderActiveHeatmaps();
});

els.modelSelect.addEventListener('change', () => {
  state.model = els.modelSelect.value;
  const label = els.modelSelect.options[els.modelSelect.selectedIndex].text;
  triggerActiveRefresh(`Loading ${label}...`);
});

els.classifierSelect.addEventListener('change', () => {
  state.classifier = els.classifierSelect.value;
  const label = els.classifierSelect.options[els.classifierSelect.selectedIndex].text;
  triggerActiveRefresh(state.classifier === 'none' ? '' : `Loading ${label}...`);
});

els.chartBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    state.chartMode = btn.dataset.chart;
    els.chartBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
    renderSentenceChart(state.singleResult);
  });
});

els.editorInput.addEventListener('input', () => scheduleSingleAnalysis(320));

els.presetSelect.addEventListener('change', () => {
  const key = els.presetSelect.value;
  if (!key || !SAMPLES[key]) return;
  els.editorInput.value = SAMPLES[key];
  els.presetSelect.value = '';
  scheduleSingleAnalysis(0);
});

els.clearBtn.addEventListener('click', () => {
  els.editorInput.value = '';
  scheduleSingleAnalysis(0);
  els.editorInput.focus();
});

els.inputA.addEventListener('input', () => scheduleCompareAnalysis('a', 340));
els.inputB.addEventListener('input', () => scheduleCompareAnalysis('b', 340));

els.loadP1P2CompareBtn.addEventListener('click', () => {
  els.inputA.value = SAMPLES.policyTight;
  els.inputB.value = SAMPLES.policyLoose;
  scheduleCompareAnalysis('a', 0);
  scheduleCompareAnalysis('b', 0);
});

async function connectBackend(baseUrl, { persist = true, silent = false } = {}) {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const target = cleanUrl ? `${cleanUrl}/api/models` : '/api/models';
  if (!silent) {
    setStatus(cleanUrl ? `Connecting to ${cleanUrl}...` : 'Switching to local Node engine...');
  }

  const res = await fetch(target);
  if (!res.ok) {
    throw new Error(`Could not reach ${target} (HTTP ${res.status})`);
  }
  const info = await res.json();

  state.backendBaseUrl = cleanUrl;
  state.engineName = cleanUrl ? (info.engine || 'Remote') : 'Local';
  els.engineToggleBtn.textContent = `Engine: ${state.engineName}`;
  els.remoteUrlInput.value = cleanUrl;

  if (persist) {
    try {
      if (cleanUrl) localStorage.setItem(STORAGE_BACKEND_KEY, cleanUrl);
      else localStorage.removeItem(STORAGE_BACKEND_KEY);
    } catch (_) {
      // ignore storage restrictions
    }
  }

  if (Array.isArray(info.models) && info.models.length > 0) {
    els.modelSelect.innerHTML = '';
    info.models.forEach((m) => {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.label;
      els.modelSelect.appendChild(opt);
    });
    state.model = info.defaultModel || info.models[0].id;
    els.modelSelect.value = state.model;
  }

  if (Array.isArray(info.classifiers) && info.classifiers.length > 0) {
    els.classifierSelect.innerHTML = '';
    info.classifiers.forEach((c) => {
      const opt = document.createElement('option');
      opt.value = c.id;
      opt.textContent = c.label;
      els.classifierSelect.appendChild(opt);
    });
    state.classifier = info.defaultClassifier || info.classifiers[0].id;
    els.classifierSelect.value = state.classifier;
  }

  setStatus('');
}

els.engineToggleBtn.addEventListener('click', () => {
  const open = els.remoteBar.hidden;
  els.remoteBar.hidden = !open;
  els.engineToggleBtn.setAttribute('aria-expanded', String(open));
  if (open) els.remoteUrlInput.focus();
});

els.remoteCloseBtn.addEventListener('click', () => {
  els.remoteBar.hidden = true;
  els.engineToggleBtn.setAttribute('aria-expanded', 'false');
});

els.remoteConnectBtn.addEventListener('click', async () => {
  const url = els.remoteUrlInput.value;
  try {
    await connectBackend(url);
    els.remoteBar.hidden = true;
    els.engineToggleBtn.setAttribute('aria-expanded', 'false');
    triggerActiveRefresh(`Connected to ${state.engineName}; scoring draft...`);
  } catch (err) {
    setStatus(`Backend connection failed: ${err.message}`, true);
  }
});

els.remoteUrlInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    els.remoteConnectBtn.click();
  }
});

els.remoteResetBtn.addEventListener('click', async () => {
  try {
    await connectBackend('');
    els.remoteBar.hidden = true;
    els.engineToggleBtn.setAttribute('aria-expanded', 'false');
    triggerActiveRefresh();
  } catch (err) {
    setStatus(`Local engine error: ${err.message}`, true);
  }
});

async function boot() {
  updateLegendAndHeader();
  let savedUrl = '';
  try {
    savedUrl = localStorage.getItem(STORAGE_BACKEND_KEY) || '';
  } catch (_) {
    savedUrl = '';
  }

  try {
    await connectBackend(savedUrl, { persist: false, silent: true });
  } catch (_) {
    // Saved remote backend offline; fall back silently to local server
    try {
      await connectBackend('', { persist: false, silent: true });
      if (savedUrl) {
        setStatus(`Saved remote server (${savedUrl}) was unreachable; fell back to local engine.`);
      }
    } catch (_) {
      // keep static fallback options
    }
  }

  els.editorInput.value = SAMPLES.policyTight;
  scheduleSingleAnalysis(0);
}

boot();
