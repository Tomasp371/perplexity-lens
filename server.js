import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  AutoTokenizer,
  AutoModelForCausalLM,
  AutoModelForSequenceClassification,
  Tensor
} from '@huggingface/transformers';
import { analyzeStylometry } from './stylometry.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, 'public');
const PORT = Number(process.env.PORT) || 3847;
const HOST = '127.0.0.1';

const MODEL_REGISTRY = {
  'smollm2-pair': {
    id: 'smollm2-pair',
    label: 'SmolLM2-135M (Base + Instruct)',
    baseHfId: 'onnx-community/SmolLM2-135M-ONNX',
    instructHfId: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    dtype: 'fp32',
    maxContext: 1024,
    stride: 512,
    supportsBinoculars: true
  },
  gpt2: {
    id: 'gpt2',
    label: 'GPT-2 (124M, classic)',
    baseHfId: 'Xenova/gpt2',
    instructHfId: null,
    dtype: 'fp32',
    maxContext: 1024,
    stride: 512,
    supportsBinoculars: false
  },
  distilgpt2: {
    id: 'distilgpt2',
    label: 'DistilGPT-2 (82M, fast)',
    baseHfId: 'Xenova/distilgpt2',
    instructHfId: null,
    dtype: 'fp32',
    maxContext: 1024,
    stride: 512,
    supportsBinoculars: false
  }
};

const CLASSIFIER_REGISTRY = {
  modernbert: {
    id: 'modernbert',
    label: 'ModernBERT AI detector (strict)',
    hfId: 'onnx-community/answerdotai-ModernBERT-base-ai-detector-ONNX',
    dtype: 'q8',
    maxLength: 512,
    aiIndex: 1
  },
  fakespot: {
    id: 'fakespot',
    label: 'Fakespot RoBERTa (balanced)',
    hfId: 'hbhanushali/fakespot-ai-detector-onnx',
    dtype: 'q8',
    maxLength: 512,
    aiIndex: 1
  },
  e5: {
    id: 'e5',
    label: 'E5-Small LoRA (fast)',
    hfId: 'onnx-community/e5-small-lora-ai-generated-detector-ONNX',
    dtype: 'q8',
    maxLength: 512,
    aiIndex: 1
  },
  none: {
    id: 'none',
    label: 'Classifier off (LM only)',
    hfId: null
  }
};

const DEFAULT_MODEL = 'smollm2-pair';
const DEFAULT_CLASSIFIER = 'modernbert';

const loadedLMs = new Map();
const loadingLMs = new Map();
const loadedClassifiers = new Map();
const loadingClassifiers = new Map();

async function getLMBundle(modelKey) {
  const cfg = MODEL_REGISTRY[modelKey] || MODEL_REGISTRY[DEFAULT_MODEL];
  if (loadedLMs.has(cfg.id)) return loadedLMs.get(cfg.id);
  if (loadingLMs.has(cfg.id)) return loadingLMs.get(cfg.id);

  const promise = (async () => {
    const t0 = performance.now();
    console.log(`[lm] Loading ${cfg.label}...`);
    const tokenizer = await AutoTokenizer.from_pretrained(cfg.baseHfId);
    const baseModel = await AutoModelForCausalLM.from_pretrained(cfg.baseHfId, { dtype: cfg.dtype });
    let instructModel = null;
    if (cfg.instructHfId) {
      instructModel = await AutoModelForCausalLM.from_pretrained(cfg.instructHfId, { dtype: cfg.dtype });
    }
    const bundle = { cfg, tokenizer, baseModel, instructModel };
    loadedLMs.set(cfg.id, bundle);
    loadingLMs.delete(cfg.id);
    console.log(`[lm] Loaded ${cfg.id} in ${Math.round(performance.now() - t0)} ms`);
    return bundle;
  })().catch((err) => {
    loadingLMs.delete(cfg.id);
    throw err;
  });

  loadingLMs.set(cfg.id, promise);
  return promise;
}

async function getClassifierBundle(clfKey) {
  const cfg = CLASSIFIER_REGISTRY[clfKey] || CLASSIFIER_REGISTRY[DEFAULT_CLASSIFIER];
  if (!cfg.hfId) return null;
  if (loadedClassifiers.has(cfg.id)) return loadedClassifiers.get(cfg.id);
  if (loadingClassifiers.has(cfg.id)) return loadingClassifiers.get(cfg.id);

  const promise = (async () => {
    const t0 = performance.now();
    console.log(`[clf] Loading ${cfg.label}...`);
    const tokenizer = await AutoTokenizer.from_pretrained(cfg.hfId);
    const model = await AutoModelForSequenceClassification.from_pretrained(cfg.hfId, { dtype: cfg.dtype });
    const bundle = { cfg, tokenizer, model };
    loadedClassifiers.set(cfg.id, bundle);
    loadingClassifiers.delete(cfg.id);
    console.log(`[clf] Loaded ${cfg.id} in ${Math.round(performance.now() - t0)} ms`);
    return bundle;
  })().catch((err) => {
    loadingClassifiers.delete(cfg.id);
    throw err;
  });

  loadingClassifiers.set(cfg.id, promise);
  return promise;
}

const sentenceSegmenter = new Intl.Segmenter('en', { granularity: 'sentence' });

function splitSentencesWithOffsets(text) {
  const raw = [];
  for (const seg of sentenceSegmenter.segment(text)) {
    if (seg.segment.trim().length === 0) continue;
    raw.push({
      index: raw.length,
      start: seg.index,
      end: seg.index + seg.segment.length,
      text: seg.segment,
      wordCount: seg.segment.trim().split(/\s+/).filter(Boolean).length
    });
  }
  if (raw.length === 0 && text.trim().length > 0) {
    raw.push({
      index: 0,
      start: 0,
      end: text.length,
      text,
      wordCount: text.trim().split(/\s+/).filter(Boolean).length
    });
  }
  return raw;
}

function findSentenceIndex(charOffset, sentences) {
  for (let i = 0; i < sentences.length; i++) {
    if (charOffset >= sentences[i].start && charOffset < sentences[i].end) {
      return i;
    }
  }
  if (sentences.length === 0) return 0;
  for (let i = sentences.length - 1; i >= 0; i--) {
    if (charOffset >= sentences[i].start) return i;
  }
  return 0;
}

// Compute exact log-prob, rank, top-5, Fast-DetectGPT analytical curvature, and Binoculars cross-entropy
function scorePosition(baseLogits, instLogits, offset, vocabSize, targetId, tokenizer) {
  let maxVal = -Infinity;
  const topIds = [-1, -1, -1, -1, -1];
  const topVals = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];

  for (let v = 0; v < vocabSize; v++) {
    const val = baseLogits[offset + v];
    if (val > maxVal) maxVal = val;
    if (val > topVals[4]) {
      let pos = 4;
      while (pos > 0 && val > topVals[pos - 1]) {
        topVals[pos] = topVals[pos - 1];
        topIds[pos] = topIds[pos - 1];
        pos--;
      }
      topVals[pos] = val;
      topIds[pos] = v;
    }
  }

  const targetLogit = baseLogits[offset + targetId];
  let sumExp = 0;
  let higherCount = 0;
  for (let v = 0; v < vocabSize; v++) {
    const val = baseLogits[offset + v];
    sumExp += Math.exp(val - maxVal);
    if (val > targetLogit) higherCount++;
  }
  const logZ = maxVal + Math.log(sumExp);
  const logProb = targetLogit - logZ;
  const nll = -logProb;
  const prob = Math.exp(logProb);
  const rank = higherCount + 1;

  // Analytical Fast-DetectGPT conditional curvature moments under observer distribution P_base
  let mu = 0;
  let secondMoment = 0;
  for (let v = 0; v < vocabSize; v++) {
    const lp = baseLogits[offset + v] - logZ;
    const p = Math.exp(lp);
    mu += p * lp;
    secondMoment += p * lp * lp;
  }
  const variance = Math.max(1e-8, secondMoment - mu * mu);
  const curvature = (logProb - mu) / Math.sqrt(variance);

  // Optional Binoculars cross-perplexity H(P_instruct, P_base) = -sum_v P_inst(v) * log P_base(v)
  let ce = null;
  let instNll = null;
  if (instLogits) {
    let instMax = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      const val = instLogits[offset + v];
      if (val > instMax) instMax = val;
    }
    let instSumExp = 0;
    for (let v = 0; v < vocabSize; v++) {
      instSumExp += Math.exp(instLogits[offset + v] - instMax);
    }
    const instLogZ = instMax + Math.log(instSumExp);
    instNll = -(instLogits[offset + targetId] - instLogZ);

    let crossEnt = 0;
    for (let v = 0; v < vocabSize; v++) {
      const pInst = Math.exp(instLogits[offset + v] - instLogZ);
      const lpBase = baseLogits[offset + v] - logZ;
      crossEnt -= pInst * lpBase;
    }
    ce = Math.max(1e-6, crossEnt);
  }

  const topK = [];
  for (let k = 0; k < 5; k++) {
    if (topIds[k] >= 0) {
      let txt = tokenizer.decode([topIds[k]], { skip_special_tokens: false });
      if (txt.includes('\uFFFD')) txt = '[byte]';
      topK.push({
        id: topIds[k],
        text: txt,
        prob: Math.exp(topVals[k] - logZ)
      });
    }
  }

  return { logProb, nll, prob, rank, mu, variance, curvature, ce, instNll, topK };
}

async function classifySnippet(clfBundle, snippet) {
  const { cfg, tokenizer, model } = clfBundle;
  const enc = tokenizer(snippet, { truncation: true, max_length: cfg.maxLength });
  const out = await model(enc);
  const logits = Array.from(out.logits.data);
  const mx = Math.max(...logits);
  const ex = logits.map((v) => Math.exp(v - mx));
  const sum = ex.reduce((a, b) => a + b, 0);
  return ex[cfg.aiIndex] / sum;
}

async function runClassifierAnalysis(clfBundle, normalizedText, sentences) {
  if (!clfBundle) {
    return {
      docAiProb: null,
      sentenceScores: sentences.map(() => ({ aiProb: null, delta: null }))
    };
  }

  // Document score: single pass for <= ~320 words, averaged sliding windows for longer proposals
  const words = normalizedText.trim().split(/\s+/).filter(Boolean);
  let docAiProb;
  if (words.length <= 320) {
    docAiProb = await classifySnippet(clfBundle, normalizedText);
  } else {
    const winWords = 260;
    const stepWords = 180;
    const probs = [];
    for (let start = 0; start < words.length; start += stepWords) {
      const chunk = words.slice(start, start + winWords).join(' ');
      if (chunk.trim().length > 20) {
        probs.push(await classifySnippet(clfBundle, chunk));
      }
      if (start + winWords >= words.length) break;
    }
    docAiProb = probs.length > 0 ? probs.reduce((a, b) => a + b, 0) / probs.length : null;
  }

  // Per-sentence scoring + Leave-One-Sentence-Out causal attribution for short/medium drafts
  const n = sentences.length;
  const sentenceScores = new Array(n);

  if (n === 1) {
    sentenceScores[0] = { aiProb: docAiProb, delta: 0 };
  } else if (n <= 10) {
    for (let i = 0; i < n; i++) {
      const sentProb = await classifySnippet(clfBundle, sentences[i].text.trim());
      const withoutText = sentences
        .filter((_, idx) => idx !== i)
        .map((s) => s.text.trim())
        .join(' ');
      const withoutProb = withoutText.length > 0 ? await classifySnippet(clfBundle, withoutText) : docAiProb;
      sentenceScores[i] = {
        aiProb: sentProb,
        delta: docAiProb - withoutProb
      };
    }
  } else if (n <= 24) {
    for (let i = 0; i < n; i++) {
      const sentProb = await classifySnippet(clfBundle, sentences[i].text.trim());
      sentenceScores[i] = { aiProb: sentProb, delta: null };
    }
  } else {
    // For very long proposals (>24 sentences), score sliding 3-sentence groups so real-time stays fast
    const groupSize = 3;
    for (let i = 0; i < n; i += groupSize) {
      const groupText = sentences
        .slice(i, i + groupSize)
        .map((s) => s.text.trim())
        .join(' ');
      const groupProb = await classifySnippet(clfBundle, groupText);
      for (let j = i; j < Math.min(n, i + groupSize); j++) {
        sentenceScores[j] = { aiProb: groupProb, delta: null };
      }
    }
  }

  return { docAiProb, sentenceScores };
}

async function analyzeText(text, modelKey, clfKey) {
  const startMs = performance.now();
  const lmBundle = await getLMBundle(modelKey);
  const clfBundle = await getClassifierBundle(clfKey);
  const { cfg, tokenizer, baseModel, instructModel } = lmBundle;

  const normalizedText = text.replace(/\r\n/g, '\n');
  const sentences = splitSentencesWithOffsets(normalizedText);
  const stylometry = analyzeStylometry(normalizedText, sentences);

  const encoded = tokenizer(normalizedText);
  const rawIds = Array.from(encoded.input_ids.data, Number);

  if (rawIds.length === 0) {
    return {
      model: cfg.id,
      modelLabel: cfg.label,
      supportsBinoculars: cfg.supportsBinoculars,
      classifier: clfBundle ? clfBundle.cfg.id : 'none',
      classifierLabel: clfBundle ? clfBundle.cfg.label : 'Off',
      elapsedMs: Math.round(performance.now() - startMs),
      tokens: [],
      sentences: [],
      metrics: null,
      stylometry
    };
  }

  const totalLen = rawIds.length;
  const maxLen = cfg.maxContext;
  const stride = cfg.stride;

  const perRawToken = new Array(rawIds.length);
  perRawToken[0] = {
    id: rawIds[0],
    logProb: 0,
    nll: 0,
    prob: 1,
    rank: 1,
    mu: 0,
    variance: 0,
    curvature: 0,
    ce: null,
    instNll: null,
    topK: []
  };
  let prevEnd = 0;

  for (let beginLoc = 0; beginLoc < totalLen; beginLoc += stride) {
    const endLoc = Math.min(beginLoc + maxLen, totalLen);
    const windowIds = rawIds.slice(beginLoc, endLoc);
    const winLen = windowIds.length;
    if (winLen < 2) break;

    const input_ids = new Tensor(
      'int64',
      BigInt64Array.from(windowIds, (id) => BigInt(id)),
      [1, winLen]
    );
    const attention_mask = new Tensor(
      'int64',
      BigInt64Array.from({ length: winLen }, () => 1n),
      [1, winLen]
    );
    const position_ids = new Tensor(
      'int64',
      BigInt64Array.from({ length: winLen }, (_, i) => BigInt(i)),
      [1, winLen]
    );

    const modelInputs = { input_ids, attention_mask, position_ids };
    const [outBase, outInst] = instructModel
      ? await Promise.all([baseModel(modelInputs), instructModel(modelInputs)])
      : [await baseModel(modelInputs), null];

    const vocabSize = outBase.logits.dims[2];
    const baseData = outBase.logits.data;
    const instData = outInst ? outInst.logits.data : null;

    const scoreStart = Math.max(1, prevEnd);
    for (let pos = scoreStart; pos < endLoc; pos++) {
      const localPos = pos - beginLoc;
      const offset = (localPos - 1) * vocabSize;
      const targetId = rawIds[pos];
      perRawToken[pos] = {
        id: targetId,
        ...scorePosition(baseData, instData, offset, vocabSize, targetId, tokenizer)
      };
    }

    prevEnd = endLoc;
    if (endLoc === totalLen) break;
  }

  // Run supervised classifier analysis (doc + per-sentence / LOSO attribution)
  const clfResult = await runClassifierAnalysis(clfBundle, normalizedText, sentences);

  // Merge multi-byte UTF-8 BPE byte tokens cleanly using exact chain-rule sums
  const tokens = [];
  let charCursor = 0;
  let pendingIds = [];
  let pendingStartIdx = 0;

  for (let i = 0; i < rawIds.length; i++) {
    pendingIds.push(rawIds[i]);
    const decoded = tokenizer.decode(pendingIds, { skip_special_tokens: false });

    const hasReplacement = decoded.includes('\uFFFD');
    if (hasReplacement && i < rawIds.length - 1 && pendingIds.length < 4) {
      continue;
    }

    const firstRaw = perRawToken[pendingStartIdx];
    let combinedNll = 0;
    let combinedMu = 0;
    let combinedVar = 0;
    let combinedCe = 0;
    let combinedInstNll = 0;
    let hasBino = true;

    for (let j = pendingStartIdx; j <= i; j++) {
      const r = perRawToken[j];
      combinedNll += r.nll;
      combinedMu += r.mu;
      combinedVar += r.variance;
      if (r.ce != null) {
        combinedCe += r.ce;
        combinedInstNll += r.instNll ?? 0;
      } else {
        hasBino = false;
      }
    }

    const isFirst = pendingStartIdx === 0;
    const prob = Math.exp(-combinedNll);
    const bits = combinedNll / Math.LN2;
    const perplexity = Math.exp(combinedNll);
    const curvature = !isFirst && combinedVar > 0 ? (-combinedNll - combinedMu) / Math.sqrt(combinedVar) : 0;
    const binoRatio = !isFirst && hasBino && combinedCe > 0 ? combinedNll / combinedCe : null;

    const matchPos = normalizedText.indexOf(decoded, Math.max(0, charCursor - 2));
    const tokOffset = matchPos >= 0 && matchPos - charCursor <= 12 ? matchPos : charCursor;
    const sentenceIndex = findSentenceIndex(tokOffset, sentences);
    charCursor = tokOffset + decoded.length;

    tokens.push({
      id: firstRaw.id,
      text: decoded,
      isFirst,
      nll: combinedNll,
      bits,
      perplexity,
      prob,
      rank: firstRaw.rank,
      mu: combinedMu,
      variance: combinedVar,
      curvature,
      ce: hasBino ? combinedCe : null,
      instNll: hasBino ? combinedInstNll : null,
      binoRatio,
      topK: firstRaw.topK,
      sentenceIndex
    });

    pendingIds = [];
    pendingStartIdx = i + 1;
  }

  // Aggregate document and per-sentence metrics (skip token 0)
  const scoredTokens = tokens.filter((t) => !t.isFirst);
  let totalNll = 0;
  let totalInstNll = 0;
  let totalCe = 0;
  let totalDiff = 0;
  let totalVar = 0;
  let binoCount = 0;
  let top10Count = 0;

  for (const t of scoredTokens) {
    totalNll += t.nll;
    totalDiff += -t.nll - t.mu;
    totalVar += t.variance;
    if (t.rank <= 10) top10Count += 1;
    if (t.ce != null) {
      totalCe += t.ce;
      totalInstNll += t.instNll ?? 0;
      binoCount += 1;
    }
  }

  const docPerplexity = scoredTokens.length > 0 ? Math.exp(totalNll / scoredTokens.length) : null;
  const docInstructPerplexity = binoCount > 0 ? Math.exp(totalInstNll / binoCount) : null;
  const docCurvature = totalVar > 0 ? totalDiff / Math.sqrt(totalVar) : null;
  const docBinoculars = binoCount > 0 && totalCe > 0 ? totalNll / totalCe : null;
  const top10Ratio = scoredTokens.length > 0 ? top10Count / scoredTokens.length : null;

  const sentBuckets = sentences.map((s) => ({
    index: s.index,
    wordCount: s.wordCount,
    nllSum: 0,
    diffSum: 0,
    varSum: 0,
    ceSum: 0,
    binoTokens: 0,
    tokenCount: 0
  }));

  for (const tok of scoredTokens) {
    const b = sentBuckets[tok.sentenceIndex];
    if (b) {
      b.nllSum += tok.nll;
      b.diffSum += -tok.nll - tok.mu;
      b.varSum += tok.variance;
      if (tok.ce != null) {
        b.ceSum += tok.ce;
        b.binoTokens += 1;
      }
      b.tokenCount += 1;
    }
  }

  const sentenceSummaries = sentBuckets.map((b, idx) => {
    const clfSent = clfResult.sentenceScores[idx] || { aiProb: null, delta: null };
    return {
      index: b.index,
      wordCount: b.wordCount,
      tokenCount: b.tokenCount,
      perplexity: b.tokenCount > 0 ? Math.exp(b.nllSum / b.tokenCount) : null,
      curvature: b.varSum > 0 ? b.diffSum / Math.sqrt(b.varSum) : null,
      binoRatio: b.binoTokens > 0 && b.ceSum > 0 ? b.nllSum / b.ceSum : null,
      classifierAiProb: clfSent.aiProb,
      classifierDelta: clfSent.delta
    };
  });

  const validSentPpls = sentenceSummaries
    .map((s) => s.perplexity)
    .filter((v) => v != null && Number.isFinite(v));

  let burstiness = null;
  if (validSentPpls.length >= 2) {
    const mean = validSentPpls.reduce((a, b) => a + b, 0) / validSentPpls.length;
    const variance = validSentPpls.reduce((acc, v) => acc + (v - mean) ** 2, 0) / validSentPpls.length;
    burstiness = Math.sqrt(variance);
  } else if (scoredTokens.length >= 2) {
    const vals = scoredTokens.map((t) => Math.min(t.perplexity, 500));
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance = vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / vals.length;
    burstiness = Math.sqrt(variance);
  }

  let sentenceLengthStd = null;
  if (sentenceSummaries.length >= 2) {
    const lens = sentenceSummaries.map((s) => s.wordCount);
    const mean = lens.reduce((a, b) => a + b, 0) / lens.length;
    const variance = lens.reduce((acc, v) => acc + (v - mean) ** 2, 0) / lens.length;
    sentenceLengthStd = Math.sqrt(variance);
  }

  // Strip internal raw math fields from tokens payload to keep JSON compact
  const cleanTokens = tokens.map(({ mu, variance, ce, instNll, ...rest }) => rest);

  return {
    model: cfg.id,
    modelLabel: cfg.label,
    supportsBinoculars: cfg.supportsBinoculars,
    classifier: clfBundle ? clfBundle.cfg.id : 'none',
    classifierLabel: clfBundle ? clfBundle.cfg.label : 'Off',
    elapsedMs: Math.round(performance.now() - startMs),
    tokens: cleanTokens,
    sentences: sentenceSummaries,
    metrics: {
      perplexity: docPerplexity,
      instructPerplexity: docInstructPerplexity,
      burstiness,
      curvature: docCurvature,
      binoculars: docBinoculars,
      classifierAiProb: clfResult.docAiProb,
      top10Ratio,
      sentenceLengthStd,
      tokenCount: tokens.length,
      sentenceCount: sentenceSummaries.length
    },
    stylometry
  };
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml'
};

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body)
  });
  res.end(body);
}

async function readBody(req) {
  const chunks = [];
  let total = 0;
  for await (const chunk of req) {
    total += chunk.length;
    if (total > 250_000) {
      throw new Error('Input text is too large (limit ~250 KB).');
    }
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${HOST}:${PORT}`);

    if (req.method === 'GET' && url.pathname === '/api/models') {
      return sendJson(res, 200, {
        defaultModel: DEFAULT_MODEL,
        defaultClassifier: DEFAULT_CLASSIFIER,
        models: Object.values(MODEL_REGISTRY).map((m) => ({
          id: m.id,
          label: m.label,
          supportsBinoculars: m.supportsBinoculars,
          loaded: loadedLMs.has(m.id)
        })),
        classifiers: Object.values(CLASSIFIER_REGISTRY).map((c) => ({
          id: c.id,
          label: c.label,
          loaded: c.hfId ? loadedClassifiers.has(c.id) : true
        }))
      });
    }

    if (req.method === 'POST' && url.pathname === '/api/analyze') {
      const raw = await readBody(req);
      let body;
      try {
        body = JSON.parse(raw);
      } catch {
        return sendJson(res, 400, { error: 'Invalid JSON request body.' });
      }
      const text = typeof body.text === 'string' ? body.text : '';
      const model = typeof body.model === 'string' ? body.model : DEFAULT_MODEL;
      const classifier = typeof body.classifier === 'string' ? body.classifier : DEFAULT_CLASSIFIER;
      const result = await analyzeText(text, model, classifier);
      return sendJson(res, 200, result);
    }

    if (req.method === 'GET') {
      const reqPath = url.pathname === '/' ? '/index.html' : url.pathname;
      const safePath = path.normalize(reqPath).replace(/^(\.\.[/\\])+/, '');
      const fullPath = path.join(PUBLIC_DIR, safePath);
      if (!fullPath.startsWith(PUBLIC_DIR)) {
        res.writeHead(403);
        return res.end('Forbidden');
      }
      try {
        const content = await fs.readFile(fullPath);
        const ext = path.extname(fullPath);
        res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
        return res.end(content);
      } catch {
        res.writeHead(404);
        return res.end('Not found');
      }
    }

    res.writeHead(405);
    res.end('Method not allowed');
  } catch (err) {
    console.error('[server error]', err);
    sendJson(res, 500, { error: err.message || 'Internal server error' });
  }
});

server.listen(PORT, HOST, () => {
  console.log(`Perplexity Lens v2 running at http://${HOST}:${PORT}`);
  // Pre-warm default LM pair and classifier in parallel so first request is instant
  Promise.all([
    getLMBundle(DEFAULT_MODEL),
    getClassifierBundle(DEFAULT_CLASSIFIER)
  ]).catch((err) => {
    console.error('[prewarm failed]', err);
  });
});
