const STOPWORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'have', 'will', 'would',
  'could', 'should', 'must', 'might', 'into', 'onto', 'over', 'under', 'about',
  'through', 'between', 'while', 'where', 'when', 'what', 'which', 'their', 'there',
  'these', 'those', 'they', 'them', 'your', 'ours', 'been', 'being', 'were', 'also',
  'than', 'then', 'only', 'just', 'more', 'most', 'some', 'such', 'each', 'other',
  'both', 'whether', 'because', 'after', 'before', 'during', 'without', 'within',
  'along', 'across', 'around', 'against', 'among', 'until', 'since', 'cannot'
]);

const MODALS = new Set(['should', 'could', 'would', 'must', 'may', 'might', 'can', 'will']);

const STOCK_PHRASES = [
  'furthermore', 'moreover', 'additionally', 'consequently', 'thereby',
  'leveraging', 'leverage', 'streamline', 'robust', 'comprehensive',
  'pivotal', 'holistic', 'delve', 'underscore', 'foster', 'seamless',
  'it is important to note', 'it is worth noting', 'in conclusion',
  'in summary', 'play a crucial role', 'plays a crucial role',
  'not only', 'operational resilience', 'ensure long-term', 'proactively'
];

// Detects [1-4 word subject] + [modal verb] near the start of a sentence
const MODAL_OPEN_RE = /^[A-Z][a-zA-Z0-9’'-]*(?:\s+[a-zA-Z0-9’'-]+){0,3}\s+(should|could|would|must|may|might|can|will)\b/;
const TRIAD_RE = /\b[a-zA-Z0-9-]+\s*,\s+[a-zA-Z0-9-]+\s*,\s+(?:and|or)\s+[a-zA-Z0-9-]+\b/g;
const TRIAD_TEST_RE = /\b[a-zA-Z0-9-]+\s*,\s+[a-zA-Z0-9-]+\s*,\s+(?:and|or)\s+[a-zA-Z0-9-]+\b/;
const PASSIVE_RE = /\b(?:is|are|was|were|be|been|being)\s+[a-z]{3,}(?:ed|en|wn|lt|nt|pt)\b/gi;

export function analyzeStylometry(text, sentences) {
  const trimmed = text.trim();
  const words = trimmed ? trimmed.split(/\s+/).filter(Boolean) : [];
  const wordCount = words.length;
  const sentCount = sentences.length;

  if (wordCount === 0) {
    return {
      wordCount: 0,
      sentenceCount: 0,
      summary: null,
      findings: []
    };
  }

  // 1. Sentence length variance / CV
  const lengths = sentences.map((s) => s.wordCount);
  const meanLen = lengths.reduce((a, b) => a + b, 0) / Math.max(1, lengths.length);
  const lenVar = lengths.reduce((acc, v) => acc + (v - meanLen) ** 2, 0) / Math.max(1, lengths.length);
  const lenStd = Math.sqrt(lenVar);
  const lenCv = meanLen > 0 ? lenStd / meanLen : 0;
  const minLen = Math.min(...lengths);
  const maxLen = Math.max(...lengths);

  // 2. Modal-led sentence skeleton streaks
  const modalIndices = [];
  let maxModalStreak = 0;
  let curStreak = 0;
  const firstWordCounts = new Map();

  sentences.forEach((s, idx) => {
    const clean = s.text.trim();
    if (MODAL_OPEN_RE.test(clean)) {
      modalIndices.push(idx);
      curStreak += 1;
      if (curStreak > maxModalStreak) maxModalStreak = curStreak;
    } else {
      curStreak = 0;
    }
    const firstWord = (clean.match(/^[A-Za-z]+/) || [''])[0].toLowerCase();
    if (firstWord) {
      firstWordCounts.set(firstWord, (firstWordCounts.get(firstWord) || 0) + 1);
    }
  });

  const modalRatio = sentCount > 0 ? modalIndices.length / sentCount : 0;

  // 3. Content-word lexical reuse
  const contentWords = (trimmed.toLowerCase().match(/[a-z]{4,}/g) || []).filter((w) => !STOPWORDS.has(w));
  const uniqueContent = new Set(contentWords);
  const contentReuse = contentWords.length > 0 ? 1 - uniqueContent.size / contentWords.length : 0;

  // 4. Stock AI phrases, triads, and passive constructions
  const lower = trimmed.toLowerCase();
  const matchedPhrases = [];
  for (const phrase of STOCK_PHRASES) {
    const re = new RegExp(`\\b${phrase.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i');
    if (re.test(lower)) matchedPhrases.push(phrase);
  }

  const triadMatches = trimmed.match(TRIAD_RE) || [];
  const passiveMatches = trimmed.match(PASSIVE_RE) || [];
  const passivePerSent = sentCount > 0 ? passiveMatches.length / sentCount : 0;

  // 5. Build explainable diagnostic findings
  const findings = [];

  if (wordCount < 150) {
    findings.push({
      id: 'short-text',
      severity: 'medium',
      label: 'Short snippet instability',
      metric: `${wordCount} words`,
      detail: 'Commercial ensemble checkers generally need 150+ words to stabilize; shorter blocks often snap abruptly between 0% and 100%.',
      sentenceIndices: []
    });
  }

  if (sentCount >= 3 && (maxModalStreak >= 3 || modalRatio >= 0.6)) {
    findings.push({
      id: 'modal-cadence',
      severity: 'high',
      label: 'Repeated modal sentence skeleton',
      metric: `${modalIndices.length} of ${sentCount} sentences`,
      detail: 'Consecutive sentences opening with [Subject] + should/could/would/must create a uniform policy cadence that sequence classifiers strongly associate with LLM prose.',
      sentenceIndices: modalIndices
    });
  } else if (sentCount >= 2 && modalRatio >= 0.5) {
    findings.push({
      id: 'modal-cadence',
      severity: 'medium',
      label: 'Modal-heavy openings',
      metric: `${modalIndices.length} of ${sentCount} sentences`,
      detail: 'Half or more of sentences follow a subject + modal verb opening. Varying sentence entry points breaks up rhythmic predictability.',
      sentenceIndices: modalIndices
    });
  }

  if (sentCount >= 3) {
    if (lenCv < 0.25) {
      findings.push({
        id: 'length-uniformity',
        severity: 'high',
        label: 'Uniform sentence lengths',
        metric: `${minLen}-${maxLen} words (CV ${lenCv.toFixed(2)})`,
        detail: 'Sentence lengths stay tightly clustered around the mean. Mixing short direct sentences with longer explanatory ones raises structural burstiness.',
        sentenceIndices: []
      });
    } else if (lenCv >= 0.42) {
      findings.push({
        id: 'length-uniformity',
        severity: 'ok',
        label: 'Natural length variation',
        metric: `${minLen}-${maxLen} words (CV ${lenCv.toFixed(2)})`,
        detail: 'Strong contrast between short and long sentences gives high structural burstiness.',
        sentenceIndices: []
      });
    }
  }

  if (matchedPhrases.length > 0) {
    findings.push({
      id: 'stock-phrases',
      severity: matchedPhrases.length >= 3 ? 'high' : 'medium',
      label: 'High-frequency LLM transitions or buzzwords',
      metric: `${matchedPhrases.length} matched`,
      detail: `Contains phrasing heavily over-represented in LLM drafts: ${matchedPhrases.slice(0, 6).join(', ')}.`,
      sentenceIndices: sentences
        .map((s, idx) => (matchedPhrases.some((p) => s.text.toLowerCase().includes(p)) ? idx : -1))
        .filter((idx) => idx >= 0)
    });
  }

  if (triadMatches.length >= 1 && (triadMatches.length / Math.max(1, sentCount)) >= 0.25) {
    findings.push({
      id: 'triads',
      severity: 'medium',
      label: 'Parallel three-item lists',
      metric: `${triadMatches.length} triad${triadMatches.length === 1 ? '' : 's'}`,
      detail: `Neatly balanced "A, B, and C" noun triads (${triadMatches.slice(0, 2).join('; ')}) are a frequent stylistic tell in AI-polished summaries.`,
      sentenceIndices: sentences
        .map((s, idx) => (TRIAD_TEST_RE.test(s.text) ? idx : -1))
        .filter((idx) => idx >= 0)
    });
  }

  if (contentWords.length >= 25 && contentReuse < 0.14) {
    findings.push({
      id: 'low-reuse',
      severity: 'medium',
      label: 'Very low content-word repetition',
      metric: `${Math.round(contentReuse * 100)}% reuse`,
      detail: 'Almost every content word is swapped for a fresh synonym across sentences, a signature of heavily compressed or LLM-edited prose.',
      sentenceIndices: []
    });
  }

  if (passivePerSent >= 0.6 && sentCount >= 3) {
    findings.push({
      id: 'passive-voice',
      severity: 'medium',
      label: 'Dense passive constructions',
      metric: `${passiveMatches.length} instances`,
      detail: 'High passive-voice density flattens syntax and lowers predictability variance; active verbs naming concrete actors read more distinctly.',
      sentenceIndices: []
    });
  }

  if (findings.length === 0) {
    findings.push({
      id: 'clean',
      severity: 'ok',
      label: 'No strong structural flags',
      metric: `${sentCount} sentences`,
      detail: 'Sentence openings, length spread, and phrasing do not show obvious formulaic patterns.',
      sentenceIndices: []
    });
  }

  return {
    wordCount,
    sentenceCount: sentCount,
    summary: {
      lengthCv: lenCv,
      minLen,
      maxLen,
      modalOpenerRatio: modalRatio,
      maxModalStreak,
      contentReuseRatio: contentReuse,
      stockPhraseCount: matchedPhrases.length,
      triadCount: triadMatches.length,
      passiveCount: passiveMatches.length
    },
    findings
  };
}
