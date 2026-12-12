import re
from typing import Any

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
    "could", "should", "must", "might", "into", "onto", "over", "under", "about",
    "through", "between", "while", "where", "when", "what", "which", "their", "there",
    "these", "those", "they", "them", "your", "ours", "been", "being", "were", "also",
    "than", "then", "only", "just", "more", "most", "some", "such", "each", "other",
    "both", "whether", "because", "after", "before", "during", "without", "within",
    "along", "across", "around", "against", "among", "until", "since", "cannot",
}

STOCK_PHRASES = [
    "furthermore", "moreover", "additionally", "consequently", "thereby",
    "leveraging", "leverage", "streamline", "robust", "comprehensive",
    "pivotal", "holistic", "delve", "underscore", "foster", "seamless",
    "it is important to note", "it is worth noting", "in conclusion",
    "in summary", "play a crucial role", "plays a crucial role",
    "not only", "operational resilience", "ensure long-term", "proactively",
]

# Matches 1-4 word opening subject followed by a modal verb
MODAL_OPEN_RE = re.compile(
    r"^[A-Z][a-zA-Z0-9’'-]*(?:\s+[a-zA-Z0-9’'-]+){0,3}\s+(?:should|could|would|must|may|might|can|will)\b"
)
TRIAD_RE = re.compile(
    r"\b[a-zA-Z0-9-]+\s*,\s+[a-zA-Z0-9-]+\s*,\s+(?:and|or)\s+[a-zA-Z0-9-]+\b"
)
PASSIVE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+[a-z]{3,}(?:ed|en|wn|lt|nt|pt)\b",
    re.IGNORECASE,
)


def split_sentences_with_offsets(text: str) -> list[dict[str, Any]]:
    # Preserve exact character offsets across punctuation and paragraph breaks
    raw: list[dict[str, Any]] = []
    pattern = re.compile(r"[^.!?\n]+(?:[.!?]+(?=\s|$)|(?=\n|$))")
    for m in pattern.finditer(text):
        seg = m.group(0)
        if not seg.strip():
            continue
        raw.append(
            {
                "index": len(raw),
                "start": m.start(),
                "end": m.end(),
                "text": seg,
                "wordCount": len(seg.strip().split()),
            }
        )
    if not raw and text.strip():
        raw.append(
            {
                "index": 0,
                "start": 0,
                "end": len(text),
                "text": text,
                "wordCount": len(text.strip().split()),
            }
        )
    return raw


def analyze_stylometry(text: str, sentences: list[dict[str, Any]]) -> dict[str, Any]:
    trimmed = text.strip()
    words = trimmed.split() if trimmed else []
    word_count = len(words)
    sent_count = len(sentences)

    if word_count == 0:
        return {"wordCount": 0, "sentenceCount": 0, "summary": None, "findings": []}

    lengths = [s["wordCount"] for s in sentences]
    mean_len = sum(lengths) / max(1, len(lengths))
    len_var = sum((v - mean_len) ** 2 for v in lengths) / max(1, len(lengths))
    len_std = len_var ** 0.5
    len_cv = (len_std / mean_len) if mean_len > 0 else 0.0
    min_len = min(lengths)
    max_len = max(lengths)

    modal_indices: list[int] = []
    max_modal_streak = 0
    cur_streak = 0
    for idx, s in enumerate(sentences):
        if MODAL_OPEN_RE.search(s["text"].strip()):
            modal_indices.append(idx)
            cur_streak += 1
            max_modal_streak = max(max_modal_streak, cur_streak)
        else:
            cur_streak = 0

    modal_ratio = len(modal_indices) / sent_count if sent_count > 0 else 0.0

    content_words = [
        w for w in re.findall(r"[a-z]{4,}", trimmed.lower()) if w not in STOPWORDS
    ]
    unique_content = set(content_words)
    content_reuse = (
        1.0 - len(unique_content) / len(content_words) if content_words else 0.0
    )

    lower = trimmed.lower()
    matched_phrases = [
        p for p in STOCK_PHRASES if re.search(rf"\b{re.escape(p)}\b", lower)
    ]
    triad_matches = TRIAD_RE.findall(trimmed)
    passive_matches = PASSIVE_RE.findall(trimmed)
    passive_per_sent = len(passive_matches) / sent_count if sent_count > 0 else 0.0

    findings: list[dict[str, Any]] = []

    if word_count < 150:
        findings.append(
            {
                "id": "short-text",
                "severity": "medium",
                "label": "Short snippet instability",
                "metric": f"{word_count} words",
                "detail": "Commercial ensemble checkers generally need 150+ words to stabilize; shorter blocks often snap abruptly between 0% and 100%.",
                "sentenceIndices": [],
            }
        )

    if sent_count >= 3 and (max_modal_streak >= 3 or modal_ratio >= 0.6):
        findings.append(
            {
                "id": "modal-cadence",
                "severity": "high",
                "label": "Repeated modal sentence skeleton",
                "metric": f"{len(modal_indices)} of {sent_count} sentences",
                "detail": "Consecutive sentences opening with [Subject] + should/could/would/must create a uniform policy cadence that sequence classifiers strongly associate with LLM prose.",
                "sentenceIndices": modal_indices,
            }
        )
    elif sent_count >= 2 and modal_ratio >= 0.5:
        findings.append(
            {
                "id": "modal-cadence",
                "severity": "medium",
                "label": "Modal-heavy openings",
                "metric": f"{len(modal_indices)} of {sent_count} sentences",
                "detail": "Half or more of sentences follow a subject + modal verb opening. Varying sentence entry points breaks up rhythmic predictability.",
                "sentenceIndices": modal_indices,
            }
        )

    if sent_count >= 3:
        if len_cv < 0.25:
            findings.append(
                {
                    "id": "length-uniformity",
                    "severity": "high",
                    "label": "Uniform sentence lengths",
                    "metric": f"{min_len}-{max_len} words (CV {len_cv:.2f})",
                    "detail": "Sentence lengths stay tightly clustered around the mean. Mixing short direct sentences with longer explanatory ones raises structural burstiness.",
                    "sentenceIndices": [],
                }
            )
        elif len_cv >= 0.42:
            findings.append(
                {
                    "id": "length-uniformity",
                    "severity": "ok",
                    "label": "Natural length variation",
                    "metric": f"{min_len}-{max_len} words (CV {len_cv:.2f})",
                    "detail": "Strong contrast between short and long sentences gives high structural burstiness.",
                    "sentenceIndices": [],
                }
            )

    if matched_phrases:
        findings.append(
            {
                "id": "stock-phrases",
                "severity": "high" if len(matched_phrases) >= 3 else "medium",
                "label": "High-frequency LLM transitions or buzzwords",
                "metric": f"{len(matched_phrases)} matched",
                "detail": f"Contains phrasing heavily over-represented in LLM drafts: {', '.join(matched_phrases[:6])}.",
                "sentenceIndices": [
                    idx
                    for idx, s in enumerate(sentences)
                    if any(p in s["text"].lower() for p in matched_phrases)
                ],
            }
        )

    if triad_matches and (len(triad_matches) / max(1, sent_count)) >= 0.25:
        findings.append(
            {
                "id": "triads",
                "severity": "medium",
                "label": "Parallel three-item lists",
                "metric": f"{len(triad_matches)} triad{'s' if len(triad_matches) != 1 else ''}",
                "detail": f'Neatly balanced "A, B, and C" noun triads ({"; ".join(triad_matches[:2])}) are a frequent stylistic tell in AI-polished summaries.',
                "sentenceIndices": [
                    idx for idx, s in enumerate(sentences) if TRIAD_RE.search(s["text"])
                ],
            }
        )

    if len(content_words) >= 25 and content_reuse < 0.14:
        findings.append(
            {
                "id": "low-reuse",
                "severity": "medium",
                "label": "Very low content-word repetition",
                "metric": f"{round(content_reuse * 100)}% reuse",
                "detail": "Almost every content word is swapped for a fresh synonym across sentences, a signature of heavily compressed or LLM-edited prose.",
                "sentenceIndices": [],
            }
        )

    if passive_per_sent >= 0.6 and sent_count >= 3:
        findings.append(
            {
                "id": "passive-voice",
                "severity": "medium",
                "label": "Dense passive constructions",
                "metric": f"{len(passive_matches)} instances",
                "detail": "High passive-voice density flattens syntax and lowers predictability variance; active verbs naming concrete actors read more distinctly.",
                "sentenceIndices": [],
            }
        )

    if not findings:
        findings.append(
            {
                "id": "clean",
                "severity": "ok",
                "label": "No strong structural flags",
                "metric": f"{sent_count} sentences",
                "detail": "Sentence openings, length spread, and phrasing do not show obvious formulaic patterns.",
                "sentenceIndices": [],
            }
        )

    return {
        "wordCount": word_count,
        "sentenceCount": sent_count,
        "summary": {
            "lengthCv": len_cv,
            "minLen": min_len,
            "maxLen": max_len,
            "modalOpenerRatio": modal_ratio,
            "maxModalStreak": max_modal_streak,
            "contentReuseRatio": content_reuse,
            "stockPhraseCount": len(matched_phrases),
            "triadCount": len(triad_matches),
            "passiveCount": len(passive_matches),
        },
        "findings": findings,
    }
