import gc
import math
import os
import threading
import time
import traceback
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
)

from stylometry import analyze_stylometry, split_sentences_with_offsets


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = select_device()
LM_DTYPE = torch.bfloat16 if DEVICE.type in ("mps", "cuda") else torch.float32


class DesklibAIDetectionModel(PreTrainedModel):
    """Exact architecture for desklib/ai-text-detector-v1.01 (DeBERTa-v3-large + mean pool)."""

    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.init_weights()

    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_emb = torch.sum(last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        pooled = sum_emb / sum_mask
        logits = self.classifier(pooled)
        return {"logits": logits}


MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen2.5-7b-pair": {
        "id": "qwen2.5-7b-pair",
        "label": "Qwen2.5-7B (Base + Instruct, M4 Pro)",
        "base_hf_id": "Qwen/Qwen2.5-7B",
        "instruct_hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "max_context": 2048,
        "stride": 1024,
        "supports_binoculars": True,
    },
    "qwen2.5-3b-pair": {
        "id": "qwen2.5-3b-pair",
        "label": "Qwen2.5-3B (Base + Instruct, fast)",
        "base_hf_id": "Qwen/Qwen2.5-3B",
        "instruct_hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "max_context": 2048,
        "stride": 1024,
        "supports_binoculars": True,
    },
    "falcon-7b-pair": {
        "id": "falcon-7b-pair",
        "label": "Falcon-7B (Paper-spec Binoculars)",
        "base_hf_id": "tiiuae/falcon-7b",
        "instruct_hf_id": "tiiuae/falcon-7b-instruct",
        "max_context": 1536,
        "stride": 768,
        "supports_binoculars": True,
    },
    "gpt2": {
        "id": "gpt2",
        "label": "GPT-2 (124M, classic baseline)",
        "base_hf_id": "openai-community/gpt2",
        "instruct_hf_id": None,
        "max_context": 1024,
        "stride": 512,
        "supports_binoculars": False,
    },
}

CLASSIFIER_REGISTRY: dict[str, dict[str, Any]] = {
    "ensemble": {
        "id": "ensemble",
        "label": "3-Model Ensemble (Desklib + ModernBERT + Fakespot)",
        "members": ["desklib", "modernbert", "fakespot"],
    },
    "desklib": {
        "id": "desklib",
        "label": "Desklib DeBERTa-v3-large (RAID #1)",
        "hf_id": "desklib/ai-text-detector-v1.01",
        "kind": "desklib",
        "max_length": 768,
    },
    "modernbert": {
        "id": "modernbert",
        "label": "ModernBERT AI detector (strict)",
        "hf_id": "AICodexLab/answerdotai-ModernBERT-base-ai-detector",
        "kind": "seqclf",
        "ai_index": 1,
        "max_length": 1024,
    },
    "fakespot": {
        "id": "fakespot",
        "label": "Fakespot RoBERTa (balanced)",
        "hf_id": "fakespot-ai/roberta-base-ai-text-detection-v1",
        "kind": "seqclf",
        "ai_index": 1,
        "max_length": 512,
    },
    "none": {
        "id": "none",
        "label": "Classifier off (LM only)",
        "hf_id": None,
    },
}

DEFAULT_MODEL = os.environ.get("DEFAULT_LM", "qwen2.5-7b-pair")
DEFAULT_CLASSIFIER = os.environ.get("DEFAULT_CLASSIFIER", "desklib")

# Keep at most 1 heavy LM pair resident so switching 7B pairs stays well inside 64 GB
_active_lm_key: Optional[str] = None
_active_lm_bundle: Optional[dict[str, Any]] = None
_loaded_classifiers: dict[str, dict[str, Any]] = {}
_mps_lock = threading.Lock()


def _clear_device_cache() -> None:
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    elif DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def get_lm_bundle(model_key: str) -> dict[str, Any]:
    global _active_lm_key, _active_lm_bundle
    cfg = MODEL_REGISTRY.get(model_key) or MODEL_REGISTRY[DEFAULT_MODEL]
    if _active_lm_key == cfg["id"] and _active_lm_bundle is not None:
        return _active_lm_bundle

    if _active_lm_bundle is not None:
        print(f"[lm] Unloading {_active_lm_key} before loading {cfg['id']}...")
        _active_lm_bundle = None
        _active_lm_key = None
        _clear_device_cache()

    t0 = time.perf_counter()
    print(f"[lm] Loading {cfg['label']} on {DEVICE} ({LM_DTYPE})...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_hf_id"])
    # low_cpu_mem_usage=False avoids transformers/accelerate meta-tensor errors on .to(mps)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["base_hf_id"],
        torch_dtype=LM_DTYPE,
        low_cpu_mem_usage=False,
    ).to(DEVICE)
    base_model.eval()
    _clear_device_cache()

    instruct_model = None
    if cfg["instruct_hf_id"]:
        instruct_model = AutoModelForCausalLM.from_pretrained(
            cfg["instruct_hf_id"],
            torch_dtype=LM_DTYPE,
            low_cpu_mem_usage=False,
        ).to(DEVICE)
        instruct_model.eval()
        _clear_device_cache()

    bundle = {
        "cfg": cfg,
        "tokenizer": tokenizer,
        "base_model": base_model,
        "instruct_model": instruct_model,
    }
    _active_lm_key = cfg["id"]
    _active_lm_bundle = bundle
    print(f"[lm] Loaded {cfg['id']} in {round((time.perf_counter() - t0) * 1000)} ms")
    return bundle


def get_single_classifier(clf_key: str) -> Optional[dict[str, Any]]:
    cfg = CLASSIFIER_REGISTRY.get(clf_key)
    if not cfg or not cfg.get("hf_id"):
        return None
    if clf_key in _loaded_classifiers:
        return _loaded_classifiers[clf_key]

    t0 = time.perf_counter()
    print(f"[clf] Loading {cfg['label']} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if cfg["kind"] == "desklib":
        model = DesklibAIDetectionModel.from_pretrained(
            cfg["hf_id"], low_cpu_mem_usage=False
        ).to(DEVICE)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg["hf_id"], low_cpu_mem_usage=False
        ).to(DEVICE)
    model.eval()
    bundle = {"cfg": cfg, "tokenizer": tokenizer, "model": model}
    _loaded_classifiers[clf_key] = bundle
    print(f"[clf] Loaded {clf_key} in {round((time.perf_counter() - t0) * 1000)} ms")
    return bundle


@torch.inference_mode()
def classify_single_snippet(bundle: dict[str, Any], text: str) -> float:
    cfg = bundle["cfg"]
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    enc = tokenizer(
        text,
        truncation=True,
        max_length=cfg["max_length"],
        return_tensors="pt",
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}

    if cfg["kind"] == "desklib":
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return float(torch.sigmoid(out["logits"]).squeeze().item())

    out = model(**enc)
    probs = F.softmax(out.logits.float(), dim=-1)
    return float(probs[0, cfg["ai_index"]].item())


def classify_snippet(clf_key: str, text: str) -> Optional[float]:
    cfg = CLASSIFIER_REGISTRY.get(clf_key) or CLASSIFIER_REGISTRY[DEFAULT_CLASSIFIER]
    if cfg["id"] == "none":
        return None
    if "members" in cfg:
        scores = []
        for member_key in cfg["members"]:
            b = get_single_classifier(member_key)
            if b is not None:
                scores.append(classify_single_snippet(b, text))
        return sum(scores) / len(scores) if scores else None
    b = get_single_classifier(cfg["id"])
    return classify_single_snippet(b, text) if b is not None else None


def run_classifier_analysis(
    clf_key: str, normalized_text: str, sentences: list[dict[str, Any]]
) -> dict[str, Any]:
    cfg = CLASSIFIER_REGISTRY.get(clf_key) or CLASSIFIER_REGISTRY[DEFAULT_CLASSIFIER]
    if cfg["id"] == "none":
        return {
            "label": "Off",
            "doc_ai_prob": None,
            "sentence_scores": [{"aiProb": None, "delta": None} for _ in sentences],
        }

    words = normalized_text.strip().split()
    if len(words) <= 450:
        doc_ai_prob = classify_snippet(cfg["id"], normalized_text)
    else:
        win, step = 380, 260
        probs = []
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + win])
            if len(chunk) > 20:
                p = classify_snippet(cfg["id"], chunk)
                if p is not None:
                    probs.append(p)
            if start + win >= len(words):
                break
        doc_ai_prob = sum(probs) / len(probs) if probs else None

    n = len(sentences)
    sentence_scores: list[dict[str, Optional[float]]] = [
        {"aiProb": None, "delta": None} for _ in range(n)
    ]

    if n == 1:
        sentence_scores[0] = {"aiProb": doc_ai_prob, "delta": 0.0}
    elif n <= 12:
        for i, s in enumerate(sentences):
            sp = classify_snippet(cfg["id"], s["text"].strip())
            without = " ".join(
                other["text"].strip() for idx, other in enumerate(sentences) if idx != i
            )
            wp = classify_snippet(cfg["id"], without) if without else doc_ai_prob
            delta = (
                (doc_ai_prob - wp)
                if (doc_ai_prob is not None and wp is not None)
                else None
            )
            sentence_scores[i] = {"aiProb": sp, "delta": delta}
    elif n <= 30:
        for i, s in enumerate(sentences):
            sp = classify_snippet(cfg["id"], s["text"].strip())
            sentence_scores[i] = {"aiProb": sp, "delta": None}
    else:
        group_size = 3
        for i in range(0, n, group_size):
            grp = " ".join(s["text"].strip() for s in sentences[i : i + group_size])
            gp = classify_snippet(cfg["id"], grp)
            for j in range(i, min(n, i + group_size)):
                sentence_scores[j] = {"aiProb": gp, "delta": None}

    return {
        "label": cfg["label"],
        "doc_ai_prob": doc_ai_prob,
        "sentence_scores": sentence_scores,
    }


def find_sentence_index(char_offset: int, sentences: list[dict[str, Any]]) -> int:
    for i, s in enumerate(sentences):
        if s["start"] <= char_offset < s["end"]:
            return i
    for i in range(len(sentences) - 1, -1, -1):
        if char_offset >= sentences[i]["start"]:
            return i
    return 0


@torch.inference_mode()
def analyze_text(text: str, model_key: str, clf_key: str) -> dict[str, Any]:
    start_t = time.perf_counter()
    bundle = get_lm_bundle(model_key)
    cfg = bundle["cfg"]
    tokenizer = bundle["tokenizer"]
    base_model = bundle["base_model"]
    instruct_model = bundle["instruct_model"]

    normalized_text = text.replace("\r\n", "\n")
    sentences = split_sentences_with_offsets(normalized_text)
    stylometry = analyze_stylometry(normalized_text, sentences)

    raw_ids = tokenizer.encode(normalized_text, add_special_tokens=False)
    if not raw_ids:
        return {
            "model": cfg["id"],
            "modelLabel": cfg["label"],
            "supportsBinoculars": cfg["supports_binoculars"],
            "classifier": clf_key,
            "classifierLabel": CLASSIFIER_REGISTRY.get(clf_key, {}).get("label", "Off"),
            "elapsedMs": round((time.perf_counter() - start_t) * 1000),
            "tokens": [],
            "sentences": [],
            "metrics": None,
            "stylometry": stylometry,
        }

    total_len = len(raw_ids)
    max_len = cfg["max_context"]
    stride = cfg["stride"]

    per_raw: list[dict[str, Any]] = [
        {
            "id": raw_ids[0],
            "logProb": 0.0,
            "nll": 0.0,
            "prob": 1.0,
            "rank": 1,
            "mu": 0.0,
            "variance": 0.0,
            "curvature": 0.0,
            "ce": None,
            "instNll": None,
            "topK": [],
        }
    ] + [{} for _ in range(total_len - 1)]

    prev_end = 0
    for begin_loc in range(0, total_len, stride):
        end_loc = min(begin_loc + max_len, total_len)
        win_ids = raw_ids[begin_loc:end_loc]
        win_len = len(win_ids)
        if win_len < 2:
            break

        input_ids = torch.tensor([win_ids], dtype=torch.long, device=DEVICE)
        base_logits = base_model(input_ids=input_ids).logits[0, :-1, :].float()
        inst_logits = (
            instruct_model(input_ids=input_ids).logits[0, :-1, :].float()
            if instruct_model is not None
            else None
        )

        # Slice only positions not yet scored by earlier windows
        score_start = max(1, prev_end)
        local_start = score_start - begin_loc - 1
        local_end = end_loc - begin_loc - 1

        # Move compact [seq_len, vocab] float32 slice to CPU for exact topk/rank/log-softmax
        # (avoids MPSGraph edge cases on 152k-wide vocab topk while keeping 99% of compute on MPS)
        b_slice = base_logits[local_start:local_end].cpu()
        target_ids = torch.tensor(raw_ids[score_start:end_loc], dtype=torch.long)

        log_p = F.log_softmax(b_slice, dim=-1)
        p = torch.exp(log_p)
        target_lp = log_p.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        target_logit = b_slice.gather(-1, target_ids.unsqueeze(-1))
        ranks = (b_slice > target_logit).sum(dim=-1) + 1

        mu = (p * log_p).sum(dim=-1)
        second_moment = (p * log_p * log_p).sum(dim=-1)
        variance = torch.clamp(second_moment - mu * mu, min=1e-8)
        curv = (target_lp - mu) / torch.sqrt(variance)

        top_probs, top_indices = torch.topk(p, k=5, dim=-1)

        if inst_logits is not None:
            i_slice = inst_logits[local_start:local_end].cpu()
            i_log_p = F.log_softmax(i_slice, dim=-1)
            i_p = torch.exp(i_log_p)
            ce_vec = torch.clamp(-(i_p * log_p).sum(dim=-1), min=1e-6)
            inst_nll_vec = -i_log_p.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            ce_list = ce_vec.tolist()
            inst_nll_list = inst_nll_vec.tolist()
        else:
            ce_list = None
            inst_nll_list = None

        lp_list = target_lp.tolist()
        rank_list = ranks.tolist()
        mu_list = mu.tolist()
        var_list = variance.tolist()
        curv_list = curv.tolist()
        top_p_list = top_probs.tolist()
        top_i_list = top_indices.tolist()

        for offset_i, pos in enumerate(range(score_start, end_loc)):
            lp = lp_list[offset_i]
            nll = -lp
            top_k = []
            for tid, tp in zip(top_i_list[offset_i], top_p_list[offset_i]):
                txt = tokenizer.decode([tid], skip_special_tokens=False)
                if "\ufffd" in txt:
                    txt = "[byte]"
                top_k.append({"id": int(tid), "text": txt, "prob": float(tp)})
            per_raw[pos] = {
                "id": raw_ids[pos],
                "logProb": lp,
                "nll": nll,
                "prob": math.exp(lp),
                "rank": int(rank_list[offset_i]),
                "mu": mu_list[offset_i],
                "variance": var_list[offset_i],
                "curvature": curv_list[offset_i],
                "ce": ce_list[offset_i] if ce_list is not None else None,
                "instNll": inst_nll_list[offset_i] if inst_nll_list is not None else None,
                "topK": top_k,
            }

        prev_end = end_loc
        if end_loc == total_len:
            break

    clf_res = run_classifier_analysis(clf_key, normalized_text, sentences)

    # Merge split multi-byte UTF-8 BPE tokens cleanly via exact chain-rule sums
    tokens: list[dict[str, Any]] = []
    char_cursor = 0
    pending_ids: list[int] = []
    pending_start = 0

    for i, tid in enumerate(raw_ids):
        pending_ids.append(tid)
        decoded = tokenizer.decode(pending_ids, skip_special_tokens=False)
        if "\ufffd" in decoded and i < total_len - 1 and len(pending_ids) < 4:
            continue

        first_raw = per_raw[pending_start]
        comb_nll = 0.0
        comb_mu = 0.0
        comb_var = 0.0
        comb_ce = 0.0
        comb_inst_nll = 0.0
        has_bino = True

        for j in range(pending_start, i + 1):
            r = per_raw[j]
            comb_nll += r["nll"]
            comb_mu += r["mu"]
            comb_var += r["variance"]
            if r["ce"] is not None:
                comb_ce += r["ce"]
                comb_inst_nll += r["instNll"] or 0.0
            else:
                has_bino = False

        is_first = pending_start == 0
        prob = math.exp(-comb_nll)
        bits = comb_nll / math.log(2.0)
        ppl = math.exp(min(comb_nll, 80.0))
        curv = (
            (-comb_nll - comb_mu) / math.sqrt(comb_var)
            if (not is_first and comb_var > 0)
            else 0.0
        )
        bino_ratio = (
            comb_nll / comb_ce if (not is_first and has_bino and comb_ce > 0) else None
        )

        search_from = max(0, char_cursor - 2)
        match_pos = normalized_text.find(decoded, search_from)
        tok_offset = (
            match_pos
            if (match_pos >= 0 and match_pos - char_cursor <= 12)
            else char_cursor
        )
        sent_idx = find_sentence_index(tok_offset, sentences)
        char_cursor = tok_offset + len(decoded)

        tokens.append(
            {
                "id": first_raw["id"],
                "text": decoded,
                "isFirst": is_first,
                "nll": comb_nll,
                "bits": bits,
                "perplexity": ppl,
                "prob": prob,
                "rank": first_raw["rank"],
                "mu": comb_mu,
                "variance": comb_var,
                "curvature": curv,
                "ce": comb_ce if has_bino else None,
                "instNll": comb_inst_nll if has_bino else None,
                "binoRatio": bino_ratio,
                "topK": first_raw["topK"],
                "sentenceIndex": sent_idx,
            }
        )
        pending_ids = []
        pending_start = i + 1

    scored = [t for t in tokens if not t["isFirst"]]
    total_nll = sum(t["nll"] for t in scored)
    total_diff = sum(-t["nll"] - t["mu"] for t in scored)
    total_var = sum(t["variance"] for t in scored)
    top10_count = sum(1 for t in scored if t["rank"] <= 10)
    bino_toks = [t for t in scored if t["ce"] is not None]
    total_ce = sum(t["ce"] for t in bino_toks)
    total_inst_nll = sum(t["instNll"] or 0.0 for t in bino_toks)

    doc_ppl = math.exp(total_nll / len(scored)) if scored else None
    doc_inst_ppl = math.exp(total_inst_nll / len(bino_toks)) if bino_toks else None
    doc_curv = total_diff / math.sqrt(total_var) if total_var > 0 else None
    doc_bino = (total_nll / total_ce) if (bino_toks and total_ce > 0) else None
    top10_ratio = (top10_count / len(scored)) if scored else None

    buckets = [
        {
            "index": s["index"],
            "wordCount": s["wordCount"],
            "nllSum": 0.0,
            "diffSum": 0.0,
            "varSum": 0.0,
            "ceSum": 0.0,
            "binoTokens": 0,
            "tokenCount": 0,
        }
        for s in sentences
    ]
    for tok in scored:
        b = buckets[tok["sentenceIndex"]]
        b["nllSum"] += tok["nll"]
        b["diffSum"] += -tok["nll"] - tok["mu"]
        b["varSum"] += tok["variance"]
        if tok["ce"] is not None:
            b["ceSum"] += tok["ce"]
            b["binoTokens"] += 1
        b["tokenCount"] += 1

    sentence_summaries = []
    for idx, b in enumerate(buckets):
        cs = clf_res["sentence_scores"][idx]
        tc = b["tokenCount"]
        sentence_summaries.append(
            {
                "index": b["index"],
                "wordCount": b["wordCount"],
                "tokenCount": tc,
                "perplexity": math.exp(b["nllSum"] / tc) if tc > 0 else None,
                "curvature": (
                    b["diffSum"] / math.sqrt(b["varSum"]) if b["varSum"] > 0 else None
                ),
                "binoRatio": (
                    b["nllSum"] / b["ceSum"]
                    if (b["binoTokens"] > 0 and b["ceSum"] > 0)
                    else None
                ),
                "classifierAiProb": cs["aiProb"],
                "classifierDelta": cs["delta"],
            }
        )

    valid_ppls = [
        s["perplexity"]
        for s in sentence_summaries
        if s["perplexity"] is not None and math.isfinite(s["perplexity"])
    ]
    burstiness: Optional[float] = None
    if len(valid_ppls) >= 2:
        m = sum(valid_ppls) / len(valid_ppls)
        burstiness = math.sqrt(sum((v - m) ** 2 for v in valid_ppls) / len(valid_ppls))
    elif len(scored) >= 2:
        vals = [min(t["perplexity"], 500.0) for t in scored]
        m = sum(vals) / len(vals)
        burstiness = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))

    sent_len_std: Optional[float] = None
    if len(sentence_summaries) >= 2:
        lens = [s["wordCount"] for s in sentence_summaries]
        m = sum(lens) / len(lens)
        sent_len_std = math.sqrt(sum((v - m) ** 2 for v in lens) / len(lens))

    clean_tokens = [
        {k: v for k, v in t.items() if k not in ("mu", "variance", "ce", "instNll")}
        for t in tokens
    ]

    return {
        "model": cfg["id"],
        "modelLabel": cfg["label"],
        "supportsBinoculars": cfg["supports_binoculars"],
        "classifier": clf_key,
        "classifierLabel": clf_res["label"],
        "elapsedMs": round((time.perf_counter() - start_t) * 1000),
        "tokens": clean_tokens,
        "sentences": sentence_summaries,
        "metrics": {
            "perplexity": doc_ppl,
            "instructPerplexity": doc_inst_ppl,
            "burstiness": burstiness,
            "curvature": doc_curv,
            "binoculars": doc_bino,
            "classifierAiProb": clf_res["doc_ai_prob"],
            "top10Ratio": top10_ratio,
            "sentenceLengthStd": sent_len_std,
            "tokenCount": len(tokens),
            "sentenceCount": len(sentence_summaries),
        },
        "stylometry": stylometry,
    }


app = FastAPI(title="Perplexity Lens — Apple Silicon Compute Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str = ""
    model: str = DEFAULT_MODEL
    classifier: str = DEFAULT_CLASSIFIER


@app.get("/api/models")
def list_models():
    return {
        "engine": f"PyTorch ({DEVICE.type.upper()})",
        "defaultModel": DEFAULT_MODEL,
        "defaultClassifier": DEFAULT_CLASSIFIER,
        "models": [
            {
                "id": m["id"],
                "label": m["label"],
                "supportsBinoculars": m["supports_binoculars"],
                "loaded": _active_lm_key == m["id"],
            }
            for m in MODEL_REGISTRY.values()
        ],
        "classifiers": [
            {
                "id": c["id"],
                "label": c["label"],
                "loaded": (c["id"] in _loaded_classifiers) if c.get("hf_id") else True,
            }
            for c in CLASSIFIER_REGISTRY.values()
        ],
    }


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    if len(req.text) > 250_000:
        raise HTTPException(status_code=413, detail="Input text is too large (limit ~250 KB).")
    try:
        # Serialize MPS access so rapid edits never collide during model load or GPU inference
        with _mps_lock:
            return analyze_text(req.text, req.model, req.classifier)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
