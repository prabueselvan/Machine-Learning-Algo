"""
Lexora multilingual customer-support translation system (NLLB-200 Distilled 600M).

Ported from Lexora_Language_Translation_System.ipynb (Phases 3.1, 4, 5.3, 6, 7, 12):

    input text + target
      → detect source language (script / romanised lexicon / langdetect)
      → normalise (NFC, zero-width, whitespace)
      → segment long messages into sentence chunks
      → protect identifiers (URLs, e-mails, error codes, versions, products, emoji …)
      → preprocess (elongation, English abbreviation expansion)
      → NLLB encode / beam-search decode
      → restore identifiers (tolerant matcher) → verify → retry with another placeholder style
      → post-process
      → reference-free quality checks
"""

import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from langdetect import DetectorFactory, LangDetectException, detect, detect_langs
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "checkpoint": "facebook/nllb-200-distilled-600M",
    "num_beams": 4,
    "max_input_tokens": 256,
    "max_new_tokens_cap": 320,
    "batch_size": 16,
    "use_half_precision": True,
    "long_text_char_threshold": 400,   # messages longer than this are split into sentence chunks
    "chunk_char_target": 300,
    "langdetect_min_conf": 0.70,
}
DetectorFactory.seed = CONFIG["seed"]   # langdetect is non-deterministic without this

# ---------------------------------------------------------------------------
# 3.1 Language registry
# ---------------------------------------------------------------------------
LANGUAGES = {
    "en": {"name": "English", "script": "Latin",      "nllb": "eng_Latn"},
    "fr": {"name": "French",  "script": "Latin",      "nllb": "fra_Latn"},
    "es": {"name": "Spanish", "script": "Latin",      "nllb": "spa_Latn"},
    "hi": {"name": "Hindi",   "script": "Devanagari", "nllb": "hin_Deva"},
    "ta": {"name": "Tamil",   "script": "Tamil",      "nllb": "tam_Taml"},
}
_LANG_ALIASES = {}
for _iso, _meta in LANGUAGES.items():
    for _alias in (_iso, _meta["name"], _meta["nllb"]):
        _LANG_ALIASES[_alias.lower()] = _iso


def resolve_language(lang: str) -> str:
    """Map 'Tamil' / 'ta' / 'tam_Taml' → ISO-639-1 code used internally."""
    key = str(lang).strip().lower()
    if key not in _LANG_ALIASES:
        raise ValueError(
            f"Unsupported language '{lang}'. Supported: {[m['name'] for m in LANGUAGES.values()]}"
        )
    return _LANG_ALIASES[key]


def script_profile(text: str) -> Dict[str, int]:
    """Count letters per script (Latin / Devanagari / Tamil / Other)."""
    counts = {"Latin": 0, "Devanagari": 0, "Tamil": 0, "Other": 0}
    for ch in text or "":
        if unicodedata.category(ch)[0] not in "LM":
            continue
        cp = ord(ch)
        if cp < 0x0250 or 0x1E00 <= cp <= 0x1EFF:
            counts["Latin"] += 1
        elif 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
            counts["Devanagari"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["Tamil"] += 1
        else:
            counts["Other"] += 1
    return counts


def script_share(text: str, script: str) -> float:
    prof = script_profile(text)
    total = sum(prof.values())
    return prof.get(script, 0) / total if total else 0.0


# ---------------------------------------------------------------------------
# 3.5 Text normalisation
# ---------------------------------------------------------------------------
_ZERO_WIDTH = dict.fromkeys(map(ord, "​﻿⁠"), None)


def normalise_text(text) -> str:
    """NFC + remove control chars / zero-width spaces + collapse whitespace. Keeps ZWJ/ZWNJ (Indic)."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cc" or ch in "\n\t")
    return re.sub(r"\s+", " ", text).strip()


def _safe_detect(text: str) -> Optional[str]:
    try:
        return detect(text)
    except LangDetectException:
        return None


# ---------------------------------------------------------------------------
# Phase 4 — Language detection
# ---------------------------------------------------------------------------
EMOJI_RE = re.compile(
    "(?:[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿]"
    "(?:️|‍|[\U0001F3FB-\U0001F3FF]|[\U0001F000-\U0001FAFF☀-➿])*)+"
)
_DETECT_MASK = re.compile(
    r"(?:https?://|www\.)\S+|[\w.+-]+@[\w-]+\.[\w.-]+|\{\{[^{}]*\}\}|\b\w*\d\w*\b|[_/\\#@<>\[\]{}()|]+"
)
ROMANISED_LEXICON = {
    "hi": {"mera", "meri", "mere", "mujhe", "hai", "hain", "ho", "gaya", "gayi", "kar", "karo", "kya", "nahi",
           "nahin", "jaldi", "kyun", "aap", "hum", "raha", "rahi", "tha", "thi", "se", "ka", "ki", "ke", "bhai",
           "yaar", "abhi", "do"},
    "ta": {"enoda", "ennoda", "enakku", "illa", "illai", "pannunga", "panna", "pannu", "aayiduchu", "aagala",
           "konjam", "seri", "romba", "vandhu", "sollunga", "enna", "epdi", "inga", "naan", "ungal", "irukku",
           "venum"},
}


def detect_language(text: str, min_conf: Optional[float] = None) -> Dict:
    """Return {lang, name, confidence, status, method}.
    status ∈ ok | mixed | mixed-romanised | ambiguous | unsupported | empty."""
    min_conf = CONFIG["langdetect_min_conf"] if min_conf is None else min_conf
    res = {"lang": None, "name": None, "confidence": 0.0, "status": "", "method": ""}
    if not isinstance(text, str) or not text.strip():
        res.update(status="empty", method="none")
        return res
    masked = EMOJI_RE.sub(" ", _DETECT_MASK.sub(" ", text))
    prof = script_profile(masked)
    letters = sum(prof.values())
    if letters < 2:
        res.update(lang="en", confidence=0.0, status="ambiguous", method="default (no letters)")
    else:
        share = {k: v / letters for k, v in prof.items()}
        indic = max(("ta", share["Tamil"]), ("hi", share["Devanagari"]), key=lambda x: x[1])
        if indic[1] >= 0.10:
            status = "mixed" if share["Latin"] >= 0.2 else "ok"
            res.update(lang=indic[0], confidence=round(indic[1], 3), status=status, method="unicode-script")
        elif share["Other"] > 0.5:
            res.update(lang=None, confidence=round(share["Other"], 3), status="unsupported", method="unicode-script")
        else:
            tokens = re.findall(r"[a-z]+", masked.lower())
            hits = {l: sum(t in lex for t in tokens) for l, lex in ROMANISED_LEXICON.items()}
            best_rom = max(hits, key=hits.get)
            if tokens and hits[best_rom] >= 2 and hits[best_rom] / len(tokens) >= 0.2:
                res.update(lang=best_rom, confidence=round(hits[best_rom] / len(tokens), 3),
                           status="mixed-romanised", method="romanised-lexicon")
            else:
                try:
                    cands = detect_langs(masked)
                except LangDetectException:
                    cands = []
                probs = {c.lang: c.prob for c in cands}
                supported = {l: p for l, p in probs.items() if l in ("en", "fr", "es")}
                top = cands[0] if cands else None
                if top is not None and top.lang in supported and top.prob >= min_conf:
                    res.update(lang=top.lang, confidence=round(top.prob, 3), status="ok", method="langdetect")
                elif (top is not None and top.lang not in LANGUAGES and top.prob >= 0.90
                      and len(tokens) >= 4 and not supported):
                    res.update(lang=None, confidence=round(top.prob, 3), status="unsupported",
                               method=f"langdetect (detected '{top.lang}')")
                else:
                    best = max(supported, key=supported.get) if supported else "en"
                    res.update(lang=best, confidence=round(supported.get(best, 0.0), 3),
                               status="ambiguous", method="langdetect-lowconf")
    res["name"] = LANGUAGES[res["lang"]]["name"] if res["lang"] else None
    return res


# ---------------------------------------------------------------------------
# Phase 6 — Pre/post-processing
# ---------------------------------------------------------------------------
ABBREVIATIONS = {
    "pls": "please", "plz": "please", "plss": "please", "thx": "thanks", "thnx": "thanks", "ty": "thank you",
    "u": "you", "ur": "your", "acct": "account", "pwd": "password", "msg": "message", "chk": "check",
    "yday": "yesterday", "tmrw": "tomorrow", "tbh": "to be honest", "btw": "by the way", "idk": "I don't know",
    "fyi": "for your information", "asap": "as soon as possible", "cant": "can't", "dont": "don't",
    "doesnt": "doesn't", "didnt": "didn't", "isnt": "isn't", "wont": "won't", "im": "I'm", "ive": "I've",
    "whats": "what's", "b4": "before", "pmt": "payment", "pymt": "payment", "info": "information",
}
_ABBR_RE = re.compile(
    r"\b(" + "|".join(map(re.escape, sorted(ABBREVIATIONS, key=len, reverse=True))) + r")\b", re.IGNORECASE
)
_ELONG_RE = re.compile(r"([^\W\d_])\1{2,}")
_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")


def expand_abbreviations(text: str) -> str:
    return _ABBR_RE.sub(lambda m: ABBREVIATIONS[m.group(0).lower()], text)


def preprocess_for_model(text: str, src_iso: str) -> str:
    """Applied AFTER identifier protection, so placeholders are never touched."""
    text = _ELONG_RE.sub(r"\1\1", text)
    if src_iso == "en":
        text = expand_abbreviations(text)
    return normalise_text(text)


def segment_text(text: str) -> List[str]:
    """Split long messages into sentence-aligned chunks of ~chunk_char_target characters."""
    if len(text) <= CONFIG["long_text_char_threshold"]:
        return [text]
    chunks, cur = [], ""
    for sent in [s for s in _SENT_SPLIT.split(text) if s.strip()]:
        if cur and len(cur) + len(sent) + 1 > CONFIG["chunk_char_target"]:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def postprocess_translation(text: Optional[str], tgt_iso: str) -> str:
    if text is None:
        return ""
    text = normalise_text(text)
    if tgt_iso != "fr":   # French keeps the space before « ! ? : ; by convention
        text = re.sub(r"\s+([,.;:!?।)])", r"\1", text)
    return text


# ---------------------------------------------------------------------------
# Phase 7 — Technical identifier protection
# ---------------------------------------------------------------------------
PRODUCT_GLOSSARY = ["Lexora Cloud Premium", "Lexora Cloud", "Lexora Pay", "Lexora Desktop", "Lexora", "QuickSync",
                    "SmartSync", "PayFlow Pro", "Google Pay", "Apple Pay", "PayPal", "Android", "iOS", "Windows",
                    "macOS", "WhatsApp", "UPI"]


def _trim_trailing(value: str) -> str:
    return value.rstrip(".,;:!?)'\"")


PROTECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("url", re.compile(r"(?:https?://|www\.)[^\s<>\"']+")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("template_slot", re.compile(r"\{\{[^{}]+\}\}")),
    ("api_endpoint", re.compile(r"\b(?:GET|POST|PUT|PATCH|DELETE)\s+/[\w\-./{}:]*")),
    ("api_path", re.compile(r"(?<![\w/])/(?:api|v\d+)(?:/[\w\-.{}:]+)*")),
    ("api_function", re.compile(r"\b[A-Za-z_][\w.]*\(\)")),
    ("product", re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(PRODUCT_GLOSSARY, key=len, reverse=True)))
                           + r")(?:\s+v?\d+(?:\.\d+)*)?\b")),
    ("code_constant", re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")),
    ("snake_identifier", re.compile(r"\b[a-z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)+\b")),
    ("camel_identifier", re.compile(r"\b(?:[a-z]+(?:[A-Z][a-z0-9]+)+|(?:[A-Z][a-z0-9]+){2,}[A-Za-z0-9]*)\b")),
    ("account_id", re.compile(r"\b[A-Z]{2,6}(?:-[A-Z0-9]{2,})+\b|#\d{3,}\b")),
    ("alphanumeric_code", re.compile(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{4,}\b")),
    ("version", re.compile(r"\bv\d+(?:\.\d+){0,3}\b|\b\d+(?:\.\d+){1,3}\b")),
    ("numeric_code", re.compile(r"\b\d{3,}\b")),
]

_NATIVE_DIGITS = {**{chr(0x0966 + i): str(i) for i in range(10)}, **{chr(0x0BE6 + i): str(i) for i in range(10)}}
_D = "[0-9०-९௦-௯]+"
PLACEHOLDER_STYLES = {
    "PHX":     {"make": lambda i: f"PHX{i}",  "find": re.compile(rf"P\s*H\s*X\s*[-_]?\s*({_D})", re.IGNORECASE)},
    "bracket": {"make": lambda i: f"[{i}]",   "find": re.compile(rf"\[\s*({_D})\s*\]")},
    "ZZ":      {"make": lambda i: f"ZZ{i}ZZ", "find": re.compile(rf"Z\s*Z\s*({_D})\s*Z\s*Z", re.IGNORECASE)},
}
STYLE_ORDER = list(PLACEHOLDER_STYLES)


@dataclass
class ProtectedSpan:
    index: int
    value: str
    category: str
    count: int


@dataclass
class ProtectionResult:
    original: str
    protected: str
    style: str
    spans: List[ProtectedSpan] = field(default_factory=list)


def extract_identifiers(text: str, include_emoji: bool = True) -> List[Tuple[int, int, str, str]]:
    """Return non-overlapping (start, end, value, category) spans; longest span wins, then pattern priority."""
    cands = []
    patterns = PROTECTION_PATTERNS + ([("emoji", EMOJI_RE)] if include_emoji else [])
    for prio, (cat, pat) in enumerate(patterns):
        for m in pat.finditer(text):
            val = _trim_trailing(m.group(0)) if cat in ("url", "api_path", "api_endpoint") else m.group(0)
            if val:
                cands.append((m.start(), m.start() + len(val), val, cat, prio))
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[4], c[0]))
    chosen, taken = [], []
    for s, e, v, cat, _ in cands:
        if all(e <= ts or s >= te for ts, te in taken):
            chosen.append((s, e, v, cat))
            taken.append((s, e))
    return sorted(chosen)


def protect(text: str, style: str = "PHX", include_emoji: bool = True) -> ProtectionResult:
    spans = extract_identifiers(text, include_emoji)
    if PLACEHOLDER_STYLES[style]["find"].search(text):
        raise ValueError(f"text already contains a '{style}' placeholder look-alike")
    value_index: Dict[str, int] = {}
    meta: Dict[int, ProtectedSpan] = {}
    out, last = [], 0
    for s, e, v, cat in spans:
        if v not in value_index:
            value_index[v] = len(value_index)
            meta[value_index[v]] = ProtectedSpan(value_index[v], v, cat, 0)
        meta[value_index[v]].count += 1
        out.append(text[last:s])
        out.append(PLACEHOLDER_STYLES[style]["make"](value_index[v]))
        last = e
    out.append(text[last:])
    return ProtectionResult(text, "".join(out), style, list(meta.values()))


def _to_ascii_digits(s: str) -> str:
    return "".join(_NATIVE_DIGITS.get(ch, ch) for ch in s)


def restore(translated: Optional[str], prot: ProtectionResult) -> str:
    if translated is None:
        return ""
    lookup = {sp.index: sp.value for sp in prot.spans}

    def _sub(m):
        idx = int(_to_ascii_digits(m.group(1)))
        return lookup.get(idx, m.group(0))

    return PLACEHOLDER_STYLES[prot.style]["find"].sub(_sub, translated)


def residual_placeholders(text: str, prot: Optional[ProtectionResult] = None) -> List[str]:
    """Placeholder look-alikes left in the output (only styles absent from the original text count)."""
    found = []
    for name, st in PLACEHOLDER_STYLES.items():
        if prot is not None and st["find"].search(prot.original):
            continue
        if prot is None and name == "bracket":
            continue
        found += [m.group(0) for m in st["find"].finditer(text or "")]
    return found


def verify_identifiers(expected_values: List[str], output: str) -> Dict:
    """Every expected value must occur verbatim at least as often as expected (handles repeats)."""
    need = Counter(expected_values)
    out = output or ""
    missing = {v: n - out.count(v) for v, n in need.items() if out.count(v) < n}
    preserved = sum(min(out.count(v), n) for v, n in need.items())
    return {"n_expected": sum(need.values()), "n_preserved": preserved,
            "all_preserved": not missing, "missing": list(missing)}


def verify_protection(prot: ProtectionResult, output: str, technical_only: bool = False) -> Dict:
    vals = []
    for sp in prot.spans:
        if technical_only and sp.category == "emoji":
            continue
        vals += [sp.value] * sp.count
    res = verify_identifiers(vals, output)
    res["residual"] = residual_placeholders(output, prot)
    res["ok"] = res["all_preserved"] and not res["residual"]
    return res


# ---------------------------------------------------------------------------
# 7.3 Reference-free quality checks
# ---------------------------------------------------------------------------
def _strip_identifiers(text: str) -> str:
    out = text
    for _, _, v, _ in sorted(extract_identifiers(text), key=lambda s: -len(s[2])):
        out = out.replace(v, " ")
    return out


def has_repetition_loop(text: str, n: int = 3, max_repeats: int = 3) -> bool:
    toks = (text or "").split()
    grams = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return any(c > max_repeats for c in grams.values())


def assess_output(source: str, output: Optional[str], src_iso: str, tgt_iso: str) -> Dict:
    out = output or ""
    body = _strip_identifiers(EMOJI_RE.sub(" ", out))
    checks = {
        "non_empty": bool(out.strip()),
        "no_residual_placeholder": not residual_placeholders(out),
        "no_repetition_loop": not has_repetition_loop(out),
        "not_source_copy": src_iso == tgt_iso or normalise_text(out).lower() != normalise_text(source).lower(),
    }
    if tgt_iso == "hi":
        checks["target_script_ok"] = script_share(body, "Devanagari") >= 0.5
    elif tgt_iso == "ta":
        checks["target_script_ok"] = script_share(body, "Tamil") >= 0.5
    else:
        lat = script_share(body, "Latin") >= 0.8
        if len(body.split()) >= 4 and lat:
            lat = _safe_detect(body) == tgt_iso
        checks["target_script_ok"] = lat
    checks["success"] = all(checks.values())
    return checks


# ---------------------------------------------------------------------------
# 5.3 NLLB translator (model-level: tokenise → encoder → beam-search decoder → decode)
# ---------------------------------------------------------------------------
class NLLBTranslator:
    def __init__(self, checkpoint: str = CONFIG["checkpoint"]):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and CONFIG["use_half_precision"]:
            self.dtype = torch.bfloat16 if torch.cuda.get_device_properties(0).major >= 8 else torch.float16
        else:
            self.dtype = torch.float32
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, torch_dtype=self.dtype)
        self.model.to(self.device).eval()
        self.load_seconds = time.time() - t0
        self.batch_size = CONFIG["batch_size"]

    @torch.inference_mode()
    def _translate_chunk(self, texts: List[str], src: str, tgt: str) -> List[str]:
        self.tokenizer.src_lang = LANGUAGES[src]["nllb"]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                             max_length=CONFIG["max_input_tokens"]).to(self.device)
        max_new = int(min(CONFIG["max_new_tokens_cap"], enc["input_ids"].shape[1] * 3 + 10))
        out = self.model.generate(
            **enc,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(LANGUAGES[tgt]["nllb"]),
            num_beams=CONFIG["num_beams"],
            max_new_tokens=max_new,
        )
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)

    def translate_batch(self, texts: List[str], src: str, tgt: str) -> Tuple[List[Optional[str]], List[float]]:
        """Length-sorted batches; OOM → halve batch and retry. Failed items → None (never dropped)."""
        bs = self.batch_size
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        outputs: List[Optional[str]] = [None] * len(texts)
        secs = [float("nan")] * len(texts)
        i = 0
        while i < len(order):
            idx = order[i:i + bs]
            try:
                t0 = time.perf_counter()
                res = self._translate_chunk([texts[j] for j in idx], src, tgt)
                dt = (time.perf_counter() - t0) / len(idx)
                for j, r in zip(idx, res):
                    outputs[j], secs[j] = r, dt
                i += len(idx)
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                else:
                    i += len(idx)
            except Exception:
                i += len(idx)
        return outputs, secs


# ---------------------------------------------------------------------------
# 7.3 End-to-end pipeline
# ---------------------------------------------------------------------------
def _attempt_key(c: Dict) -> Tuple:
    v = c["verification"]
    return (not c["failed"], v["n_preserved"], -len(v["residual"]))


def translate_protected_batch(translator: NLLBTranslator, texts: List[str], src: str, tgt: str,
                              include_emoji: bool = True) -> List[Dict]:
    """Protect → preprocess → translate → restore → verify; failures retried with the next placeholder style."""
    n = len(texts)
    best: List[Optional[Dict]] = [None] * n
    total_secs, attempts = [0.0] * n, [0] * n
    pending = list(range(n))
    for style in STYLE_ORDER:
        if not pending:
            break
        prots, batch_idx, inputs = {}, [], []
        for i in pending:
            try:
                prots[i] = protect(texts[i], style, include_emoji)
            except ValueError:
                continue
            batch_idx.append(i)
            inputs.append(preprocess_for_model(prots[i].protected, src))
        if not batch_idx:
            continue
        outs, secs = translator.translate_batch(inputs, src, tgt)
        next_pending = [i for i in pending if i not in prots]
        for i, raw, sec, minp in zip(batch_idx, outs, secs, inputs):
            attempts[i] += 1
            total_secs[i] += 0.0 if sec != sec else sec
            restored = postprocess_translation(restore(raw, prots[i]), tgt) if raw is not None else ""
            cand = {"translation": restored, "model_input": minp, "style": style, "failed": raw is None,
                    "verification": verify_protection(prots[i], restored), "spans": prots[i].spans}
            if best[i] is None or _attempt_key(cand) > _attempt_key(best[i]):
                best[i] = cand
            if cand["failed"] or not cand["verification"]["ok"]:
                next_pending.append(i)
        pending = next_pending
    results = []
    for i in range(n):
        rec = best[i] or {"translation": "", "model_input": texts[i], "style": None, "failed": True, "spans": [],
                          "verification": {"ok": False, "n_expected": 0, "n_preserved": 0, "all_preserved": False,
                                           "missing": [], "residual": []}}
        rec.update(seconds=total_secs[i], attempts=attempts[i], flag_unverified=(i in pending) or best[i] is None)
        results.append(rec)
    return results


def run_pipeline(translator: NLLBTranslator, text: str, tgt: str, src_override: Optional[str] = None) -> Dict:
    """Full pipeline for one message. Returns a diagnostics record."""
    tgt = resolve_language(tgt)
    norm = normalise_text(text)
    det = detect_language(norm)
    src = resolve_language(src_override) if src_override else det["lang"]
    rec = {"source_text": text, "normalised": norm, "detected_lang": det["lang"],
           "detection_status": det["status"], "detection_conf": det["confidence"],
           "detection_method": det["method"], "src_lang": src, "tgt_lang": tgt,
           "source_specified": bool(src_override)}

    if src is None:
        rec.update(translation="", status="unsupported_source_language", success=False)
        return rec

    if src == tgt and (rec["source_specified"] or det["status"] == "ok"):
        rec.update(translation=norm, status="same_language_passthrough", seconds=0.0, attempts=0,
                   identifiers_ok=True, flag_unverified=False, protected_values=[], n_chunks=0)
    else:
        chunks = segment_text(norm)
        parts = translate_protected_batch(translator, chunks, src, tgt)
        rec["n_chunks"] = len(chunks)
        rec["translation"] = postprocess_translation(" ".join(p["translation"] for p in parts if p["translation"]), tgt)
        rec["model_input"] = " ".join(p["model_input"] for p in parts)
        rec["seconds"] = float(sum(p["seconds"] for p in parts))
        rec["attempts"] = max(p["attempts"] for p in parts)
        rec["placeholder_style"] = parts[-1]["style"]
        rec["flag_unverified"] = any(p["flag_unverified"] for p in parts)
        tech_vals = [s.value for p in parts for s in p["spans"] if s.category != "emoji" for _ in range(s.count)]
        rec["protected_values"] = sorted(set(tech_vals))
        rec["identifiers_ok"] = (verify_identifiers(tech_vals, rec["translation"])["all_preserved"]
                                 and not residual_placeholders(rec["translation"]))
        rec["status"] = "failed" if any(p["failed"] for p in parts) else "translated"

    chk = assess_output(rec["source_text"], rec["translation"], src, tgt)
    if rec["status"] == "same_language_passthrough":
        chk["success"] = True
    rec["quality_checks"] = chk
    rec["success"] = chk["success"]
    return rec


# ---------------------------------------------------------------------------
# Phase 12 — Final translation system
# ---------------------------------------------------------------------------
class LexoraTranslationSystem:
    """Multilingual customer-support translator: detection → protection → NMT → restoration → post-processing."""

    def __init__(self):
        self.translator = NLLBTranslator()
        self._lock = threading.Lock()   # tokenizer.src_lang is shared state → one request at a time

    @property
    def device(self) -> str:
        return str(self.translator.device)

    def translate(self, request: Dict, return_diagnostics: bool = False):
        if not isinstance(request, dict) or "text" not in request or "target_language" not in request:
            raise ValueError("request must contain 'text' and 'target_language'")
        text = request["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("'text' must be a non-empty string")
        tgt = resolve_language(request["target_language"])
        src_override = request.get("source_language") or None

        t0 = time.time()
        with self._lock:
            rec = run_pipeline(self.translator, text, tgt, src_override)
        rec["total_seconds"] = round(time.time() - t0, 3)

        if rec.get("status") == "unsupported_source_language":
            raise ValueError("Source language not supported. Supported: "
                             + ", ".join(m["name"] for m in LANGUAGES.values()))
        response = {"source_language": LANGUAGES[rec["src_lang"]]["name"],
                    "target_language": LANGUAGES[tgt]["name"],
                    "translated_text": rec["translation"]}
        return (response, rec) if return_diagnostics else response
