"""Decide which tenders are AI tenders.

Step 1, keyword score (English and Hindi), fast and free. Most tenders stop here.
Step 2, a self-hosted LLM through Ollama confirms the matches, picks categories,
        gives a reason and a fit score. Nothing leaves this machine.
If Ollama isn't running, step 2 falls back to the keyword result and says so.
"""
from __future__ import annotations

import json
import re

from .util import log

CATEGORIES = ["genai", "cv", "speech", "pred", "doc", "infra", "adv"]

# (pattern, weight, category or None)
KEYWORDS = [
    (r"\bartificial\s+intelligence\b|कृत्रिम\s*बुद्धिमत्ता", 4, None),
    (r"\bmachine\s+learning\b|\bdeep\s+learning\b|\bneural\s+network|मशीन\s*लर्निंग", 4, "pred"),
    (r"\bgen(?:erative)?\s*-?\s*ai\b|\blarge\s+language\s+model|\bLLMs?\b|\bGPT\b|\bRAG\b|\bfoundation\s+model", 5, "genai"),
    (r"\bchat\s*bot|\bvoice\s*bot|\bconversational\s+ai|\bvirtual\s+assistant", 4, "genai"),
    (r"\bcomputer\s+vision\b|\bvideo\s+analytics\b|\bimage\s+(?:recognition|analytics)|\bobject\s+detection", 4, "cv"),
    (r"\bANPR\b|\bfac(?:e|ial)\s+recognition|\bFRS\b|\bnumber\s+plate\s+recognition", 3, "cv"),
    (r"\bnatural\s+language\s+processing\b|\bNLP\b|\bspeech\s+(?:recognition|to\s+text)|\btext\s+to\s+speech|\bASR\b|\bTTS\b", 4, "speech"),
    (r"\bmachine\s+translation\b|\bBhashini\b|\bIndic\s+languages?", 3, "speech"),
    (r"\b(?:OCR|AI)[- ]?based\s+(?:legacy\s+)?(?:records?|document|data)\s+digiti[sz]ation", 2, "doc"),
    (r"\bOCR\b|\boptical\s+character\s+recognition|\bintelligent\s+document\s+processing|\bIDP\b|\bhandwriting\s+recognition", 3, "doc"),
    (r"\bpredictive\s+(?:analytics|maintenance|model)|\banomaly\s+detection|\bfraud\s+(?:detection|analytics)|\bforecasting\s+model", 3, "pred"),
    (r"\bGPUs?\b|\bAI\s+(?:compute|server|cloud|infrastructure)|\bHPC\b|\bMLOps\b", 3, "infra"),
    (r"\bAI\s+(?:strategy|centre\s+of\s+excellence|CoE|policy|consult)|\bcentre\s+of\s+excellence\s+for\s+AI", 3, "adv"),
    (r"(?<![A-Za-z])AI(?![A-Za-z])[- ]?(?:based|enabled|powered|driven|assisted)", 3, None),
    (r"(?<![A-Za-z])AI/ML(?![A-Za-z])|(?<![A-Za-z])AIML(?![A-Za-z])", 4, "pred"),
    (r"(?<![A-Za-z])AI(?![A-Za-z])", 2, None),
    (r"\bdata\s+analytics\b|\bbig\s+data\b|\bdata\s+science\b|\bintelligent\s+(?:traffic|system|surveillance)", 1, None),
]
NEGATIVE = [  # (pattern, penalty, regex flags)
    (r"\bAIIMS\b", 3, re.I), (r"\bAI[- ]ready\b|\bAI\s+PC\b|\bCopilot\+?\s*PC\b", 3, re.I),
    (r"\bbooks?\b|\bhand\s*books?\b|\btext\s*books?\b|\bjournals?\b|\bperiodicals?\b|\bedition\b|\bpublications?\b", 3, re.I), (r"\bAir\s+India\b", 2, re.I), (r"\bAIR\b", 2, 0),
]


def keyword_score(text: str) -> tuple[int, list[str], list[str]]:
    """Return (score, matched terms, guessed categories)."""
    score, hits, cats = 0, [], []
    for pat, w, cat in KEYWORDS:
        m = re.search(pat, text, re.I if not pat.startswith("(?<![A-Za-z])AI") else 0)
        if m:
            score += w
            hits.append(m.group(0).strip())
            if cat and cat not in cats:
                cats.append(cat)
    for pat, w, flags in NEGATIVE:
        if re.search(pat, text, flags):
            score -= w
    return score, hits, cats


_NAMED_AI = re.compile(
    r"\b(?:artificial\s+intelligence|AI|AI/ML|machine\s+learning)\b[\w\s\-/,()]{0,40}?\b(?:platform|systems?|inferenc\w*|detection|assistant|"
    r"as\s+a\s+service|services?|analytics|models?|solution|software|engine|chatbot|recognition)\b"
    r"|\b(?:platform|systems?|servers?|compute|infrastructure)\s+for\s+(?:AI|artificial\s+intelligence)\b", re.I)


def named_ai(text: str) -> bool:
    """True when the title itself names an AI product or service (and none of the trap patterns apply)."""
    if any(re.search(pat, text, flags) for pat, _, flags in NEGATIVE):
        return False
    return bool(_NAMED_AI.search(text))


SYSTEM = """You screen Indian government tenders for an AI solutions team.

Answer is_ai = true when the tender asks for any AI capability as a named deliverable, even if most of the
items are hardware. Examples that ARE AI tenders:
- "CCTV Camera, PTZ Camera, AI Intrusion Detection System" (AI video analytics is a named item)
- "OCR Based Legacy Records Digitization" (OCR / document AI service)
- "AI/ML as a Service", "AI Assistant subscription", "AI system for colonoscopy", "GPU platform for AI"

Answer is_ai = false only when AI is not a deliverable: plain hardware with no AI function named
(desktop PCs, scanners, NAS, UPS), books or training about AI, "AI-ready" processors, or names like AIIMS.

Categories: genai (LLMs, chatbots, AI assistants), cv (computer vision, video analytics, medical imaging),
speech (speech, translation, NLP, Indic languages), pred (ML, predictive analytics, AI/ML services),
doc (OCR, document AI, digitisation), infra (GPUs, AI compute, MLOps), adv (AI strategy, PMU, CoE).

The reason must describe only what the title or document says. Never invent scope.

Fit (0-100) for our team: 85-100 only when AI services or software are the main deliverable and match our focus;
50-80 when AI is one part of a larger hardware or works tender; below 40 for hardware-led supply.
Reply in JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "is_ai": {"type": "boolean"},
        "confidence": {"type": "number"},
        "categories": {"type": "array", "items": {"type": "string", "enum": CATEGORIES}},
        "reason": {"type": "string"},
        "fit": {"type": "integer"},
    },
    "required": ["is_ai", "confidence", "categories", "reason", "fit"],
}


def _prompt(t: dict, focus: str, doc_text: str | None) -> str:
    parts = [
        f"Our focus: {focus.strip()}",
        "",
        f"Portal: {t.get('portal_name')}",
        f"Buyer: {t.get('org')}",
        f"Title: {t.get('title')}",
    ]
    if t.get("work_description"):
        parts.append(f"Work description: {t['work_description']}")
    if t.get("type"):
        parts.append(f"Type: {t['type']}")
    if doc_text:
        parts += ["", "Extract from the bid document:", doc_text]
    parts += ["", "Return: is_ai, confidence (0 to 1), categories (from the list), reason (one sentence, plain English),",
              "fit (0 to 100: how well this matches our focus; low for hardware-only supply)."]
    return "\n".join(parts)


class Classifier:
    def __init__(self, cfg: dict, ollama: dict):
        self.cfg, self.ollama = cfg, ollama
        self.llm_ok: bool | None = None

    def check_llm(self) -> bool:
        import httpx
        try:
            r = httpx.get(self.ollama["url"].rstrip("/") + "/api/tags", timeout=5)
            names = [m.get("name", "") for m in r.json().get("models", [])]
            want = self.ollama["model"]
            ok = any(n == want or n.split(":")[0] == want.split(":")[0] for n in names)
            if not ok:
                log.warning("Ollama is running but model %s is not pulled. Run: ollama pull %s", want, want)
            self.llm_ok = ok
        except Exception:
            log.warning("Ollama is not reachable at %s. Using keyword results only.", self.ollama["url"])
            self.llm_ok = False
        return self.llm_ok

    def _llm(self, t: dict, doc_text: str | None) -> dict:
        import httpx
        body = {
            "model": self.ollama["model"], "stream": False, "format": SCHEMA, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": _prompt(t, self.cfg.get("our_focus", ""), doc_text)}],
        }
        url = self.ollama["url"].rstrip("/") + "/api/chat"
        timeout = float(self.ollama.get("timeout_seconds", 180))
        r = httpx.post(url, json=body, timeout=timeout)
        if r.status_code == 400:            # older Ollama without JSON-schema support
            body["format"] = "json"
            r = httpx.post(url, json=body, timeout=timeout)
        r.raise_for_status()
        data = json.loads(r.json()["message"]["content"])
        data["categories"] = [c for c in data.get("categories", []) if c in CATEGORIES]
        data["confidence"] = max(0.0, min(1.0, float(data.get("confidence", 0))))
        data["fit"] = int(max(0, min(100, int(data.get("fit", 0)))))
        return data

    def classify(self, t: dict, doc_text: str | None = None) -> dict:
        text = " ".join(x for x in [t.get("title"), t.get("work_description"), t.get("items"), t.get("category")] if x)
        score, hits, cats = keyword_score(text + " " + (doc_text or "")[:3000])
        base = {"keyword_score": score, "keywords": hits[:8]}
        if score < int(self.cfg.get("keyword_threshold", 3)):
            return {**base, "is_ai": False, "confidence": 0.0, "categories": [], "reason": "No AI keywords in the title or scope.",
                    "fit": 0, "method": "keywords", "stage": "filtered"}
        if self.llm_ok is None:
            self.check_llm()
        if self.llm_ok:
            try:
                res = self._llm(t, doc_text)
                res["is_ai"] = bool(res.get("is_ai")) and res["confidence"] >= float(self.cfg.get("min_confidence", 0.6))
                if not res["is_ai"] and named_ai(text):
                    # Small models sometimes call a named AI product "just hardware". A title that names an AI
                    # deliverable outright (AI platform, AI inferencing system, AI detection system) stays in.
                    res["is_ai"] = True
                    res["confidence"] = max(res["confidence"], 0.7)
                    res["fit"] = max(int(res.get("fit") or 0), 55)
                    res["categories"] = res.get("categories") or cats or ["infra"]
                    res["reason"] = "The title names an AI deliverable. " + str(res.get("reason") or "")
                    res["override"] = "named_ai"
                if res["is_ai"] and not res["categories"]:
                    res["categories"] = cats or ["pred"]
                return {**base, **res, "method": f"llm:{self.ollama['model']}", "stage": "llm"}
            except Exception as e:
                log.warning("LLM failed for %s (%s). Falling back to keywords.", t.get("id"), e)
        conf = min(0.9, 0.3 + score / 12)
        is_ai = score >= 4
        return {**base, "is_ai": is_ai, "confidence": round(conf, 2), "categories": cats,
                "reason": "Keyword match only (LLM not available): " + ", ".join(hits[:4]), "fit": 50 if is_ai else 0,
                "method": "keywords", "stage": "keywords"}
