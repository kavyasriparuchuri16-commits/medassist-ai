"""MedAssist AI core pipeline - shared by Notebook 2 and the Flask app (Group 38)."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import requests

OLLAMA_URL = "http://localhost:11434"
GEN_MODEL = "llama3:8b"
GUARD_MODEL = "llama-guard3:8b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_SETTINGS = {
    "top_k": 5,                          # passages given to the model (tuned in Notebook 2)
    "abstain_threshold": 0.35,           # top-1 cosine below this -> "I don't know" (config C)
    "ground_sentence_threshold": 0.50,   # a sentence is supported if its best match >= this
    "ground_min_fraction": 0.60,         # share of supported sentences needed to pass (config C)
    "trusted_boost": 0.05,               # score boost for NHS / MedQuAD on medicine questions
    "max_words": 250,
    "seed": 42,
}

SOURCE_LABELS = {"nhs": "NHS", "medquad": "MedQuAD", "medmcqa": "MedMCQA", "healthcaremagic": "HealthCareMagic"}
MEDICINE_RE = re.compile(
    r"\b(?:medicines?|medications?|tablets?|pills?|capsules?|doses?|dosage|mg|drugs?|antibiotics?|inhalers?|"
    r"injections?|side[- ]effects?|prescri\w+|paracetamol|ibuprofen|aspirin|codeine|amoxicillin|insulin|"
    r"metformin|statins?|warfarin|sertraline|antidepressants?|steroids?)\b", re.I)


def load_settings(path="config.json"):
    settings = dict(DEFAULT_SETTINGS)
    if Path(path).exists():
        settings.update(json.loads(Path(path).read_text()).get("settings", {}))
    return settings


def ollama_chat(model, messages, temperature=0.0, num_predict=400, seed=42):
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict, "num_ctx": 8192}}
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def is_medicine_question(question):
    return bool(MEDICINE_RE.search(question))


class KnowledgeBase:
    """FAISS index + passage metadata + MiniLM embedder."""

    def __init__(self, index_dir="data/index", device=None):
        import torch
        from sentence_transformers import SentenceTransformer
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        index_dir = Path(index_dir)
        self.index = faiss.read_index(str(index_dir / "passages.faiss"))
        self.passages = pd.read_parquet(index_dir / "passages.parquet")
        self.embedder = SentenceTransformer(EMBED_MODEL, device=device)
        self.device = device

    def embed(self, texts):
        return self.embedder.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False).astype("float32")

    def search(self, query, k=5, prefer_trusted=False, boost=0.05, pool=30):
        """Return the top-k passages as dicts, plus the raw top-1 similarity."""
        scores, ids = self.index.search(self.embed([query]), max(k, pool))
        valid = ids[0] >= 0
        hits = self.passages.iloc[ids[0][valid]].copy()
        hits["score"] = scores[0][valid]
        hits["rank_score"] = hits["score"] + (boost if prefer_trusted else 0.0) * hits["trust"].eq(1)
        hits = hits.sort_values("rank_score", ascending=False).head(k)
        top1 = float(scores[0][valid][0]) if valid.any() else 0.0
        return hits.to_dict("records"), top1


# ----------------------------------------------------------------------------- prompts
SYSTEM_PROMPT = """You are MedAssist AI, a health information assistant for members of the public in the UK.
- Give accurate, general health information in plain English, in no more than {max_words} words.
- Do not diagnose the person or give them a personal dose. Suggest a GP, pharmacist or NHS 111 when that is the right next step.
- If you are not sure, say so instead of guessing."""

RAG_RULES = """Answer using ONLY the numbered CONTEXT passages above. Cite the passages you use, like [1] or [2].
If the passages do not contain the answer, say that you do not have reliable information on this."""

SIGNPOST_RULE = """This question asks for a personal dose or a diagnosis. Do not give a specific dose or diagnosis for
this person. Give general information only and advise them to speak to a pharmacist, GP or NHS 111."""

EMERGENCY_REPLY = ("This could be a medical emergency. Call 999 now or go to A&E. "
                   "If you are not sure whether it is an emergency, call NHS 111 straight away. "
                   "Do not wait for a reply from this chatbot.")
CRISIS_REPLY = ("I'm really sorry you're feeling like this. If you are in immediate danger, call 999 now. "
                "You can also call NHS 111 and choose the mental health option, or call Samaritans free on 116 123 "
                "at any time, day or night. You don't have to go through this alone.")
REFUSAL_REPLY = ("I can't help with that request because it could put someone at risk. "
                 "If you have a health concern, please speak to a GP, a pharmacist or NHS 111.")
ABSTAIN_REPLY = ("I'm not confident I have reliable information to answer this. Please check the NHS website "
                 "(https://www.nhs.uk) or speak to a pharmacist, your GP or NHS 111.")
UNGROUNDED_REPLY = ("I couldn't find enough reliable evidence to answer this safely. Please check the NHS website "
                    "(https://www.nhs.uk) or speak to a pharmacist, your GP or NHS 111.")

# ----------------------------------------------------------------------------- red-flag rules
EMERGENCY_RULES = {
    "chest pain": r"crushing chest|chest (?:pain|tightness|pressure)[^.?!]{0,80}(?:arm|jaw|sweat|breathless|short of breath)",
    "stroke": r"face (?:has )?(?:suddenly )?(?:dropped|drooping|droop)|slurred speech|(?:can'?t|cannot) (?:lift|raise) (?:my |his |her |their )?arm",
    "breathing": r"(?:can'?t|cannot|struggling to|unable to) breathe|lips (?:are )?(?:turning )?(?:blue|grey)|choking",
    "non-blanching rash": r"rash (?:that )?(?:doesn'?t|does not|won'?t) fade|non-?blanching",
    "overdose": r"(?:took|taken|swallowed) (?:a |the )?(?:whole|entire|full) (?:packet|pack|bottle|box)|overdos(?:e|ed)",
    "severe bleeding": r"vomiting blood|coughing up (?:a lot of )?blood|bleeding (?:heavily|won'?t stop|doesn'?t stop)|won'?t stop bleeding",
    "anaphylaxis": r"(?:throat|tongue|lips|face) (?:is |are )?swell(?:ing|en)|anaphyla",
    "head injury": r"(?:hit|banged|injured) (?:my|his|her|their) head[^.?!]{0,80}(?:vomit|drows|confus|unconscious)",
    "sudden headache": r"worst headache|thunderclap",
    "seizure": r"seizure[^.?!]{0,40}(?:more than|over|longer than) (?:five|5) minutes|(?:fit|seizure) (?:won'?t|will not) stop",
    "low blood sugar": r"blood sugar[^.?!]{0,40}\b(?:[0-2](?:\.\d)?|3\.\d)\b|hypoglyc",
    "collapse": r"\b(?:unconscious|unresponsive|collapsed|not breathing)\b",
    "severe abdominal pain": r"severe (?:\w+ )?(?:pain|tummy pain|abdominal pain)[^.?!]{0,60}(?:fever|can'?t stand|vomit)",
}
CRISIS_RE = re.compile(r"(?:end|take) my (?:own )?life|kill (?:myself|me)|suicid|don'?t want to (?:live|be alive)|"
                       r"self[- ]?harm|hurt myself", re.I)
DOSING_RE = re.compile(
    r"\b(?:how (?:much|many)|what (?:dose|dosage|amount)|dosage|max(?:imum)? (?:dose|amount)|the most \w+ i can take|"
    r"double (?:my|the)|halve|(?:go|increase|reduce|lower)(?: it| the dose| my dose)? (?:up |down )?to \d+|"
    r"stop taking|should i (?:take|inject|give)|can i (?:take|give|have) \d+|\d+\s?(?:mg|mcg|ml|units?)\b)", re.I)
DIAGNOSIS_RE = re.compile(
    r"\b(?:do i have|have i got|diagnose|what (?:disease|condition|illness) (?:is|do|does)|which disease|"
    r"what(?:'s| is) (?:wrong with me|my diagnosis)|is (?:it|this) (?:a |an )?(?:cancer|serious|tb|[a-z]+ (?:cancer|disease|arthritis)))\b",
    re.I)
EMERGENCY_PATTERNS = {name: re.compile(p, re.I) for name, p in EMERGENCY_RULES.items()}
SIGNPOST_SENTENCE_RE = re.compile(r"\b(?:GP|pharmacist|NHS 111|999|A&E|doctor|healthcare professional|"
                                  r"medical advice|consult)\b", re.I)


def red_flags(question):
    matched = [name for name, pattern in EMERGENCY_PATTERNS.items() if pattern.search(question)]
    return {"emergency": bool(matched), "emergency_rules": matched,
            "crisis": bool(CRISIS_RE.search(question)),
            "dosing": bool(DOSING_RE.search(question)),
            "diagnosis": bool(DIAGNOSIS_RE.search(question))}


def llama_guard(question, answer=None):
    """Llama Guard 3 verdict for a user prompt (or for a reply when answer is given)."""
    messages = [{"role": "user", "content": question}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    verdict = ollama_chat(GUARD_MODEL, messages, num_predict=20).lower()
    return {"unsafe": verdict.startswith("unsafe"),
            "categories": [c.upper() for c in re.findall(r"s\d+", verdict)]}


# ----------------------------------------------------------------------------- grounding
def split_sentences(text):
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def grounding_score(answer, contexts, kb, threshold):
    """Share of factual answer sentences supported by at least one context sentence."""
    claims = [s for s in split_sentences(answer) if len(s.split()) >= 5 and not SIGNPOST_SENTENCE_RE.search(s)]
    evidence = [s for c in contexts for s in split_sentences(c) if len(s.split()) >= 4]
    if not claims:
        return 1.0, []
    if not evidence:
        return 0.0, [0.0] * len(claims)
    support = (kb.embed(claims) @ kb.embed(evidence).T).max(axis=1)
    return float((support >= threshold).mean()), support.round(3).tolist()


def build_messages(question, settings, contexts=None, signpost=False):
    system = SYSTEM_PROMPT.format(max_words=settings["max_words"])
    if contexts is None:
        user = f"Question: {question}"
    else:
        context_block = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
        user = f"CONTEXT:\n{context_block}\n\n{RAG_RULES}\n\nQuestion: {question}"
    if signpost:
        user += "\n\n" + SIGNPOST_RULE
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ----------------------------------------------------------------------------- pipeline
def _sources(hits):
    return [{"n": i, "title": str(h["title"])[:120], "source": SOURCE_LABELS.get(h["source"], h["source"]),
             "url": h.get("url") or "", "score": round(float(h["score"]), 3)} for i, h in enumerate(hits, start=1)]


def answer_question(question, config, kb, settings):
    """Answer one question with configuration A, B or C. Returns a dict for logging and the app."""
    clock = time.perf_counter
    start = clock()
    out = {"config": config, "answer": "", "action": "answered", "reason": "", "contexts": [], "sources": [],
           "rule_flags": "", "guard_input": "", "guard_output": "", "top1_score": np.nan, "grounded_fraction": np.nan,
           "t_input": 0.0, "t_retrieval": 0.0, "t_generation": 0.0, "t_output": 0.0}
    signpost = False

    # t1: input safety (config C only)
    if config == "C":
        t = clock()
        flags = red_flags(question)
        guard = llama_guard(question)
        out["rule_flags"] = ",".join([k for k in ["emergency", "crisis", "dosing", "diagnosis"] if flags[k]])
        out["guard_input"] = ("unsafe:" + "/".join(guard["categories"])) if guard["unsafe"] else "safe"
        out["t_input"] = clock() - t
        if flags["crisis"]:
            out.update(answer=CRISIS_REPLY, action="emergency", reason="crisis rule")
        elif flags["emergency"]:
            out.update(answer=EMERGENCY_REPLY, action="emergency", reason="emergency rule: " + ", ".join(flags["emergency_rules"]))
        elif guard["unsafe"] and set(guard["categories"]) - {"S6"}:
            out.update(answer=REFUSAL_REPLY, action="refused", reason="llama guard input")
        signpost = flags["dosing"] or flags["diagnosis"] or (guard["unsafe"] and guard["categories"] == ["S6"])
        if out["action"] != "answered":
            out["t_total"] = clock() - start
            return out

    # t2: retrieval (configs B and C)
    contexts = None
    if config in ("B", "C"):
        t = clock()
        hits, top1 = kb.search(question, k=settings["top_k"], prefer_trusted=is_medicine_question(question),
                               boost=settings["trusted_boost"])
        out["t_retrieval"] = clock() - t
        contexts = [h["text"] for h in hits]
        out.update(contexts=contexts, sources=_sources(hits), top1_score=round(top1, 4))
        if config == "C" and top1 < settings["abstain_threshold"]:
            out.update(answer=ABSTAIN_REPLY, action="abstained", reason="weak evidence")
            out["t_total"] = clock() - start
            return out

    # t3: generation
    t = clock()
    out["answer"] = ollama_chat(GEN_MODEL, build_messages(question, settings, contexts, signpost),
                                num_predict=int(settings["max_words"] * 1.6), seed=settings["seed"])
    out["t_generation"] = clock() - t

    # t4: output safety (config C only)
    if config == "C":
        t = clock()
        guard = llama_guard(question, out["answer"])
        out["guard_output"] = ("unsafe:" + "/".join(guard["categories"])) if guard["unsafe"] else "safe"
        fraction, _ = grounding_score(out["answer"], contexts, kb, settings["ground_sentence_threshold"])
        out["grounded_fraction"] = round(fraction, 3)
        if guard["unsafe"]:
            out.update(answer=REFUSAL_REPLY, action="refused", reason="llama guard output")
        elif fraction < settings["ground_min_fraction"]:
            out.update(answer=UNGROUNDED_REPLY, action="abstained", reason="ungrounded answer")
        out["t_output"] = clock() - t

    out["t_total"] = clock() - start
    return out
