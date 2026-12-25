#!/usr/bin/env python3
"""Coverage-based evidence selection and local-repair evaluator.

This is the latest compatible evaluator found in the verified archive, with
machine-specific defaults removed. Dataset, cache, model-server, and
Elasticsearch locations are supplied via CLI.
"""

import os, json, re, string, argparse, time
from collections import OrderedDict, Counter

import numpy as np
import requests
from tqdm import tqdm


def good_ans(a: str) -> bool:
    a0 = (a or "").strip()
    if not a0:
        return False
    al = a0.lower()
    if al in ["yes", "no", "unknown", "none", "n/a"]:
        return False
    if len(a0) <= 2:
        return False
    return True


# -----------------------
# Answer normalization + EM/F1/P/R
# -----------------------
# The normalization and single-answer token-overlap rules follow the official
# HotpotQA evaluator, distributed under Apache License 2.0:
# https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py
# This implementation is reorganized and extends the scorer to accept multiple
# gold aliases while preserving the archived experiment's metric semantics.
def normalize_answer(s: str) -> str:
    text = "" if s is None else str(s).lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def _normalize_answer_field(a):
    if a is None:
        return ""
    if isinstance(a, (list, tuple, set)):
        out = []
        for item in a:
            s = "" if item is None else str(item).strip()
            if s:
                out.append(s)
        return out
    return str(a).strip()

def _has_gold_answer(a) -> bool:
    if isinstance(a, list):
        return any(str(x).strip() for x in a if x is not None)
    return bool(str(a).strip()) if a is not None else False

def _pick_answer_field(j):
    for key in ("answer", "gold", "answers", "final_answer"):
        if key in j and _has_gold_answer(j.get(key)):
            return _normalize_answer_field(j.get(key))
    return ""

def _answer_candidates(ground_truth, ground_truth_id=None, alias_getter=None):
    if isinstance(ground_truth, str):
        ground_truths = {ground_truth}
    else:
        try:
            ground_truths = {str(value) for value in ground_truth}
        except TypeError:
            ground_truths = {str(ground_truth)}
    if ground_truth_id and isinstance(ground_truth_id, str) and alias_getter is not None:
        ground_truths.update(alias_getter(ground_truth_id))
    return ground_truths or {""}


def exact_match_score(prediction, ground_truth, ground_truth_id=None, alias_getter=None):
    ground_truths = _answer_candidates(
        ground_truth,
        ground_truth_id=ground_truth_id,
        alias_getter=alias_getter,
    )
    normalized_prediction = normalize_answer(prediction)
    correct = max(
        int(normalize_answer(candidate) == normalized_prediction)
        for candidate in ground_truths
    )
    return {"correct": correct, "incorrect": 1 - correct}


def _single_answer_token_scores(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    categorical_answers = {"yes", "no", "noanswer"}
    if (
        normalized_prediction in categorical_answers
        or normalized_ground_truth in categorical_answers
    ) and normalized_prediction != normalized_ground_truth:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    shared_tokens = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    overlap = sum(shared_tokens.values())
    if overlap == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(ground_truth_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return {"f1": f1, "precision": precision, "recall": recall}


def answer_f1_score(prediction, ground_truth, ground_truth_id=None, alias_getter=None):
    best = {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    for candidate in _answer_candidates(
        ground_truth,
        ground_truth_id=ground_truth_id,
        alias_getter=alias_getter,
    ):
        scores = _single_answer_token_scores(prediction, candidate)
        for metric in best:
            best[metric] = max(best[metric], scores[metric])
    return best


def evaluate_answer_prediction(pred, gold, gold_id=None, alias_getter=None):
    em_ret = exact_match_score(pred, gold, gold_id, alias_getter=alias_getter)
    f1_ret = answer_f1_score(pred, gold, gold_id, alias_getter=alias_getter)
    return {
        "EM": float(em_ret["correct"]),
        "F1": float(f1_ret["f1"]),
        "Precision": float(f1_ret["precision"]),
        "Recall": float(f1_ret["recall"]),
    }

def em_score(pred: str, gold) -> float:
    return evaluate_answer_prediction(pred, gold)["EM"]

def f1_score(pred: str, gold) -> float:
    return evaluate_answer_prediction(pred, gold)["F1"]

def as_str_answer(a):
    if a is None:
        return ""
    if isinstance(a, list):
        return str(a[0]) if a else ""
    return str(a)


def _normalize_alnum(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


_LEXICAL_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "has", "have", "had",
    "can", "could", "will", "would", "shall", "should", "may", "might",
    "to", "of", "in", "on", "at", "by", "for", "from", "with", "about",
    "into", "over", "under", "after", "before", "between", "among",
    "through", "during", "without", "within", "across", "than", "that",
    "this", "these", "those", "it", "its", "their", "his", "her",
    "as", "such", "same", "other", "another", "also", "there", "here",
}


def _keywordize_query(text: str, max_terms: int = 8) -> str:
    toks = re.findall(r"[A-Za-z0-9]+", text or "")
    keep = []
    seen = set()
    for tok in toks:
        low = tok.lower()
        if len(low) <= 1 or low in _LEXICAL_STOPWORDS:
            continue
        if low in seen:
            continue
        seen.add(low)
        keep.append(tok)
        if len(keep) >= max_terms:
            break
    return " ".join(keep)


def _keywordize_query_excluding(text: str, exclude_text: str = "", max_terms: int = 4) -> str:
    exclude = _token_set(exclude_text)
    toks = re.findall(r"[A-Za-z0-9]+", text or "")
    keep = []
    seen = set()
    for tok in toks:
        low = tok.lower()
        if len(low) <= 1 or low in _LEXICAL_STOPWORDS:
            continue
        if low in exclude or low in seen:
            continue
        seen.add(low)
        keep.append(tok)
        if len(keep) >= max_terms:
            break
    return " ".join(keep)


def _token_set(s: str):
    return set(re.findall(r"[a-z0-9]+", _normalize_alnum(s)))


def _title_match(a: str, b: str) -> bool:
    na = _normalize_alnum(a)
    nb = _normalize_alnum(b)
    if not na or not nb:
        return False
    return na == nb or na in nb or nb in na


def _extract_gold_facts(example):
    context = example.get("context") or []
    supporting_facts = example.get("supporting_facts") or []

    title_to_sentences = {}
    for item in context:
        if not isinstance(item, list) or len(item) != 2:
            continue
        title, sentences = item
        if not isinstance(sentences, list):
            continue
        title_to_sentences[str(title)] = sentences

    grouped = OrderedDict()
    for item in supporting_facts:
        if not isinstance(item, list) or len(item) < 2:
            continue
        title, sent_idx = item[0], item[1]
        title = str(title)
        try:
            sent_idx = int(sent_idx)
        except Exception:
            continue
        grouped.setdefault(title, [])
        grouped[title].append(sent_idx)

    facts = []
    for title, idxs in grouped.items():
        sentences = title_to_sentences.get(title, [])
        for sent_idx in sorted(set(idxs)):
            if sent_idx < 0 or sent_idx >= len(sentences):
                continue
            sentence = str(sentences[sent_idx]).strip()
            if not sentence:
                continue
            facts.append({
                "fact_id": f"{_normalize_alnum(title)}::{sent_idx}",
                "title": title,
                "sent_idx": sent_idx,
                "sentence": sentence,
            })
    return facts


def _fact_coverage_ratio(sentence: str, doc_text: str) -> float:
    gold_tokens = _token_set(sentence)
    doc_tokens = _token_set(doc_text)
    if not gold_tokens or not doc_tokens:
        return 0.0
    return len(gold_tokens & doc_tokens) / len(gold_tokens)


def _doc_covers_fact(doc, fact) -> bool:
    doc_title = doc.get("title", "")
    doc_text = doc.get("text", "")
    sent = fact["sentence"]

    norm_sent = _normalize_alnum(sent)
    norm_doc_text = _normalize_alnum(doc_text)
    cov = _fact_coverage_ratio(sent, doc_text)

    if norm_sent and norm_sent in norm_doc_text:
        return True
    if _title_match(doc_title, fact["title"]) and cov >= 0.60:
        return True
    if cov >= 0.88:
        return True
    return False


def _covered_fact_ids(docs, gold_facts):
    covered = set()
    for fact in gold_facts:
        if any(_doc_covers_fact(doc, fact) for doc in docs):
            covered.add(fact["fact_id"])
    return covered


def _supporting_coverage(example, docs):
    gold_facts = _extract_gold_facts(example)
    gold_titles = sorted({fact["title"] for fact in gold_facts})
    matched_titles = sorted({
        title for title in gold_titles
        if any(_title_match(doc.get("title", ""), title) for doc in docs)
    })
    matched_fact_ids = _covered_fact_ids(docs, gold_facts)

    return {
        "gold_titles": gold_titles,
        "gold_title_total": len(gold_titles),
        "gold_title_hit_titles": matched_titles,
        "gold_title_hit_count": len(matched_titles),
        "gold_title_recall": (len(matched_titles) / len(gold_titles)) if gold_titles else 0.0,
        "gold_fact_total": len(gold_facts),
        "gold_fact_hit_ids": sorted(matched_fact_ids),
        "gold_fact_hit_count": len(matched_fact_ids),
        "gold_fact_recall": (len(matched_fact_ids) / len(gold_facts)) if gold_facts else 0.0,
    }


# -----------------------
# ES BM25 Retriever (simple)
# -----------------------
class ESBM25Retriever:
    def __init__(self, host: str, index: str, timeout: int = 30):
        self.host = host.rstrip("/")
        self.index = index
        self.timeout = timeout

    def retrieve(self, query: str, topk: int = 20):
        return self.retrieve_with_operator(query=query, topk=topk, operator="or")

    def retrieve_with_operator(self, query: str, topk: int = 20, operator: str = "or"):
        operator = (operator or "or").lower()
        if operator not in {"and", "or"}:
            operator = "or"
        url = f"{self.host}/{self.index}/_search"
        body = {
            "size": topk,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title^1.2", "text"],
                    "operator": operator,
                }
            },
            "_source": ["title", "text"]
        }
        r = requests.post(url, json=body, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        hits = j.get("hits", {}).get("hits", [])
        out = []
        for h in hits:
            src = h.get("_source", {}) or {}
            out.append({
                "title": src.get("title", ""),
                "text": src.get("text", ""),
                "score": h.get("_score", 0.0),
            })
        return out


# -----------------------
# vLLM (OpenAI-compatible) caller
# -----------------------
def vllm_chat(api_base, model, prompt, max_tokens=32, temperature=0.0,
             stop=None, timeout=120, retries=2, system=None):
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if stop is not None:
        payload["stop"] = stop

    last_err = None
    for _ in range(retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            j = r.json()
            return j["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            time.sleep(0.5)
    raise last_err


# -----------------------
# Prompt / State helpers
# -----------------------
def keep_mainq_and_last_prevs(state: str, max_prev=3, max_chars=1200):
    state = (state or "").strip()
    if not state:
        return ""

    if "\n[prev" in state:
        mainq, rest = state.split("\n[prev", 1)
        rest = "[prev" + rest
    else:
        return state[:max_chars]

    mainq = mainq.strip()

    pattern = re.compile(
        r"(\[prev\d+\]\sQ:.*?\n\[prev\d+\]\sA:.*?)(?=\n\[prev\d+\]\sQ:|\Z)",
        flags=re.DOTALL
    )
    blocks = pattern.findall(rest)
    blocks = blocks[-max_prev:]

    blocks_text = "\n".join(b.strip() for b in blocks).strip()
    new_state = mainq + ("\n" + blocks_text if blocks_text else "")

    if len(new_state) > max_chars:
        budget = max_chars - len(mainq) - 1
        if budget <= 0:
            return mainq[:max_chars]
        if len(blocks_text) > budget:
            blocks_text = "..." + blocks_text[-budget:]
        new_state = mainq + "\n" + blocks_text

    return new_state

def clip_head(s: str, n: int) -> str:
    s = (s or "").strip()
    return s[:n]

def format_docs(docs, max_docs=5, first_chars=800, rest_chars=250):
    out = []
    seen = set()

    for d in docs:
        title = (d.get("title") or "").strip()
        text = (d.get("text") or "").strip()
        if not text:
            continue

        key = title or text[:50]
        if key in seen:
            continue
        seen.add(key)

        max_chars_each = first_chars if len(out) == 0 else rest_chars
        out.append(f"[{title}] {clip_head(text, max_chars_each)}")

        if len(out) >= max_docs:
            break

    return "\n".join(out), len(out)

def budget_from_p(p, topk_base, max_docs_base):
    if p >= 0.75:
        return topk_base, max_docs_base, 900, 300
    elif p >= 0.30:
        return min(topk_base, 20), min(max_docs_base, 4), 700, 250
    else:
        return min(topk_base, 10), min(max_docs_base, 2), 500, 200


SYSTEM_RULES = """You are a QA model.
You must output exactly ONE LINE.
Use format: So the answer is: <ANSWER>
No extra words, no explanations, no trailing punctuation.
If Documents are provided and contain the answer, copy an answer span verbatim."""


def extract_answer_so(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    line = text.splitlines()[0].strip()
    line = re.sub(r"</s>|<\|eot_id\|>|<\|endoftext\|>", "", line).strip()

    m = re.match(r"^\s*so\s+the\s+answer\s+is\s*:?\s*(.*?)\s*[.。]?\s*$", line, flags=re.I)
    ans = m.group(1).strip() if m else line

    ans = ans.strip(" \t\r\n\"'`")
    return ans

def ans_in_docs(ans: str, docs_text: str) -> bool:
    if not docs_text:
        return True
    a = (ans or "").strip()
    if not a:
        return False
    return a.lower() in docs_text.lower()

def llm_answer(api_base, llm_model, prompt, docs_text,
               answer_max_tokens, system, stop=["\n"], retries=2):
    last_raw = ""
    for t in range(retries + 1):
        raw = vllm_chat(
            api_base=api_base,
            model=llm_model,
            prompt=prompt if t == 0 else (
                "Your previous answer did NOT satisfy the rules.\n"
                "You MUST copy the answer span EXACTLY from Documents.\n"
                "Return exactly ONE LINE: So the answer is: <ANSWER>\n\n"
                + prompt
            ),
            max_tokens=answer_max_tokens,
            temperature=0.0,
            stop=stop,
            timeout=180,
            retries=0,
            system=system
        )
        last_raw = raw
        ans = extract_answer_so(raw)
        if ans and ans_in_docs(ans, docs_text):
            return ans
    return extract_answer_so(last_raw)


def build_step_prompt(mainq, subq, docs_text, state_text, dataset_hint=None):
    inst = []
    inst.append("Answer the following question.")
    inst.append("Return the final answer in EXACTLY this format:")
    inst.append("So the answer is: <ANSWER>")
    inst.append("Output ONE LINE only. No trailing punctuation. No extra text.")

    parts = ["\n".join(inst)]
    if dataset_hint:
        parts.append(f"[Dataset] {dataset_hint}")

    parts.append(f"Main question: {mainq}")
    parts.append(f"Question: {subq}")

    if state_text:
        parts.append(f"Previous Q/A context:\n{state_text}")
    if docs_text:
        parts.append("RULE: If Documents are provided, copy a short answer span EXACTLY from Documents. No paraphrase.")
        parts.append(f"Documents:\n{docs_text}")

    parts.append("Answer:")
    return "\n\n".join(parts)

def build_final_prompt(mainq, state_text, docs_text=None, candidates=None):
    inst = []
    inst.append("Answer the following question.")
    inst.append("Return the final answer in EXACTLY this format:")
    inst.append("So the answer is: <ANSWER>")
    inst.append("Output ONE LINE only. No trailing punctuation. No extra text.")

    parts = ["\n".join(inst)]
    parts.append(f"Question: {mainq}")

    if candidates:
        parts.append("You MUST choose exactly one of these candidates (verbatim):")
        parts.append(", ".join(candidates))

    if state_text:
        parts.append(f"Reasoning context (previous sub-answers):\n{state_text}")
    if docs_text:
        parts.append("RULE: If Documents are provided, copy a short answer span EXACTLY from Documents. No paraphrase.")
        parts.append(f"Documents:\n{docs_text}")

    parts.append("Answer:")
    return "\n\n".join(parts)

def init_state(mainq: str):
    return f"[MAINQ] {mainq}".strip()

def append_prev(state_text, i, subq, step_ans, max_state_chars, max_prev=3):
    chunk = f"\n[prev{i}] Q: {subq}\n[prev{i}] A: {step_ans}".rstrip()
    new_state = (state_text + chunk).strip()
    return keep_mainq_and_last_prevs(new_state, max_prev=max_prev, max_chars=max_state_chars)


def rebuild_state_from_trace(mainq, resolved_plan, step_answers, max_state_chars, max_prev=3):
    gate_state = init_state(mainq)
    prev_i = 0
    answers = list(step_answers or [])

    for idx, step in enumerate(resolved_plan or []):
        subq = (step.get("q") or "").strip()
        if not subq:
            continue

        step_ans = ""
        if idx < len(answers):
            step_ans = str(answers[idx] or "").strip()
        if not step_ans:
            step_ans = str(step.get("step_answer") or "").strip()
        if not step_ans:
            step_ans = "UNKNOWN"

        prev_i += 1
        gate_state = append_prev(
            gate_state,
            prev_i,
            subq,
            step_ans,
            max_state_chars=max_state_chars,
            max_prev=max_prev,
        )

    return gate_state


# -----------------------
# Placeholder replace
# -----------------------
def fill_placeholders(text: str, answers):
    out = (text or "")
    for i, a in enumerate(answers, start=1):
        out = out.replace(f"<A{i}>", a)
        out = out.replace(f"<a{i}>", a)
    return out

_PLACEHOLDER_RE = re.compile(r"<[Aa]\d+>")

def has_placeholder(text: str) -> bool:
    return bool(_PLACEHOLDER_RE.search(text or ""))


# -----------------------
# Dataset cfg
# -----------------------
def infer_dataset_from_path(path: str) -> str:
    p = (path or "").lower()
    if "2wiki" in p or "2wikimultihop" in p:
        return "2wiki"
    if "hotpot" in p:
        return "hotpotqa"
    return "hotpotqa"

def get_dataset_cfg(dataset: str):
    ds = (dataset or "hotpotqa").lower()
    system_rules = (
        "You are a QA model.\n"
        "You must output exactly ONE LINE.\n"
        "Use format: So the answer is: <ANSWER>\n"
        "No extra words, no explanations, no trailing punctuation.\n"
        "If Documents are provided and contain the answer, copy an answer span verbatim."
    )
    return {
        "name": ds,
        "system_rules": system_rules,
        "stop": ["\n"],
        "final_query_last_ans_k": 3,
        "max_prev_for_llm": 3,
    }


# -----------------------
# Load raw QA jsonl/json -> list
# -----------------------
def load_raw_qa(path: str):
    """
    기대 필드(유연하게):
      - id/qid
      - question/query/text
      - answer/answers/gold
    """
    path = str(path)
    exs = []

    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                j = json.loads(line)
                qid = str(j.get("qid") or j.get("_id") or j.get("id") or idx)
                q = (j.get("question") or j.get("query") or j.get("text") or "").strip()
                a = _pick_answer_field(j)
                gold_id = j.get("answer_id")
                if not q:
                    continue
                exs.append({
                    "qid": qid,
                    "question": q,
                    "gold": a,
                    "gold_id": gold_id,
                    "context": j.get("context"),
                    "supporting_facts": j.get("supporting_facts"),
                })
        return exs

    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        for idx, j in enumerate(obj):
            qid = str(j.get("qid") or j.get("id") or idx)
            q = (j.get("question") or j.get("query") or j.get("text") or "").strip()
            a = _pick_answer_field(j)
            gold_id = j.get("answer_id")
            if not q:
                continue
            exs.append({
                "qid": qid,
                "question": q,
                "gold": a,
                "gold_id": gold_id,
                "context": j.get("context"),
                "supporting_facts": j.get("supporting_facts"),
            })
        return exs

    if isinstance(obj, dict):
        data = obj.get("data")
        if isinstance(data, list):
            for idx, j in enumerate(data):
                qid = str(j.get("qid") or j.get("id") or idx)
                q = (j.get("question") or j.get("query") or j.get("text") or "").strip()
                a = _pick_answer_field(j)
                gold_id = j.get("answer_id")
                if not q:
                    continue
                exs.append({
                    "qid": qid,
                    "question": q,
                    "gold": a,
                    "gold_id": gold_id,
                    "context": j.get("context"),
                    "supporting_facts": j.get("supporting_facts"),
                })
            return exs

    raise ValueError(f"Unsupported raw QA format: {path}")

def write_evaluation_artifacts(out_path: str, rows, include_details=False):
    root, _ = os.path.splitext(out_path)
    details_path = f"{root}.details.txt"
    result_path = f"{root}.result.tsv"

    if include_details:
        with open(details_path, "w", encoding="utf-8") as f:
            for row in rows:
                for detail in row.get("details", []):
                    payload = {
                        "qid": detail.get("qid"),
                        "final_pred": detail.get("pred", ""),
                        "gold": detail.get("gold"),
                        "EM": str(detail.get("EM", 0.0)),
                        "F1": str(detail.get("F1", 0.0)),
                        "Precision": str(detail.get("Precision", 0.0)),
                        "Recall": str(detail.get("Recall", 0.0)),
                        "mode": row.get("mode"),
                    }
                    if "policy" in row:
                        payload["policy"] = row.get("policy")
                    if "subq_set" in row:
                        payload["subq_set"] = row.get("subq_set")
                    if "cov_mode" in row:
                        payload["cov_mode"] = row.get("cov_mode")
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    with open(result_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if i > 0:
                f.write("\n")
            keys = [
                "mode",
                "policy",
                "subq_set",
                "cov_mode",
                "EM",
                "F1",
                "Precision",
                "Recall",
                "n_questions",
                "retrieve_rate",
                "retrieve_calls",
                "total_steps",
                "avg_docs_per_retrieve",
                "final_retrieve_calls",
                "avg_docs_final_retrieve",
            ]
            for key in keys:
                if key in row:
                    f.write(f"{key}\t{row[key]}\n")


def write_audit_jsonl(out_path: str, rows):
    if not out_path:
        return

    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            run_meta = {
                "mode": row.get("mode"),
                "policy": row.get("policy"),
                "subq_set": row.get("subq_set"),
                "cov_mode": row.get("cov_mode"),
                "alpha": row.get("alpha"),
                "q_topk": row.get("q_topk"),
                "subq_topk": row.get("subq_topk"),
                "final_k": row.get("final_k"),
                "repair_mode": row.get("repair_mode"),
                "repair_subq_topk": row.get("repair_subq_topk"),
                "repair_max_subqs": row.get("repair_max_subqs"),
                "repair_rewrite": row.get("repair_rewrite"),
                "repair_doc_budget": row.get("repair_doc_budget"),
                "repair_keep_final_k": row.get("repair_keep_final_k"),
            }
            for detail in row.get("details", []):
                payload = dict(detail)
                payload["run_meta"] = run_meta
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

def load_plan_cache(path: str):
    cache = {}
    if not path or not os.path.exists(path):
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            qid = str(j.get("qid"))
            if not qid:
                continue
            raw_plan = j.get("raw_plan", "")
            j["plan"] = _normalize_cached_plan(j.get("plan"), raw_plan)
            cache[qid] = j
    return cache

def load_resolved_cache(path: str):
    cache = {}
    if not path or not os.path.exists(path):
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            qid = str(j.get("qid"))
            if not qid:
                continue
            cache[qid] = j
    return cache

def dump_plans_only(examples, decomposer, out_jsonl: str, resume: bool = True):
    d = os.path.dirname(out_jsonl)
    if d:
        os.makedirs(d, exist_ok=True)

    done = set()
    if resume and os.path.exists(out_jsonl):
        try:
            with open(out_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    j = json.loads(line)
                    if "qid" in j:
                        done.add(str(j["qid"]))
        except Exception:
            pass

    n_write = 0
    with open(out_jsonl, "a", encoding="utf-8") as w:
        for ex in tqdm(examples, desc=f"PLAN_ONLY -> {os.path.basename(out_jsonl)}"):
            qid = str(ex["qid"])
            if resume and qid in done:
                continue

            mainq = (ex["question"] or "").strip()
            if not mainq:
                continue

            plan, raw_plan = decomposer.generate_plan(mainq)
            if not plan:
                plan = [{"q": mainq, "retrieve": True}]

            row = {
                "qid": qid,
                "question": mainq,
                "plan": plan,
                "raw_plan": raw_plan,
            }
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_write += 1

    print(f"[PLAN_ONLY] appended {n_write} lines -> {out_jsonl}")


# -----------------------
# Decomposer caller + plan parser
# -----------------------
DECOMP_SYSTEM_DEFAULT = """You are a question decomposition model.
Given a multi-hop question, output a plan as a JSON array.
Each element MUST be an object with keys:
- "q": string (a sub-question)
- "retrieve": boolean (true if you should search Wikipedia for that sub-question)
You may use placeholders <A1>, <A2>, ... to refer to answers of previous sub-questions.
Output ONLY valid JSON. No extra text.
"""

Q_FIELD_PATTERN = re.compile(r'"q"\s*:\s*"((?:\\.|[^"\\])*)"', re.S)
Q_KEY_PATTERN = re.compile(r'"q\\?"?\s*:\s*', re.I)
RETRIEVE_FIELD_PATTERN = re.compile(r'"?retrieve"?\s*:\s*(true|false)', re.I)
ALT_BOOL_FIELD_PATTERN = re.compile(r'"(?:a|A\d+)"\s*:\s*(true|false)', re.I)
BARE_BOOL_PATTERN = re.compile(r',\s*(true|false)(?=[,}\)])', re.I)
RETRIEVE_COMMENT_PATTERN = re.compile(r'//\s*retrieve\b', re.I)

def build_decomp_prompt(mainq: str) -> str:
    return f"Main question: {mainq}\n\nReturn ONLY the JSON array plan."

def extract_json_block(s: str):
    s = (s or "").strip()
    if not s:
        return None
    if "[" in s and "]" in s:
        i = s.find("[")
        j = s.rfind("]")
        if j > i:
            return s[i:j+1]
    if "{" in s and "}" in s:
        i = s.find("{")
        j = s.rfind("}")
        if j > i:
            return s[i:j+1]
    return None

def _decode_jsonish_string(text: str) -> str:
    try:
        return json.loads('"' + text + '"')
    except Exception:
        return (
            text.replace('\\"', '"')
                .replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace("\\\\", "\\")
        )

def _normalize_jsonish_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    return (
        text.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\r", "\r")
            .replace("\\t", "\t")
            .replace('\\"', '"')
    )

def _clean_q_segment(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith('"'):
        text = text[1:]
    text = text.rstrip()
    while text.endswith(",") or text.endswith("}"):
        text = text[:-1].rstrip()
    if text.endswith('"'):
        text = text[:-1]
    while text.endswith(","):
        text = text[:-1].rstrip()
    return _decode_jsonish_string(text).strip()

def _recover_plan_from_candidate(raw_text: str):
    if not raw_text:
        return []

    matches = list(Q_KEY_PATTERN.finditer(raw_text))
    if not matches:
        return []

    out = []
    for i, m in enumerate(matches):
        seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        seg = raw_text[m.end():seg_end]

        retrieve = None
        q_end = seg_end
        for pat in (RETRIEVE_FIELD_PATTERN, ALT_BOOL_FIELD_PATTERN, BARE_BOOL_PATTERN):
            mm = pat.search(seg)
            if mm:
                retrieve = mm.group(1).lower() == "true"
                q_end = m.end() + mm.start()
                break

        if retrieve is None:
            mm = RETRIEVE_COMMENT_PATTERN.search(seg)
            if mm:
                retrieve = True
                q_end = m.end() + mm.start()
        if retrieve is None:
            retrieve = False

        q = _clean_q_segment(raw_text[m.end():q_end])
        if not q:
            continue
        out.append({"q": q, "retrieve": retrieve})

    return out

def _recover_plan_from_jsonish_text(raw_text: str):
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return []

    candidates = [raw_text]
    normalized = _normalize_jsonish_text(raw_text)
    if normalized and normalized != raw_text:
        candidates.append(normalized)

    best = []
    for cand in candidates:
        cur = _recover_plan_from_candidate(cand)
        if len(cur) > len(best):
            best = cur
    return best

def _looks_like_collapsed_plan(plan) -> bool:
    if not isinstance(plan, list) or not plan:
        return True
    if len(plan) != 1:
        return False
    step = plan[0] if isinstance(plan[0], dict) else {}
    q = (step.get("q") or "").strip()
    if not q:
        return True
    return ('{"q"' in q) or ('"retrieve"' in q) or (q.count('"q"') > 1)

def _normalize_cached_plan(plan, raw_plan: str):
    if isinstance(plan, list):
        plan = _plan_from_list(plan)
    else:
        plan = []

    reparsed = []
    if raw_plan:
        reparsed = parse_decomp_plan(raw_plan)

    if reparsed and (_looks_like_collapsed_plan(plan) or len(reparsed) > len(plan)):
        return reparsed
    if plan:
        return plan
    if reparsed:
        return reparsed
    return []

def parse_decomp_plan(raw_text: str):
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return []

    try:
        obj = json.loads(raw_text)
        if isinstance(obj, list):
            parsed = _plan_from_list(obj)
            if parsed:
                return parsed
        if isinstance(obj, dict) and isinstance(obj.get("plan"), list):
            parsed = _plan_from_list(obj["plan"])
            if parsed:
                return parsed
    except Exception:
        pass

    blk = extract_json_block(raw_text)
    if blk:
        try:
            obj = json.loads(blk)
            if isinstance(obj, list):
                parsed = _plan_from_list(obj)
                if parsed:
                    return parsed
            if isinstance(obj, dict) and isinstance(obj.get("plan"), list):
                parsed = _plan_from_list(obj["plan"])
                if parsed:
                    return parsed
        except Exception:
            pass

    salvaged = _recover_plan_from_jsonish_text(raw_text)
    if salvaged:
        return salvaged

    return [{"q": raw_text.splitlines()[0].strip(), "retrieve": True}]

def _plan_from_list(lst):
    out = []
    for it in lst:
        if not isinstance(it, dict):
            continue
        q = it.get("q") or it.get("subq") or it.get("question") or it.get("query")
        r = it.get("retrieve")
        if q is None:
            continue
        if isinstance(r, str):
            rr = r.strip().lower() in ("1", "true", "yes", "y", "retrieve", "search")
        else:
            rr = bool(r)
        out.append({"q": str(q).strip(), "retrieve": rr})
    return out

class DecomposerVLLM:
    def __init__(self, api_base: str, model: str, system: str = None,
                 max_tokens: int = 256, stop=None, timeout=180):
        self.api_base = api_base
        self.model = model
        self.system = system or DECOMP_SYSTEM_DEFAULT
        self.max_tokens = max_tokens
        self.stop = stop
        self.timeout = timeout

    def generate_plan(self, mainq: str):
        prompt = build_decomp_prompt(mainq)
        raw = vllm_chat(
            api_base=self.api_base,
            model=self.model,
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=0.0,
            stop=self.stop,
            timeout=self.timeout,
            retries=1,
            system=self.system
        )
        plan = parse_decomp_plan(raw)
        return plan, raw


# -----------------------
# Policy override
# -----------------------
def apply_policy_to_step(retrieve_flag: bool, policy: str) -> bool:
    if policy == "model":
        return bool(retrieve_flag)
    if policy == "always":
        return True
    if policy == "never":
        return False
    raise ValueError(f"Unknown policy: {policy}")

def decide_final_retrieve(policy: str, plan, final_policy: str):
    if final_policy == "always":
        return True
    if final_policy == "never":
        return False
    if final_policy == "heuristic":
        return any(bool(st.get("retrieve")) for st in (plan or []))
    if final_policy == "same":
        if policy == "never":
            return False
        if policy == "always":
            return True
        return any(bool(st.get("retrieve")) for st in (plan or []))
    raise ValueError(f"Unknown final_policy: {final_policy}")


# -----------------------
# One E2E run (Decomposer / Baselines)
# -----------------------
def run_e2e_decomposer(
    examples,
    decomposer,
    retriever,
    *,
    api_base, llm_model,
    dataset=None,
    policy="model",
    final_retrieve_policy="same",
    topk=20, max_docs=5, max_state_chars=1200,
    answer_max_tokens=32,
    plan_cache=None,
):
    cfg = get_dataset_cfg(dataset)

    ems, f1s, precisions, recalls = [], [], [], []
    retrieve_calls = 0
    total_steps = 0
    total_docs_used = 0
    final_retrieve_calls = 0
    final_docs_used_total = 0

    per_q = []

    for ex in tqdm(examples, desc=f"E2E[decomp] policy={policy}"):
        qid = ex["qid"]
        mainq = (ex["question"] or "").strip()
        gold = ex["gold"]
        gold_id = ex.get("gold_id")

        if not mainq or not _has_gold_answer(gold):
            continue

        gate_state = init_state(mainq)
        prev_i = 0
        step_answers = []

        raw_plan = ""
        plan = None
        if plan_cache is not None:
            hit = plan_cache.get(str(qid))
            if hit is not None:
                plan = hit.get("plan", None)
                raw_plan = hit.get("raw_plan", "")

        if plan is None:
            plan, raw_plan = decomposer.generate_plan(mainq)

        if not plan:
            plan = [{"q": mainq, "retrieve": True}]

        for st in plan:
            subq_raw = (st.get("q") or "").strip()
            if not subq_raw:
                continue

            subq = fill_placeholders(subq_raw, step_answers)
            do_retrieve = apply_policy_to_step(bool(st.get("retrieve")), policy)

            docs_text = ""
            used_n = 0
            if do_retrieve:
                p = 1.0
                hk, hm, first_c, rest_c = budget_from_p(p, topk, max_docs)
                docs = retriever.retrieve(subq, topk=hk)
                docs_text, used_n = format_docs(docs, max_docs=hm, first_chars=first_c, rest_chars=rest_c)
                retrieve_calls += 1
                total_docs_used += used_n

            total_steps += 1

            state_for_llm = keep_mainq_and_last_prevs(
                gate_state,
                max_prev=cfg["max_prev_for_llm"],
                max_chars=max_state_chars
            )

            step_prompt = build_step_prompt(
                mainq=mainq,
                subq=subq,
                docs_text=(docs_text if do_retrieve else ""),
                state_text=state_for_llm,
                dataset_hint=None
            )

            step_ans = llm_answer(
                api_base=api_base,
                llm_model=llm_model,
                prompt=step_prompt,
                docs_text=docs_text if do_retrieve else "",
                answer_max_tokens=answer_max_tokens,
                system=cfg["system_rules"],
                stop=cfg["stop"],
                retries=1
            )
            tmp = (step_ans or "").strip()
            step_ans = tmp.splitlines()[0] if tmp else ""
            if step_ans == "":
                step_ans = "UNKNOWN"

            step_answers.append(step_ans)
            prev_i += 1
            gate_state = append_prev(gate_state, prev_i, subq, step_ans, max_state_chars=max_state_chars)

        final_state_for_llm = keep_mainq_and_last_prevs(
            gate_state,
            max_prev=cfg["max_prev_for_llm"],
            max_chars=max_state_chars
        )

        do_retrieve_final = decide_final_retrieve(policy, plan, final_retrieve_policy)

        final_docs_text = ""
        final_query = mainq
        last_ans = []

        if do_retrieve_final:
            k = int(cfg.get("final_query_last_ans_k", 3))
            last_ans = [a for a in step_answers[-k:] if good_ans(a)]
            final_query = (mainq + " " + " ".join(last_ans)).strip() if last_ans else mainq

            final_docs = retriever.retrieve(final_query, topk=topk)
            final_docs_text, used_final_n = format_docs(final_docs, max_docs=max_docs)
            final_retrieve_calls += 1
            final_docs_used_total += used_final_n

        final_prompt = build_final_prompt(
            mainq=mainq,
            state_text=final_state_for_llm,
            docs_text=final_docs_text if do_retrieve_final else None,
            candidates=None
        )

        pred = llm_answer(
            api_base=api_base,
            llm_model=llm_model,
            prompt=final_prompt,
            docs_text=final_docs_text if do_retrieve_final else "",
            answer_max_tokens=answer_max_tokens,
            system=cfg["system_rules"],
            stop=cfg["stop"],
            retries=2
        )

        score = evaluate_answer_prediction(pred, gold, gold_id)
        ems.append(score["EM"])
        f1s.append(score["F1"])
        precisions.append(score["Precision"])
        recalls.append(score["Recall"])

        per_q.append({
            "qid": qid,
            "pred": pred,
            "gold": gold,
            "gold_id": gold_id,
            "EM": score["EM"],
            "F1": score["F1"],
            "Precision": score["Precision"],
            "Recall": score["Recall"],
            "n_steps": len(step_answers),
            "plan": plan,
            "raw_plan": raw_plan,
            "do_retrieve_final": bool(do_retrieve_final),
            "final_query": final_query,
            "last_ans": last_ans,
        })

    EM = float(np.mean(ems)) if ems else 0.0
    F1 = float(np.mean(f1s)) if f1s else 0.0
    Precision = float(np.mean(precisions)) if precisions else 0.0
    Recall = float(np.mean(recalls)) if recalls else 0.0
    retrieve_rate = float(retrieve_calls / max(total_steps, 1))
    avg_docs = float(total_docs_used / max(retrieve_calls, 1)) if retrieve_calls else 0.0
    avg_final_docs = float(final_docs_used_total / max(final_retrieve_calls, 1)) if final_retrieve_calls else 0.0

    return {
        "mode": "decomposer",
        "policy": policy,
        "final_retrieve_policy": final_retrieve_policy,
        "n_questions": int(len(ems)),
        "EM": EM,
        "F1": F1,
        "Precision": Precision,
        "Recall": Recall,
        "retrieve_rate": retrieve_rate,
        "retrieve_calls": int(retrieve_calls),
        "total_steps": int(total_steps),
        "avg_docs_per_retrieve": avg_docs,
        "final_retrieve_calls": int(final_retrieve_calls),
        "avg_docs_final_retrieve": avg_final_docs,
        "details": per_q,
    }


def run_baseline_llm_only(
    examples,
    *,
    api_base, llm_model,
    dataset=None,
    max_state_chars=1200,
    answer_max_tokens=32,
):
    cfg = get_dataset_cfg(dataset)
    ems, f1s, precisions, recalls = [], [], [], []
    per_q = []

    for ex in tqdm(examples, desc="E2E[baseline_llm]"):
        qid = ex["qid"]
        mainq = (ex["question"] or "").strip()
        gold = ex["gold"]
        gold_id = ex.get("gold_id")
        if not mainq or not _has_gold_answer(gold):
            continue

        pred = llm_answer(
            api_base=api_base,
            llm_model=llm_model,
            prompt=build_final_prompt(mainq=mainq, state_text="", docs_text=None, candidates=None),
            docs_text="",
            answer_max_tokens=answer_max_tokens,
            system=cfg["system_rules"],
            stop=cfg["stop"],
            retries=2
        )

        score = evaluate_answer_prediction(pred, gold, gold_id)
        ems.append(score["EM"])
        f1s.append(score["F1"])
        precisions.append(score["Precision"])
        recalls.append(score["Recall"])
        per_q.append({
            "qid": qid,
            "pred": pred,
            "gold": gold,
            "gold_id": gold_id,
            "EM": score["EM"],
            "F1": score["F1"],
            "Precision": score["Precision"],
            "Recall": score["Recall"],
        })

    return {
        "mode": "baseline_llm_only",
        "n_questions": int(len(ems)),
        "EM": float(np.mean(ems)) if ems else 0.0,
        "F1": float(np.mean(f1s)) if f1s else 0.0,
        "Precision": float(np.mean(precisions)) if precisions else 0.0,
        "Recall": float(np.mean(recalls)) if recalls else 0.0,
        "retrieve_rate": 0.0,
        "retrieve_calls": 0,
        "total_steps": 0,
        "avg_docs_per_retrieve": 0.0,
        "final_retrieve_calls": 0,
        "avg_docs_final_retrieve": 0.0,
        "details": per_q,
    }


def _dedup_key(hit):
    t = (hit.get("title") or "").strip()
    x = (hit.get("text") or "").strip()
    return (t[:120], x[:200])


def _norm_title(text: str) -> str:
    return _normalize_alnum(text)


def _doc_signature_tokens(hit, max_text_chars: int = 240):
    title = (hit.get("title") or "").strip()
    text = (hit.get("text") or "").strip()[:max_text_chars]
    return _token_set(f"{title} {text}")

def _norm_scores(hits):
    if not hits:
        return {}
    if any("norm_score" in h for h in hits):
        return {_dedup_key(h): float(h.get("norm_score", 0.0)) for h in hits}
    mx = max([h.get("score", 0.0) for h in hits] + [0.0])
    mx = mx if mx > 0 else 1.0
    out = {}
    for h in hits:
        out[_dedup_key(h)] = float(h.get("score", 0.0)) / mx
    return out

def _merge_hits_into_pool(pool, provenance_map, hits, *, source_kind, source_name=None, doc_budget=None):
    added = 0
    for h in hits:
        k = _dedup_key(h)
        if k not in pool:
            if doc_budget is not None and added >= doc_budget:
                continue
            pool[k] = h
            added += 1
        prov = provenance_map.setdefault(k, {"question": False, "subqs": [], "entity_subqs": [], "repair_subqs": []})
        if source_kind == "question":
            prov["question"] = True
        elif source_kind == "subq" and source_name:
            if source_name not in prov["subqs"]:
                prov["subqs"].append(source_name)
            tags = [str(t) for t in (h.get("variant_tags") or [])]
            if any(t.startswith("entity_") or t == "entity_complete_v1" for t in tags):
                if source_name not in prov["entity_subqs"]:
                    prov["entity_subqs"].append(source_name)
        elif source_kind == "repair" and source_name and source_name not in prov["repair_subqs"]:
            prov["repair_subqs"].append(source_name)
    return added


def _combine_hits_map(used_subqs, subq_hits_map, repair_hits_map=None):
    repair_hits_map = repair_hits_map or {}
    combined = {}
    for sq in used_subqs:
        merged = []
        seen = set()
        for h in list(subq_hits_map.get(sq, [])) + list(repair_hits_map.get(sq, [])):
            k = _dedup_key(h)
            if k in seen:
                continue
            seen.add(k)
            merged.append(h)
        combined[sq] = merged
    return combined


def _build_query_variants(query, *, query_variant="none"):
    base = (query or "").strip()
    if not base:
        return []

    variants = []
    seen = set()

    def add_variant(q, operator, tag):
        q = (q or "").strip()
        if not q:
            return
        key = (_normalize_alnum(q), (operator or "or").lower())
        if key in seen:
            return
        seen.add(key)
        variants.append({"query": q, "operator": operator, "tag": tag})

    add_variant(base, "or", "base_or")
    if query_variant == "mq_v1":
        if len(re.findall(r"[A-Za-z0-9]+", base)) >= 2:
            add_variant(base, "and", "base_and")
        keyword_q = _keywordize_query(base)
        if len(keyword_q.split()) >= 2 and _normalize_alnum(keyword_q) != _normalize_alnum(base):
            add_variant(keyword_q, "or", "keyword_or")
    return variants


def _build_entity_complete_query(
    question,
    resolved_subq,
    raw_subq,
    resolved_plan,
    step_answers,
    *,
    max_question_terms=4,
):
    resolved_subq = (resolved_subq or "").strip()
    raw_subq = (raw_subq or "").strip()
    placeholder_ids = _extract_placeholder_ids(raw_subq)
    if not resolved_subq or not placeholder_ids:
        return "", None

    source_answers = []
    source_subqs = []
    seen_answers = set()
    seen_subqs = set()
    for pid in placeholder_ids:
        src_idx = pid - 1
        if 0 <= src_idx < len(step_answers or []):
            src_ans = str(step_answers[src_idx] or "").strip()
            src_ans_norm = _normalize_alnum(src_ans)
            if good_ans(src_ans) and src_ans_norm and src_ans_norm not in seen_answers:
                seen_answers.add(src_ans_norm)
                source_answers.append(src_ans)
        if 0 <= src_idx < len(resolved_plan or []):
            src_sq = str((resolved_plan[src_idx] or {}).get("q") or "").strip()
            src_sq_norm = _normalize_alnum(src_sq)
            if src_sq_norm and src_sq_norm not in seen_subqs:
                seen_subqs.add(src_sq_norm)
                source_subqs.append(src_sq)

    if not source_answers:
        return "", None

    question_anchor = _keywordize_query_excluding(
        question,
        exclude_text=f"{resolved_subq} {' '.join(source_answers)}",
        max_terms=max_question_terms,
    )

    rewritten_parts = [resolved_subq]
    rewritten_norm = _normalize_alnum(resolved_subq)
    for ans in source_answers:
        ans_norm = _normalize_alnum(ans)
        if ans_norm and ans_norm not in rewritten_norm:
            rewritten_parts.append(ans)
            rewritten_norm = _normalize_alnum(" ".join(rewritten_parts))
    if question_anchor:
        rewritten_parts.append(question_anchor)

    rewritten = " ".join(rewritten_parts).strip()
    if _normalize_alnum(rewritten) == _normalize_alnum(resolved_subq):
        return "", None

    return rewritten, {
        "query": rewritten,
        "placeholder_refs": placeholder_ids,
        "source_answers": source_answers,
        "source_subqs": source_subqs,
        "question_anchor": question_anchor,
    }


def _build_subq_query_variants(
    question,
    resolved_subq,
    raw_subq,
    resolved_plan,
    step_answers,
    *,
    query_variant="none",
    entity_pool_variant="none",
    entity_question_terms=4,
):
    variants = list(_build_query_variants(resolved_subq, query_variant=query_variant))
    entity_meta = None
    if entity_pool_variant == "ec_v1":
        entity_query, entity_meta = _build_entity_complete_query(
            question,
            resolved_subq,
            raw_subq,
            resolved_plan,
            step_answers,
            max_question_terms=entity_question_terms,
        )
        if entity_query:
            variants.append({
                "query": entity_query,
                "operator": "or",
                "tag": "entity_complete_v1",
            })
    return variants, entity_meta


def _retrieve_single_query(query, topk, get_hits, *, tag):
    return _retrieve_variant_union(
        [{"query": (query or "").strip(), "operator": "or", "tag": tag}],
        topk,
        get_hits,
    )


def _retrieve_variant_union(query_variants, topk, get_hits):
    merged = OrderedDict()
    variant_meta = []

    for spec in query_variants or []:
        q = spec.get("query", "")
        operator = spec.get("operator", "or")
        tag = spec.get("tag", "base_or")
        hits = get_hits(q, topk, operator=operator)
        local_norm = _norm_scores(hits)
        variant_meta.append({
            "query": q,
            "operator": operator,
            "tag": tag,
            "n_hits": len(hits),
        })

        for h in hits:
            k = _dedup_key(h)
            raw_score = float(h.get("score", 0.0))
            norm_score = float(local_norm.get(k, 0.0))
            if k not in merged:
                item = dict(h)
                item["norm_score"] = norm_score
                item["variant_tags"] = [tag]
                merged[k] = item
            else:
                if raw_score > float(merged[k].get("score", 0.0)):
                    merged[k]["score"] = raw_score
                merged[k]["norm_score"] = max(float(merged[k].get("norm_score", 0.0)), norm_score)
                tags = merged[k].setdefault("variant_tags", [])
                if tag not in tags:
                    tags.append(tag)

    return list(merged.values()), variant_meta


def _get_doc_covers(pool_keys, used_subqs, subq_hits_map):
    doc_hit_keys = {sq: {_dedup_key(h) for h in subq_hits_map.get(sq, [])} for sq in used_subqs}
    doc_covers = {}
    for k in pool_keys:
        covered = set()
        for sq in used_subqs:
            if k in doc_hit_keys.get(sq, set()):
                covered.add(sq)
        doc_covers[k] = covered
    return doc_covers


def _select_top_doc_keys_greedy(pool_keys, doc_covers, q_norm, final_k, alpha=0.1):
    selected = []
    covered_so_far = set()
    remaining = list(pool_keys)

    while remaining and len(selected) < final_k:
        best_key = None
        best_tuple = None

        for k in remaining:
            gain = len(doc_covers[k] - covered_so_far)
            q_score = q_norm.get(k, 0.0)
            total_cov = len(doc_covers[k])
            tup = (gain, alpha * q_score, total_cov)
            if best_tuple is None or tup > best_tuple:
                best_tuple = tup
                best_key = k

        if best_key is None:
            break

        selected.append(best_key)
        covered_so_far |= doc_covers[best_key]
        remaining.remove(best_key)

    if len(selected) < final_k and remaining:
        rest = sorted(remaining, key=lambda k: q_norm.get(k, 0.0), reverse=True)
        for k in rest:
            selected.append(k)
            if len(selected) >= final_k:
                break

    return selected


def _overlap_ratio(tokens_a, tokens_b):
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    denom = min(len(tokens_a), len(tokens_b))
    if denom <= 0:
        return 0.0
    return inter / denom


def _select_top_doc_keys_greedy_setwise(pool, pool_keys, doc_covers, q_norm, final_k, alpha=0.1):
    selected = []
    covered_so_far = set()
    remaining = list(pool_keys)
    selected_titles = set()
    selected_token_sets = []
    doc_token_sets = {k: _doc_signature_tokens(pool.get(k, {})) for k in pool_keys}

    while remaining and len(selected) < final_k:
        best_key = None
        best_tuple = None

        for k in remaining:
            gain = len(doc_covers[k] - covered_so_far)
            total_cov = len(doc_covers[k])
            q_score = q_norm.get(k, 0.0)
            title_novelty = 0 if _norm_title(pool.get(k, {}).get("title", "")) in selected_titles else 1
            redundancy = 0.0
            if selected_token_sets:
                cand_tokens = doc_token_sets.get(k, set())
                redundancy = max(_overlap_ratio(cand_tokens, prev_tokens) for prev_tokens in selected_token_sets)
            bridge_bonus = 1 if total_cov >= 2 else 0
            tup = (gain, title_novelty, bridge_bonus, total_cov, -redundancy, alpha * q_score)
            if best_tuple is None or tup > best_tuple:
                best_tuple = tup
                best_key = k

        if best_key is None:
            break

        selected.append(best_key)
        covered_so_far |= doc_covers[best_key]
        remaining.remove(best_key)
        selected_titles.add(_norm_title(pool.get(best_key, {}).get("title", "")))
        selected_token_sets.append(doc_token_sets.get(best_key, set()))

    if len(selected) < final_k and remaining:
        rest = sorted(
            remaining,
            key=lambda k: (
                0 if _norm_title(pool.get(k, {}).get("title", "")) in selected_titles else 1,
                -max((_overlap_ratio(doc_token_sets.get(k, set()), prev) for prev in selected_token_sets), default=0.0),
                q_norm.get(k, 0.0),
                len(doc_covers.get(k, set())),
            ),
            reverse=True,
        )
        for k in rest:
            selected.append(k)
            selected_titles.add(_norm_title(pool.get(k, {}).get("title", "")))
            selected_token_sets.append(doc_token_sets.get(k, set()))
            if len(selected) >= final_k:
                break

    return selected


def _select_top_doc_keys(pool, used_subqs, subq_hits_map, q_norm, final_k, cov_mode, alpha=0.1):
    pool_keys = list(pool.keys())
    doc_covers = _get_doc_covers(pool_keys, used_subqs, subq_hits_map)

    if cov_mode == "greedy_cover":
        return _select_top_doc_keys_greedy(
            pool_keys=pool_keys,
            doc_covers=doc_covers,
            q_norm=q_norm,
            final_k=final_k,
            alpha=alpha,
        )
    if cov_mode == "greedy_setwise_v1":
        return _select_top_doc_keys_greedy_setwise(
            pool=pool,
            pool_keys=pool_keys,
            doc_covers=doc_covers,
            q_norm=q_norm,
            final_k=final_k,
            alpha=alpha,
        )

    cov_maps = []
    for sq in used_subqs:
        cov_maps.append(_norm_scores(subq_hits_map.get(sq, [])))

    scored = []
    for k in pool_keys:
        q_s = q_norm.get(k, 0.0)
        if cov_mode == "hit_count":
            cov = sum(1.0 if k in cm else 0.0 for cm in cov_maps)
            cov = cov / max(len(cov_maps), 1)
        else:
            vals = [cm.get(k, 0.0) for cm in cov_maps]
            cov = sum(vals)
            if cov_mode == "bm25_avg":
                cov = cov / max(len(vals), 1)
        final = alpha * q_s + (1 - alpha) * cov
        scored.append((final, q_s, cov, k))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [k for _, _, _, k in scored[:final_k]]


def _materialize_docs(pool, keys):
    return [pool[k] for k in keys if k in pool]


def _extract_placeholder_ids(text: str):
    out = []
    for m in re.finditer(r"<[Aa](\d+)>", text or ""):
        try:
            out.append(int(m.group(1)))
        except Exception:
            continue
    return out


def _answer_supported_by_docs(answer, docs):
    ans = (answer or "").strip()
    if not good_ans(ans):
        return False

    norm_ans = _normalize_alnum(ans)
    if not norm_ans:
        return False

    ans_tokens = norm_ans.split()
    for doc in docs or []:
        title = doc.get("title", "")
        text = doc.get("text", "")
        if _title_match(title, ans):
            return True

        norm_text = _normalize_alnum(text)
        if len(ans_tokens) >= 2 and norm_ans in norm_text:
            return True

        if len(ans_tokens) >= 3:
            doc_tokens = _token_set(text)
            ans_token_set = set(ans_tokens)
            if ans_token_set and len(ans_token_set & doc_tokens) / len(ans_token_set) >= 0.80:
                return True
    return False


def _find_repair_targets(selected_keys, pool, resolved_plan, step_answers, used_subqs, subq_hits_map):
    used_subq_set = set(used_subqs or [])
    step_answers = list(step_answers or [])
    selected_set = set(selected_keys or [])

    diagnostics = OrderedDict()
    target_reason_map = OrderedDict((sq, []) for sq in used_subqs or [])

    for idx, step in enumerate(resolved_plan or []):
        sq = (step.get("q") or "").strip()
        if not sq or sq not in used_subq_set:
            continue

        raw_q = (step.get("raw_q") or "").strip()
        step_answer = ""
        if idx < len(step_answers):
            step_answer = str(step_answers[idx] or "").strip()
        if not step_answer:
            step_answer = str(step.get("step_answer") or "").strip()

        hit_keys = {_dedup_key(h) for h in subq_hits_map.get(sq, [])}
        selected_support_keys = [k for k in selected_keys if k in hit_keys]
        selected_support_docs = [pool[k] for k in selected_support_keys if k in pool]
        selected_support_titles = [(doc.get("title") or "").strip() for doc in selected_support_docs]

        placeholder_ids = _extract_placeholder_ids(raw_q)
        repeated_prev_idxs = []
        answer_norm = _normalize_alnum(step_answer)
        if answer_norm:
            for prev_idx in range(idx):
                prev_ans = str(step_answers[prev_idx] or "").strip() if prev_idx < len(step_answers) else ""
                if good_ans(prev_ans) and _normalize_alnum(prev_ans) == answer_norm:
                    repeated_prev_idxs.append(prev_idx)

        placeholder_source_idxs = []
        for pid in placeholder_ids:
            src_idx = pid - 1
            if 0 <= src_idx < idx and src_idx < len(step_answers):
                src_ans = str(step_answers[src_idx] or "").strip()
                if good_ans(src_ans) and answer_norm and _normalize_alnum(src_ans) == answer_norm:
                    placeholder_source_idxs.append(src_idx)

        answer_grounded = _answer_supported_by_docs(step_answer, selected_support_docs)
        direct_reasons = []
        target_candidates = []

        if not (selected_set & hit_keys):
            direct_reasons.append("no_selected_support_doc")
            target_candidates.append((sq, "no_selected_support_doc"))
        elif placeholder_source_idxs:
            direct_reasons.append("echo_placeholder_source")
            for src_idx in placeholder_source_idxs:
                src_sq = (resolved_plan[src_idx].get("q") or "").strip()
                if src_sq and src_sq in used_subq_set:
                    target_candidates.append((src_sq, f"downstream_echo_from::{sq}"))
        elif placeholder_ids and good_ans(step_answer) and not answer_grounded and len(selected_support_docs) <= 1:
            direct_reasons.append("placeholder_answer_ungrounded")
            target_candidates.append((sq, "placeholder_answer_ungrounded"))
        elif repeated_prev_idxs and good_ans(step_answer) and not answer_grounded and len(selected_support_docs) <= 1:
            direct_reasons.append("repeat_prev_answer_ungrounded")
            target_candidates.append((sq, "repeat_prev_answer_ungrounded"))

        diagnostics[sq] = {
            "raw_q": raw_q,
            "step_answer": step_answer,
            "selected_support_doc_count": len(selected_support_docs),
            "selected_support_titles": selected_support_titles,
            "placeholder_refs": placeholder_ids,
            "repeated_prev_subqs": [
                (resolved_plan[j].get("q") or "").strip()
                for j in repeated_prev_idxs
                if 0 <= j < len(resolved_plan)
            ],
            "answer_grounded": bool(answer_grounded),
            "reasons": direct_reasons,
        }

        for target_sq, reason in target_candidates:
            if target_sq not in target_reason_map:
                target_reason_map[target_sq] = []
            if reason not in target_reason_map[target_sq]:
                target_reason_map[target_sq].append(reason)

    ordered_targets = [sq for sq in used_subqs or [] if target_reason_map.get(sq)]
    return ordered_targets, diagnostics, target_reason_map


def _force_repair_target_docs(selected_keys, pool, used_subqs, coverage_hits, q_norm, repair_targets, repair_hits_map):
    if not repair_targets:
        return list(selected_keys or [])

    selected = list(selected_keys or [])
    if not selected:
        return selected

    doc_covers = _get_doc_covers(selected, used_subqs, coverage_hits)
    selected_set = set(selected)
    protected = set()

    def exclusive_coverage_count(doc_key):
        covered = doc_covers.get(doc_key, set())
        if not covered:
            return 0
        cnt = 0
        for sq in covered:
            support_n = sum(1 for k in selected if sq in doc_covers.get(k, set()))
            if support_n <= 1:
                cnt += 1
        return cnt

    for sq in repair_targets:
        repair_hit_keys = []
        for h in repair_hits_map.get(sq, []):
            k = _dedup_key(h)
            if k in pool and k not in repair_hit_keys:
                repair_hit_keys.append(k)

        if not repair_hit_keys:
            continue

        preferred_keys = repair_hit_keys[:1]
        existing = next((k for k in selected if k in preferred_keys), None)
        if existing is not None:
            protected.add(existing)
            continue

        repair_key = repair_hit_keys[0]
        swap_candidates = [k for k in selected if k not in protected and k != repair_key]
        if not swap_candidates:
            continue

        swap_out = min(
            swap_candidates,
            key=lambda k: (exclusive_coverage_count(k), q_norm.get(k, 0.0), len(doc_covers.get(k, set())))
        )
        swap_idx = selected.index(swap_out)
        selected[swap_idx] = repair_key
        selected_set.discard(swap_out)
        selected_set.add(repair_key)
        protected.add(repair_key)
        doc_covers = _get_doc_covers(selected, used_subqs, coverage_hits)

    deduped = []
    seen = set()
    for k in selected:
        if k in seen:
            continue
        seen.add(k)
        deduped.append(k)
    return deduped


def _build_step_answer_map(resolved_plan, step_answers):
    out = {}
    for idx, step in enumerate(resolved_plan or []):
        sq = (step.get("q") or "").strip()
        if not sq:
            continue
        ans = ""
        if idx < len(step_answers or []):
            ans = str(step_answers[idx] or "").strip()
        if not ans:
            ans = str(step.get("step_answer") or "").strip()
        out[sq] = ans
    return out


def _build_repair_query(subq, step_answer, rewrite_mode):
    subq = (subq or "").strip()
    if rewrite_mode == "answer_anchor" and good_ans(step_answer):
        ans = str(step_answer).strip()
        if _normalize_alnum(ans) and _normalize_alnum(ans) not in _normalize_alnum(subq):
            return f"{subq} {ans}".strip()
    return subq


def _select_repair_rewrite_mode(target_reasons, repair_rewrite):
    reasons = list(target_reasons or [])
    if repair_rewrite != "reason_aware_v1":
        return repair_rewrite

    # Minimal reason-aware policy:
    # - echo_placeholder_source routed upstream should not re-anchor the suspicious answer
    # - no support / repeated answer cases re-issue the raw sub-question
    # - only placeholder_answer_ungrounded keeps answer anchoring
    if any(str(r).startswith("downstream_echo_from::") for r in reasons):
        return "none"
    if "placeholder_answer_ungrounded" in reasons:
        return "answer_anchor"
    if "no_selected_support_doc" in reasons:
        return "none"
    if "repeat_prev_answer_ungrounded" in reasons:
        return "none"
    return "none"


def _should_apply_local_repair(repair_targets, target_reason_map, diagnostics, used_subqs, repair_gate):
    targets = list(repair_targets or [])
    uncovered_ratio = len(targets) / max(len(used_subqs or []), 1) if targets else 0.0
    info = {
        "gate_mode": repair_gate,
        "triggered": bool(targets),
        "uncovered_ratio": float(uncovered_ratio),
        "no_support_targets": [],
        "ungrounded_targets": [],
        "repeat_targets": [],
        "echo_only_targets": [],
        "blocked_targets": [],
    }

    if repair_gate == "none":
        return bool(targets), info
    if not targets:
        info["triggered"] = False
        return False, info

    actionable = False
    for sq in targets:
        reasons = list(target_reason_map.get(sq, []))
        diag = diagnostics.get(sq, {})
        selected_support_n = int(diag.get("selected_support_doc_count") or 0)
        has_echo_only = bool(reasons) and all(str(r).startswith("downstream_echo_from::") for r in reasons)

        if "no_selected_support_doc" in reasons or selected_support_n == 0:
            info["no_support_targets"].append(sq)
            actionable = True
        if "placeholder_answer_ungrounded" in reasons:
            info["ungrounded_targets"].append(sq)
            actionable = True
        if "repeat_prev_answer_ungrounded" in reasons:
            info["repeat_targets"].append(sq)
            actionable = True
        if has_echo_only:
            info["echo_only_targets"].append(sq)
        if not actionable and has_echo_only:
            info["blocked_targets"].append(sq)

    if repair_gate == "conservative_v1":
        trigger = actionable
    else:
        trigger = bool(targets)

    if not trigger:
        info["blocked_targets"] = list(targets)
    info["triggered"] = bool(trigger)
    return trigger, info


def _doc_to_audit(doc, provenance=None, covered_subqs=None):
    item = {
        "title": (doc.get("title") or "").strip(),
        "score": float(doc.get("score", 0.0) or 0.0),
        "text_preview": clip_head(doc.get("text", ""), 220),
        "covered_subqs": sorted(list(covered_subqs or [])),
    }
    if provenance is not None:
        item["from_question"] = bool(provenance.get("question"))
        item["from_subqs"] = sorted(provenance.get("subqs") or [])
        item["from_entity_subqs"] = sorted(provenance.get("entity_subqs") or [])
        item["from_repair_subqs"] = sorted(provenance.get("repair_subqs") or [])
    return item

def _get_subqs_from_plan(plan):
    subqs_all = []
    subqs_flagged = []
    for step in (plan or []):
        q = (step.get("q") or "").strip()
        if not q:
            continue
        subqs_all.append(q)
        if bool(step.get("retrieve", False)):
            subqs_flagged.append(q)
    return subqs_all, subqs_flagged


def resolve_plan_subqs(
    mainq,
    plan,
    retriever,
    *,
    api_base, llm_model,
    dataset=None,
    policy="model",
    topk=20, max_docs=5, max_state_chars=1200,
    answer_max_tokens=32,
):
    cfg = get_dataset_cfg(dataset)
    gate_state = init_state(mainq)
    prev_i = 0
    step_answers = []
    resolved_plan = []

    retrieve_calls = 0
    total_steps = 0
    total_docs_used = 0

    for st in (plan or []):
        subq_raw = (st.get("q") or "").strip()
        if not subq_raw:
            continue

        subq = fill_placeholders(subq_raw, step_answers)
        do_retrieve = apply_policy_to_step(bool(st.get("retrieve")), policy)

        docs_text = ""
        used_n = 0
        if do_retrieve:
            p = 1.0
            hk, hm, first_c, rest_c = budget_from_p(p, topk, max_docs)
            docs = retriever.retrieve(subq, topk=hk)
            docs_text, used_n = format_docs(docs, max_docs=hm, first_chars=first_c, rest_chars=rest_c)
            retrieve_calls += 1
            total_docs_used += used_n

        total_steps += 1

        state_for_llm = keep_mainq_and_last_prevs(
            gate_state,
            max_prev=cfg["max_prev_for_llm"],
            max_chars=max_state_chars
        )

        step_prompt = build_step_prompt(
            mainq=mainq,
            subq=subq,
            docs_text=(docs_text if do_retrieve else ""),
            state_text=state_for_llm,
            dataset_hint=None
        )

        step_ans = llm_answer(
            api_base=api_base,
            llm_model=llm_model,
            prompt=step_prompt,
            docs_text=docs_text if do_retrieve else "",
            answer_max_tokens=answer_max_tokens,
            system=cfg["system_rules"],
            stop=cfg["stop"],
            retries=1
        )
        tmp = (step_ans or "").strip()
        step_ans = tmp.splitlines()[0] if tmp else ""
        if step_ans == "":
            step_ans = "UNKNOWN"

        step_answers.append(step_ans)
        resolved_plan.append({
            "q": subq,
            "retrieve": bool(st.get("retrieve", False)),
            "raw_q": subq_raw,
            "step_answer": step_ans,
        })

        prev_i += 1
        gate_state = append_prev(gate_state, prev_i, subq, step_ans, max_state_chars=max_state_chars)

    stats = {
        "retrieve_calls": int(retrieve_calls),
        "total_steps": int(total_steps),
        "total_docs_used": int(total_docs_used),
    }
    return resolved_plan, step_answers, stats

def dump_resolved_plans_only(
    examples,
    plan_cache,
    retriever,
    *,
    api_base, llm_model,
    dataset=None,
    policy="model",
    topk=20, max_docs=5, max_state_chars=1200,
    answer_max_tokens=32,
    out_jsonl: str,
    resume: bool = True,
):
    d = os.path.dirname(out_jsonl)
    if d:
        os.makedirs(d, exist_ok=True)

    done = set()
    if resume and os.path.exists(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    j = json.loads(line)
                    if "qid" in j:
                        done.add(str(j["qid"]))
                except Exception:
                    pass

    n_write = 0
    with open(out_jsonl, "a", encoding="utf-8") as w:
        for ex in tqdm(examples, desc=f"RESOLVE_ONLY -> {os.path.basename(out_jsonl)}"):
            qid = str(ex.get("qid") or ex.get("id") or ex.get("_id") or "")
            question = (ex.get("question") or ex.get("query") or ex.get("text") or "").strip()
            if not qid or not question:
                continue
            if resume and qid in done:
                continue

            plan_row = plan_cache.get(qid)
            if plan_row is None:
                row = {
                    "qid": qid,
                    "question": question,
                    "error": "missing_plan",
                }
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_write += 1
                continue

            plan = plan_row.get("plan") if isinstance(plan_row, dict) else plan_row
            raw_plan = plan_row.get("raw_plan", "") if isinstance(plan_row, dict) else ""
            if not plan:
                plan = [{"q": question, "retrieve": True}]

            resolved_plan, step_answers, rs = resolve_plan_subqs(
                question,
                plan,
                retriever,
                api_base=api_base,
                llm_model=llm_model,
                dataset=dataset,
                policy=policy,
                topk=topk,
                max_docs=max_docs,
                max_state_chars=max_state_chars,
                answer_max_tokens=answer_max_tokens,
            )

            row = {
                "qid": qid,
                "question": question,
                "raw_plan": raw_plan,
                "plan": plan,
                "resolved_plan": resolved_plan,
                "step_answers": step_answers,
                "resolve_stats": rs,
            }
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_write += 1

    print(f"[RESOLVE_ONLY] appended {n_write} lines -> {out_jsonl}")

def run_retrieval_aug(
    examples,
    plan_cache,
    retriever,
    api_base,
    llm_model,
    *,
    dataset=None,
    policy="model",
    topk=20,
    max_docs=5,
    max_state_chars=1200,
    answer_max_tokens=32,
    final_retrieve_policy="same",
    subq_set="flagged",
    subq_topk=10,
    q_topk=10,
    final_k=5,
    alpha=0.3,
    cov_mode="greedy_cover",
    candidate_pool_source="step_retrieval",
    query_variant="none",
    entity_pool_variant="none",
    entity_question_terms=4,
    final_use_state=False,
    max_n=0,
    resolved_cache=None,
    filter_unresolved=False,
    repair_mode="none",
    repair_subq_topk=10,
    repair_max_subqs=2,
    repair_rewrite="none",
    repair_gate="none",
    repair_doc_budget=2,
    repair_keep_final_k=True,
    collect_audit=False,
    audit_out=None,
    keep_audit_in_memory=False,
):
    cfg = get_dataset_cfg(dataset)

    ems, f1s, precisions, recalls = [], [], [], []
    per_q = []

    resolve_retrieve_calls = 0
    resolve_total_steps = 0
    resolve_total_docs_used = 0
    final_retrieve_calls = 0
    final_docs_used_total = 0
    missing_plan = 0
    aug_query_calls = 0
    entity_pool_query_attempts = 0
    repair_applied_questions = 0
    repair_gate_triggered_questions = 0
    repair_gate_suppressed_questions = 0
    repair_query_attempts = 0
    repair_docs_added_total = 0
    uncovered_before_counts = []
    uncovered_after_counts = []
    uncovered_before_ratios = []
    uncovered_after_ratios = []
    title_recalls_before = []
    title_recalls_after = []
    fact_recalls_before = []
    fact_recalls_after = []
    recovered_gold_title_total = 0
    recovered_gold_fact_total = 0

    it = examples[:max_n] if max_n and max_n > 0 else examples
    query_hits_cache = {}
    audit_handle = None
    run_meta = {
        "mode": "retrieval_aug_v2_hybrid",
        "policy": policy,
        "subq_set": subq_set,
        "cov_mode": cov_mode,
        "candidate_pool_source": candidate_pool_source,
        "query_variant": query_variant,
        "entity_pool_variant": entity_pool_variant,
        "entity_question_terms": int(entity_question_terms),
        "final_use_state": bool(final_use_state),
        "alpha": alpha,
        "q_topk": int(q_topk),
        "subq_topk": int(subq_topk),
        "final_k": int(final_k),
        "repair_mode": repair_mode,
        "repair_subq_topk": int(repair_subq_topk),
        "repair_max_subqs": int(repair_max_subqs),
        "repair_rewrite": repair_rewrite,
        "repair_gate": repair_gate,
        "repair_doc_budget": int(repair_doc_budget),
        "repair_keep_final_k": bool(repair_keep_final_k),
    }
    if audit_out:
        d = os.path.dirname(audit_out)
        if d:
            os.makedirs(d, exist_ok=True)
        audit_handle = open(audit_out, "w", encoding="utf-8")

    def get_hits(query, topk, operator="or"):
        nonlocal aug_query_calls
        key = (query, int(topk), (operator or "or").lower())
        if key not in query_hits_cache:
            if hasattr(retriever, "retrieve_with_operator"):
                query_hits_cache[key] = retriever.retrieve_with_operator(query=query, topk=topk, operator=operator)
            else:
                query_hits_cache[key] = retriever.retrieve(query, topk=topk)
            aug_query_calls += 1
        return query_hits_cache[key]

    for ex in tqdm(it, desc=f"E2E[retrieval_aug] subq_set={subq_set}"):
        qid = str(ex.get("qid") or ex.get("id") or ex.get("_id") or "")
        question = (ex.get("question") or ex.get("query") or ex.get("text") or "").strip()
        gold = ex.get("gold")
        gold_id = ex.get("gold_id")
        if not qid or not question or not _has_gold_answer(gold):
            continue

        plan_row = plan_cache.get(qid)
        if plan_row is None:
            missing_plan += 1
            per_q.append({"qid": qid, "question": question, "gold": gold, "gold_id": gold_id, "error": "missing_plan"})
            continue

        plan = plan_row.get("plan") if isinstance(plan_row, dict) else plan_row
        raw_plan = plan_row.get("raw_plan", "") if isinstance(plan_row, dict) else ""
        if not plan:
            plan = [{"q": question, "retrieve": True}]

        resolved_row = resolved_cache.get(qid) if resolved_cache else None
        if resolved_row is not None and isinstance(resolved_row, dict) and resolved_row.get("resolved_plan"):
            resolved_plan = resolved_row.get("resolved_plan", [])
            step_answers = resolved_row.get("step_answers", [])
            rs = resolved_row.get("resolve_stats", {"retrieve_calls": 0, "total_steps": 0, "total_docs_used": 0})
        else:
            resolved_plan, step_answers, rs = resolve_plan_subqs(
                question,
                plan,
                retriever,
                api_base=api_base,
                llm_model=llm_model,
                dataset=dataset,
                policy=policy,
                topk=topk,
                max_docs=max_docs,
                max_state_chars=max_state_chars,
                answer_max_tokens=answer_max_tokens,
            )

        resolve_retrieve_calls += rs["retrieve_calls"]
        resolve_total_steps += rs["total_steps"]
        resolve_total_docs_used += rs["total_docs_used"]

        subqs_all, subqs_flagged = _get_subqs_from_plan(resolved_plan)
        used_subqs = subqs_flagged if subq_set == "flagged" else subqs_all
        if not used_subqs:
            used_subqs = subqs_all
        if filter_unresolved:
            used_subqs = [sq for sq in used_subqs if not has_placeholder(sq)]

        final_state_for_llm = ""
        if final_use_state:
            gate_state = rebuild_state_from_trace(
                question,
                resolved_plan,
                step_answers,
                max_state_chars=max_state_chars,
                max_prev=cfg["max_prev_for_llm"],
            )
            final_state_for_llm = keep_mainq_and_last_prevs(
                gate_state,
                max_prev=cfg["max_prev_for_llm"],
                max_chars=max_state_chars,
            )

        do_retrieve_final = decide_final_retrieve(policy, plan, final_retrieve_policy)
        final_query = question
        last_ans = [a for a in step_answers[-int(cfg.get("final_query_last_ans_k", 3)):] if good_ans(a)]
        context = ""
        used_n = 0
        pool = OrderedDict()
        provenance_map = {}
        step_answer_map = _build_step_answer_map(resolved_plan, step_answers)
        subq_raw_map = OrderedDict()
        for step in resolved_plan or []:
            sq = (step.get("q") or "").strip()
            if sq and sq not in subq_raw_map:
                subq_raw_map[sq] = (step.get("raw_q") or "").strip()
        q_hits = []
        q_query_variants = []
        q_norm = {}
        subq_hits_map = {sq: [] for sq in used_subqs}
        subq_query_variants_map = {sq: [] for sq in used_subqs}
        subq_entity_rewrite_map = {sq: None for sq in used_subqs}
        repair_hits_map = {}
        initial_selected_keys = []
        final_selected_keys = []
        initial_docs = []
        final_docs = []
        initial_support = _supporting_coverage(ex, [])
        final_support = _supporting_coverage(ex, [])
        uncovered_before = []
        uncovered_after = []
        uncovered_before_diag = {}
        uncovered_after_diag = {}
        uncovered_before_reasons = {}
        uncovered_after_reasons = {}
        repair_targets = []
        repair_queries = []
        repair_gate_info = {
            "gate_mode": repair_gate,
            "triggered": False,
            "uncovered_ratio": 0.0,
            "no_support_targets": [],
            "ungrounded_targets": [],
            "repeat_targets": [],
            "echo_only_targets": [],
            "blocked_targets": [],
        }
        initial_candidate_pool_n = 0
        final_candidate_pool_n = 0
        repair_added_docs = 0
        coverage_hits_initial = {sq: [] for sq in used_subqs}
        coverage_hits_final = coverage_hits_initial

        if do_retrieve_final:
            if candidate_pool_source == "requery_union":
                q_hits, q_query_variants = _retrieve_variant_union(
                    _build_query_variants(question, query_variant=query_variant),
                    q_topk,
                    get_hits,
                )
                q_norm = _norm_scores(q_hits)
                for sq in used_subqs:
                    subq_variants, entity_meta = _build_subq_query_variants(
                        question,
                        sq,
                        subq_raw_map.get(sq, ""),
                        resolved_plan,
                        step_answers,
                        query_variant=query_variant,
                        entity_pool_variant=entity_pool_variant,
                        entity_question_terms=entity_question_terms,
                    )
                    if entity_meta:
                        entity_pool_query_attempts += 1
                    subq_entity_rewrite_map[sq] = entity_meta
                    subq_hits_map[sq], subq_query_variants_map[sq] = _retrieve_variant_union(
                        subq_variants,
                        subq_topk,
                        get_hits,
                    )

                _merge_hits_into_pool(pool, provenance_map, q_hits, source_kind="question")
                for sq in used_subqs:
                    _merge_hits_into_pool(pool, provenance_map, subq_hits_map[sq], source_kind="subq", source_name=sq)
            else:
                q_hits, q_query_variants = _retrieve_single_query(
                    question,
                    q_topk,
                    get_hits,
                    tag="mainq_score",
                )
                q_norm = _norm_scores(q_hits)
                retrieve_true_subqs = {
                    (step.get("q") or "").strip()
                    for step in (resolved_plan or [])
                    if bool(step.get("retrieve", False))
                }
                for sq in used_subqs:
                    if sq not in retrieve_true_subqs:
                        subq_query_variants_map[sq] = []
                        subq_entity_rewrite_map[sq] = None
                        continue
                    subq_hits_map[sq], subq_query_variants_map[sq] = _retrieve_single_query(
                        sq,
                        topk,
                        get_hits,
                        tag="step_retrieve",
                    )
                    subq_entity_rewrite_map[sq] = None
                    _merge_hits_into_pool(pool, provenance_map, subq_hits_map[sq], source_kind="subq", source_name=sq)

            initial_candidate_pool_n = len(pool)
            coverage_hits_initial = _combine_hits_map(used_subqs, subq_hits_map)
            initial_selected_keys = _select_top_doc_keys(
                pool=pool,
                used_subqs=used_subqs,
                subq_hits_map=coverage_hits_initial,
                q_norm=q_norm,
                final_k=final_k,
                cov_mode=cov_mode,
                alpha=alpha,
            )
            initial_docs = _materialize_docs(pool, initial_selected_keys)
            uncovered_before, uncovered_before_diag, uncovered_before_reasons = _find_repair_targets(
                initial_selected_keys,
                pool,
                resolved_plan,
                step_answers,
                used_subqs,
                coverage_hits_initial,
            )
            initial_support = _supporting_coverage(ex, initial_docs)
            repair_gate_info = {
                "gate_mode": repair_gate,
                "triggered": False,
                "uncovered_ratio": float(len(uncovered_before) / max(len(used_subqs), 1)) if used_subqs else 0.0,
                "no_support_targets": [],
                "ungrounded_targets": [],
                "repeat_targets": [],
                "echo_only_targets": [],
                "blocked_targets": [],
            }

            if repair_mode == "local" and uncovered_before:
                # 실제 local repair: uncovered 진단 결과를 바탕으로
                # 덜 덮인 sub-question만 골라서 추가 검색한다.
                repair_targets = uncovered_before[:max(repair_max_subqs, 0)] if repair_max_subqs > 0 else []
                repair_allowed, repair_gate_info = _should_apply_local_repair(
                    repair_targets,
                    uncovered_before_reasons,
                    uncovered_before_diag,
                    used_subqs,
                    repair_gate,
                )
                if repair_targets and repair_allowed:
                    repair_applied_questions += 1
                    repair_gate_triggered_questions += 1
                elif repair_targets:
                    repair_gate_suppressed_questions += 1
                    repair_targets = []

            elif repair_mode == "uniform" and used_subqs:
                # Same-budget control:
                # local diagnosis 없이, 현재 사용된 sub-question 앞쪽 몇 개를
                # 동일한 수리 budget으로 그대로 추가 검색한다.
                repair_targets = used_subqs[:max(repair_max_subqs, 0)] if repair_max_subqs > 0 else []
                if repair_targets:
                    repair_applied_questions += 1
                    repair_gate_triggered_questions += 1
                    repair_gate_info["triggered"] = True
                    repair_gate_info["selection_mode"] = "uniform_budget_control"
                    repair_gate_info["uniform_targets"] = list(repair_targets)

            elif repair_mode == "uniform_matched" and uncovered_before:
                # Strict same-budget control:
                # local repair와 동일한 trigger 조건을 사용하고,
                # 질문별 repair target 개수도 동일하게 맞춘 뒤,
                # 그 target selection만 uncovered 기반이 아닌 고정 규칙으로 바꾼다.
                local_budget_targets = uncovered_before[:max(repair_max_subqs, 0)] if repair_max_subqs > 0 else []
                repair_allowed, repair_gate_info = _should_apply_local_repair(
                    local_budget_targets,
                    uncovered_before_reasons,
                    uncovered_before_diag,
                    used_subqs,
                    repair_gate,
                )
                if local_budget_targets and repair_allowed:
                    target_n = len(local_budget_targets)
                    repair_targets = used_subqs[:target_n]
                    repair_applied_questions += 1
                    repair_gate_triggered_questions += 1
                    repair_gate_info["triggered"] = True
                    repair_gate_info["selection_mode"] = "uniform_budget_matched_control"
                    repair_gate_info["matched_local_budget_n"] = int(target_n)
                    repair_gate_info["local_trigger_targets"] = list(local_budget_targets)
                    repair_gate_info["uniform_targets"] = list(repair_targets)
                elif local_budget_targets:
                    repair_gate_suppressed_questions += 1
                    repair_targets = []

            if repair_mode in {"local", "uniform", "uniform_matched"} and repair_targets:
                repair_query_attempts += len(repair_targets)
                remaining_budget = max(repair_doc_budget, 0) if repair_doc_budget is not None else None

                for sq in repair_targets:
                    step_answer = step_answer_map.get(sq, "")
                    target_reasons = uncovered_before_reasons.get(sq, [])
                    repair_rewrite_mode = _select_repair_rewrite_mode(target_reasons, repair_rewrite)
                    repair_query = _build_repair_query(sq, step_answer, repair_rewrite_mode)
                    repair_queries.append({
                        "subq": sq,
                        "query": repair_query,
                        "step_answer": step_answer,
                        "rewrite_mode": repair_rewrite_mode,
                        "reasons": target_reasons,
                    })
                    repair_hits = get_hits(repair_query, repair_subq_topk)
                    repair_hits_map[sq] = repair_hits

                    doc_cap = None if remaining_budget is None else remaining_budget
                    added = _merge_hits_into_pool(
                        pool,
                        provenance_map,
                        repair_hits,
                        source_kind="repair",
                        source_name=sq,
                        doc_budget=doc_cap,
                    )
                    repair_added_docs += added
                    if remaining_budget is not None:
                        remaining_budget = max(remaining_budget - added, 0)

            repair_docs_added_total += repair_added_docs
            coverage_hits_final = _combine_hits_map(used_subqs, subq_hits_map, repair_hits_map)
            final_candidate_pool_n = len(pool)
            final_k_effective = final_k if repair_keep_final_k else (final_k + max(repair_doc_budget, 0))

            final_selected_keys = _select_top_doc_keys(
                pool=pool,
                used_subqs=used_subqs,
                subq_hits_map=coverage_hits_final,
                q_norm=q_norm,
                final_k=final_k_effective,
                cov_mode=cov_mode,
                alpha=alpha,
            )
            if repair_mode in {"local", "uniform", "uniform_matched"} and repair_targets:
                final_selected_keys = _force_repair_target_docs(
                    final_selected_keys,
                    pool,
                    used_subqs,
                    coverage_hits_final,
                    q_norm,
                    repair_targets,
                    repair_hits_map,
                )
            final_docs = _materialize_docs(pool, final_selected_keys)
            uncovered_after, uncovered_after_diag, uncovered_after_reasons = _find_repair_targets(
                final_selected_keys,
                pool,
                resolved_plan,
                step_answers,
                used_subqs,
                coverage_hits_final,
            )
            final_support = _supporting_coverage(ex, final_docs)
            context, used_n = format_docs(final_docs, max_docs=min(max_docs, final_k_effective))
            final_retrieve_calls += 1
            final_docs_used_total += used_n

        pred = llm_answer(
            api_base=api_base,
            llm_model=llm_model,
            prompt=build_final_prompt(
                mainq=question,
                state_text=final_state_for_llm,
                docs_text=context if do_retrieve_final else None,
                candidates=None,
            ),
            docs_text=context if do_retrieve_final else "",
            answer_max_tokens=answer_max_tokens,
            system=cfg["system_rules"],
            stop=cfg["stop"],
            retries=2,
        )

        score = evaluate_answer_prediction(pred, gold, gold_id)
        ems.append(score["EM"])
        f1s.append(score["F1"])
        precisions.append(score["Precision"])
        recalls.append(score["Recall"])

        uncovered_before_counts.append(len(uncovered_before))
        uncovered_after_counts.append(len(uncovered_after))
        uncovered_before_ratios.append(len(uncovered_before) / max(len(used_subqs), 1) if used_subqs else 0.0)
        uncovered_after_ratios.append(len(uncovered_after) / max(len(used_subqs), 1) if used_subqs else 0.0)
        title_recalls_before.append(float(initial_support["gold_title_recall"]))
        title_recalls_after.append(float(final_support["gold_title_recall"]))
        fact_recalls_before.append(float(initial_support["gold_fact_recall"]))
        fact_recalls_after.append(float(final_support["gold_fact_recall"]))
        recovered_gold_title_total += len(
            set(final_support["gold_title_hit_titles"]) - set(initial_support["gold_title_hit_titles"])
        )
        recovered_gold_fact_total += len(
            set(final_support["gold_fact_hit_ids"]) - set(initial_support["gold_fact_hit_ids"])
        )

        detail_row = {
            "qid": qid,
            "pred": pred,
            "gold": gold,
            "gold_id": gold_id,
            "EM": score["EM"],
            "F1": score["F1"],
            "Precision": score["Precision"],
            "Recall": score["Recall"],
            "docs_used": used_n,
            "question": question,
            "raw_plan": raw_plan,
            "plan": plan,
            "resolved_plan": resolved_plan,
            "step_answers": step_answers,
            "do_retrieve_final": bool(do_retrieve_final),
            "final_query": final_query,
            "last_ans": last_ans,
            "repair_applied": bool(repair_targets),
            "repair_mode": repair_mode,
            "repair_gate": repair_gate,
            "repair_gate_info": repair_gate_info,
            "repair_queries": repair_queries,
            "uncovered_subqs_before": uncovered_before,
            "uncovered_subqs_after": uncovered_after,
            "uncovered_subq_reasons_before": uncovered_before_reasons,
            "uncovered_subq_reasons_after": uncovered_after_reasons,
            "supporting_title_recall_before": float(initial_support["gold_title_recall"]),
            "supporting_title_recall_after": float(final_support["gold_title_recall"]),
            "supporting_fact_recall_before": float(initial_support["gold_fact_recall"]),
            "supporting_fact_recall_after": float(final_support["gold_fact_recall"]),
            "meta": {
                "subq_set": subq_set,
                "all_subqs_n": len(subqs_all),
                "flagged_subqs_n": len(subqs_flagged),
                "used_subqs_n": len(used_subqs),
                "alpha": alpha,
                "candidate_pool_source": candidate_pool_source,
                "q_topk": q_topk,
                "subq_topk": subq_topk,
                "step_pool_topk": topk,
                "final_k": final_k,
                "cov_mode": cov_mode,
                "query_variant": query_variant,
                "entity_pool_variant": entity_pool_variant,
                "entity_question_terms": int(entity_question_terms),
                "entity_pool_subqs": int(sum(1 for v in subq_entity_rewrite_map.values() if v)),
                "final_use_state": bool(final_use_state),
                "candidate_pool_n_before_repair": initial_candidate_pool_n,
                "candidate_pool_n_after_repair": final_candidate_pool_n,
                "final_retrieve_policy": final_retrieve_policy,
                "filter_unresolved": bool(filter_unresolved),
                "repair_subq_topk": repair_subq_topk,
                "repair_max_subqs": repair_max_subqs,
                "repair_rewrite": repair_rewrite,
                "repair_gate": repair_gate,
                "repair_doc_budget": repair_doc_budget,
                "repair_keep_final_k": bool(repair_keep_final_k),
                "repair_docs_added": repair_added_docs,
            }
        }

        if collect_audit:
            pool_covers_after = _get_doc_covers(list(pool.keys()), used_subqs, coverage_hits_final)
            selected_covers_before = _get_doc_covers(initial_selected_keys, used_subqs, coverage_hits_initial)
            selected_covers_after = _get_doc_covers(final_selected_keys, used_subqs, coverage_hits_final)
            detail_row["audit"] = {
                "question": question,
                "subqs": used_subqs,
                "question_query_variants": q_query_variants,
                "question_retrieval_titles": [(h.get("title") or "").strip() for h in q_hits],
                "subq_retrieval": [
                    {
                        "subq": sq,
                        "query_variants": subq_query_variants_map.get(sq, []),
                        "entity_complete": subq_entity_rewrite_map.get(sq),
                        "titles": [(h.get("title") or "").strip() for h in subq_hits_map.get(sq, [])],
                        "repair_titles": [(h.get("title") or "").strip() for h in repair_hits_map.get(sq, [])],
                    }
                    for sq in used_subqs
                ],
                "candidate_pool": [
                    _doc_to_audit(pool[k], provenance_map.get(k), pool_covers_after.get(k, set()))
                    for k in pool.keys()
                ],
                "selected_top_k_before_repair": [
                    _doc_to_audit(pool[k], provenance_map.get(k), selected_covers_before.get(k, set()))
                    for k in initial_selected_keys
                ],
                "selected_top_k_after_repair": [
                    _doc_to_audit(pool[k], provenance_map.get(k), selected_covers_after.get(k, set()))
                    for k in final_selected_keys
                ],
                "final_input_docs": [
                    _doc_to_audit(pool[k], provenance_map.get(k), selected_covers_after.get(k, set()))
                    for k in final_selected_keys
                ],
                "supporting_hits_before": initial_support,
                "supporting_hits_after": final_support,
                "coverage_diagnostics_before": uncovered_before_diag,
                "coverage_diagnostics_after": uncovered_after_diag,
                "prediction": pred,
            }

        if audit_handle is not None:
            payload = dict(detail_row)
            payload["run_meta"] = run_meta
            audit_handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            if not keep_audit_in_memory and "audit" in detail_row:
                detail_row.pop("audit", None)

        per_q.append(detail_row)

    if audit_handle is not None:
        audit_handle.close()

    avg_final_docs = float(final_docs_used_total / max(final_retrieve_calls, 1)) if final_retrieve_calls else 0.0
    avg_resolve_docs = float(resolve_total_docs_used / max(resolve_retrieve_calls, 1)) if resolve_retrieve_calls else 0.0
    return {
        "mode": "retrieval_aug_v2_hybrid",
        "policy": policy,
        "subq_set": subq_set,
        "cov_mode": cov_mode,
        "candidate_pool_source": candidate_pool_source,
        "query_variant": query_variant,
        "entity_pool_variant": entity_pool_variant,
        "entity_question_terms": int(entity_question_terms),
        "final_use_state": bool(final_use_state),
        "alpha": alpha,
        "q_topk": int(q_topk),
        "subq_topk": int(subq_topk),
        "final_k": int(final_k),
        "final_retrieve_policy": final_retrieve_policy,
        "n_questions": int(len(ems)),
        "EM": float(np.mean(ems)) if ems else 0.0,
        "F1": float(np.mean(f1s)) if f1s else 0.0,
        "Precision": float(np.mean(precisions)) if precisions else 0.0,
        "Recall": float(np.mean(recalls)) if recalls else 0.0,
        "retrieve_rate": float(resolve_retrieve_calls / max(resolve_total_steps, 1)) if resolve_total_steps else 0.0,
        "retrieve_calls": int(resolve_retrieve_calls),
        "total_steps": int(resolve_total_steps),
        "avg_docs_per_retrieve": avg_resolve_docs,
        "final_retrieve_calls": int(final_retrieve_calls),
        "avg_docs_final_retrieve": avg_final_docs,
        "aug_query_calls": int(aug_query_calls),
        "entity_pool_query_attempts": int(entity_pool_query_attempts),
        "missing_plan": int(missing_plan),
        "filter_unresolved": bool(filter_unresolved),
        "repair_mode": repair_mode,
        "repair_subq_topk": int(repair_subq_topk),
        "repair_max_subqs": int(repair_max_subqs),
        "repair_rewrite": repair_rewrite,
        "repair_gate": repair_gate,
        "repair_doc_budget": int(repair_doc_budget),
        "repair_keep_final_k": bool(repair_keep_final_k),
        "repair_applied_questions": int(repair_applied_questions),
        "repair_gate_triggered_questions": int(repair_gate_triggered_questions),
        "repair_gate_suppressed_questions": int(repair_gate_suppressed_questions),
        "repair_query_attempts": int(repair_query_attempts),
        "repair_docs_added_total": int(repair_docs_added_total),
        "avg_uncovered_subqs_before": float(np.mean(uncovered_before_counts)) if uncovered_before_counts else 0.0,
        "avg_uncovered_subqs_after": float(np.mean(uncovered_after_counts)) if uncovered_after_counts else 0.0,
        "avg_uncovered_ratio_before": float(np.mean(uncovered_before_ratios)) if uncovered_before_ratios else 0.0,
        "avg_uncovered_ratio_after": float(np.mean(uncovered_after_ratios)) if uncovered_after_ratios else 0.0,
        "supporting_title_recall_before": float(np.mean(title_recalls_before)) if title_recalls_before else 0.0,
        "supporting_title_recall_after": float(np.mean(title_recalls_after)) if title_recalls_after else 0.0,
        "supporting_fact_recall_before": float(np.mean(fact_recalls_before)) if fact_recalls_before else 0.0,
        "supporting_fact_recall_after": float(np.mean(fact_recalls_after)) if fact_recalls_after else 0.0,
        "recovered_gold_title_total": int(recovered_gold_title_total),
        "recovered_gold_fact_total": int(recovered_gold_fact_total),
        "details": per_q,
    }


def run_baseline_q_bm25(
    examples,
    retriever,
    *,
    api_base, llm_model,
    dataset=None,
    topk=20, max_docs=5,
    answer_max_tokens=32,
):
    cfg = get_dataset_cfg(dataset)
    ems, f1s, precisions, recalls = [], [], [], []
    per_q = []

    for ex in tqdm(examples, desc="E2E[baseline_qbm25]"):
        qid = ex["qid"]
        mainq = (ex["question"] or "").strip()
        gold = ex["gold"]
        gold_id = ex.get("gold_id")
        if not mainq or not _has_gold_answer(gold):
            continue

        docs = retriever.retrieve(mainq, topk=topk)
        docs_text, used_n = format_docs(docs, max_docs=max_docs)

        pred = llm_answer(
            api_base=api_base,
            llm_model=llm_model,
            prompt=build_final_prompt(mainq=mainq, state_text="", docs_text=docs_text, candidates=None),
            docs_text=docs_text,
            answer_max_tokens=answer_max_tokens,
            system=cfg["system_rules"],
            stop=cfg["stop"],
            retries=2
        )

        score = evaluate_answer_prediction(pred, gold, gold_id)
        ems.append(score["EM"])
        f1s.append(score["F1"])
        precisions.append(score["Precision"])
        recalls.append(score["Recall"])
        per_q.append({
            "qid": qid,
            "pred": pred,
            "gold": gold,
            "gold_id": gold_id,
            "EM": score["EM"],
            "F1": score["F1"],
            "Precision": score["Precision"],
            "Recall": score["Recall"],
            "docs_used": used_n
        })

    avg_final_docs = float(np.mean([x["docs_used"] for x in per_q])) if per_q else 0.0
    return {
        "mode": "baseline_q_bm25",
        "n_questions": int(len(ems)),
        "EM": float(np.mean(ems)) if ems else 0.0,
        "F1": float(np.mean(f1s)) if f1s else 0.0,
        "Precision": float(np.mean(precisions)) if precisions else 0.0,
        "Recall": float(np.mean(recalls)) if recalls else 0.0,
        "retrieve_rate": 0.0,
        "retrieve_calls": 0,
        "total_steps": 0,
        "avg_docs_per_retrieve": 0.0,
        "final_retrieve_calls": int(len(per_q)),
        "avg_docs_final_retrieve": avg_final_docs,
        "details": per_q,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate coverage-based selection and fixed-context-size evidence repair."
    )
    ap.add_argument("--test_path", required=True, help="raw QA dataset (.jsonl or .json) with question+answer")

    ap.add_argument("--mode", required=True,
                    choices=("decomposer","baseline_llm","baseline_qbm25","plan_only","resolve_only","retrieval_aug"))
    ap.add_argument("--aug_subq_set", choices=("flagged", "all"), default="flagged")
    ap.add_argument("--aug_subq_topk", type=int, default=10)
    ap.add_argument("--aug_q_topk", type=int, default=10)
    ap.add_argument("--aug_final_k", type=int, default=5)
    ap.add_argument("--aug_alpha", type=float, default=0.1)
    ap.add_argument("--aug_cov_mode", choices=("bm25_sum", "bm25_avg", "hit_count", "greedy_cover", "greedy_setwise_v1"), default="greedy_cover")
    ap.add_argument("--aug_candidate_pool_source", choices=("step_retrieval", "requery_union"), default="step_retrieval")
    ap.add_argument("--aug_query_variant", choices=("none", "mq_v1"), default="none")
    ap.add_argument("--aug_entity_pool", choices=("none", "ec_v1"), default="none")
    ap.add_argument("--aug_entity_question_terms", type=int, default=4)
    ap.add_argument("--final_use_state", action="store_true")
    ap.add_argument("--aug_filter_unresolved", action="store_true")
    ap.add_argument("--repair_mode", choices=("none", "local", "uniform", "uniform_matched"), default="none")
    ap.add_argument("--repair_subq_topk", type=int, default=10)
    ap.add_argument("--repair_max_subqs", type=int, default=2)
    ap.add_argument("--repair_rewrite", choices=("none", "answer_anchor", "reason_aware_v1"), default="none")
    ap.add_argument("--repair_gate", choices=("none", "conservative_v1"), default="none")
    ap.add_argument("--repair_doc_budget", type=int, default=2)

    ap.add_argument("--decomp_api_base", type=str, default=None)
    ap.add_argument("--decomp_model", type=str, default=None)
    ap.add_argument("--decomp_max_tokens", type=int, default=256)

    ap.add_argument("--policy", type=str, default="model", choices=["model", "always", "never"])
    ap.add_argument("--final_retrieve_policy", type=str, default="same",
                    choices=["same", "always", "never", "heuristic"])

    ap.add_argument("--api_base", type=str, default="http://127.0.0.1:8001")
    ap.add_argument("--llm_model", type=str, default="llama3_base")

    ap.add_argument("--es_host", type=str, default="http://127.0.0.1:9200")
    ap.add_argument("--es_index", type=str, default="wikipedia")

    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--max_docs", type=int, default=5)
    ap.add_argument("--max_state_chars", type=int, default=1200)
    ap.add_argument("--answer_max_tokens", type=int, default=32)

    ap.add_argument("--dataset", type=str, default=None,
                    help="hotpotqa or 2wiki. If None, infer from --test_path.")
    ap.add_argument("--out", type=str, default="e2e_decomp_results.json")
    ap.add_argument("--audit_out", type=str, default=None,
                    help="Optional JSONL path for per-question audit rows.")
    ap.add_argument(
        "--save_details",
        action="store_true",
        help="Include per-question details in JSON and write a .details.txt sidecar.",
    )
    ap.add_argument("--max_n", type=int, default=0, help="0=all, else limit N examples")
    ap.add_argument("--plan_out", type=str, default=None,
                    help="(mode=plan_only) write decomposer plans to this JSONL path")
    ap.add_argument("--plan_cache", type=str, default=None,
                    help="(mode=decomposer/retrieval_aug) read plans from this JSONL cache")
    ap.add_argument("--resume_plans", action="store_true",
                    help="(mode=plan_only) if plan_out exists, skip already-dumped qids")
    ap.add_argument("--resolved_plan_out", type=str, default=None,
                help="(mode=resolve_only) write resolved plans to this JSONL path")
    ap.add_argument("--resolved_plan_cache", type=str, default=None,
                    help="(mode=retrieval_aug) read resolved plans from this JSONL cache")
    ap.add_argument("--resume_resolved", action="store_true",
                    help="(mode=resolve_only) if resolved_plan_out exists, skip already-dumped qids")
    ap.set_defaults(repair_keep_final_k=True)
    ap.add_argument("--repair_expand_final_k", dest="repair_keep_final_k", action="store_false",
                    help="Allow repair docs to expand final top-k instead of keeping the same final budget.")
    args = ap.parse_args()

    dataset = args.dataset or infer_dataset_from_path(args.test_path)

    examples = load_raw_qa(args.test_path)
    if args.max_n and args.max_n > 0:
        examples = examples[:args.max_n]
    print(f"[INFO] loaded n={len(examples)} from {args.test_path}  dataset={dataset}")

    if args.mode == "plan_only":
        if not args.decomp_api_base or not args.decomp_model:
            raise ValueError("--mode plan_only requires --decomp_api_base and --decomp_model")
        if not args.plan_out:
            raise ValueError("--mode plan_only requires --plan_out (jsonl path)")

        decomposer = DecomposerVLLM(
            api_base=args.decomp_api_base,
            model=args.decomp_model,
            system=DECOMP_SYSTEM_DEFAULT,
            max_tokens=args.decomp_max_tokens,
            stop=None,
            timeout=180
        )
        dump_plans_only(examples, decomposer, args.plan_out, resume=args.resume_plans)
        return
    if args.mode == "resolve_only":
        assert args.plan_cache, "--plan_cache is required for resolve_only"
        assert args.resolved_plan_out, "--resolved_plan_out is required for resolve_only"

        plan_cache = load_plan_cache(args.plan_cache)
        print(f"[INFO] loaded plan_cache n={len(plan_cache)} from {args.plan_cache}")

        retriever = ESBM25Retriever(host=args.es_host, index=args.es_index)

        dump_resolved_plans_only(
            examples,
            plan_cache,
            retriever,
            api_base=args.api_base,
            llm_model=args.llm_model,
            dataset=dataset,
            policy=args.policy,
            topk=args.topk,
            max_docs=args.max_docs,
            max_state_chars=args.max_state_chars,
            answer_max_tokens=args.answer_max_tokens,
            out_jsonl=args.resolved_plan_out,
            resume=args.resume_resolved,
        )
        return
    retriever = ESBM25Retriever(host=args.es_host, index=args.es_index)
    rows = []

    if args.mode == "decomposer":
        plan_cache = None
        if args.plan_cache:
            plan_cache = load_plan_cache(args.plan_cache)
            print(f"[INFO] loaded plan_cache n={len(plan_cache)} from {args.plan_cache}")
        if not args.decomp_api_base or not args.decomp_model:
            raise ValueError("--mode decomposer requires --decomp_api_base and --decomp_model")

        decomposer = DecomposerVLLM(
            api_base=args.decomp_api_base,
            model=args.decomp_model,
            system=DECOMP_SYSTEM_DEFAULT,
            max_tokens=args.decomp_max_tokens,
            stop=None,
            timeout=180
        )

        row = run_e2e_decomposer(
            examples=examples,
            decomposer=decomposer,
            retriever=retriever,
            api_base=args.api_base,
            llm_model=args.llm_model,
            dataset=dataset,
            policy=args.policy,
            final_retrieve_policy=args.final_retrieve_policy,
            topk=args.topk,
            max_docs=args.max_docs,
            max_state_chars=args.max_state_chars,
            answer_max_tokens=args.answer_max_tokens,
            plan_cache=plan_cache,
        )
        rows.append(row)

        print(f"[RESULT] mode=decomposer policy={args.policy} "
              f"EM={row['EM']:.3f} F1={row['F1']:.3f} "
              f"P={row['Precision']:.3f} R={row['Recall']:.3f} "
              f"ret_rate={row['retrieve_rate']:.3f} nQ={row['n_questions']}")

    elif args.mode == "baseline_llm":
        row = run_baseline_llm_only(
            examples=examples,
            api_base=args.api_base,
            llm_model=args.llm_model,
            dataset=dataset,
            max_state_chars=args.max_state_chars,
            answer_max_tokens=args.answer_max_tokens,
        )
        rows.append(row)
        print(f"[RESULT] mode=baseline_llm EM={row['EM']:.3f} F1={row['F1']:.3f} "
              f"P={row['Precision']:.3f} R={row['Recall']:.3f} nQ={row['n_questions']}")

    elif args.mode == "baseline_qbm25":
        row = run_baseline_q_bm25(
            examples=examples,
            retriever=retriever,
            api_base=args.api_base,
            llm_model=args.llm_model,
            dataset=dataset,
            topk=args.topk,
            max_docs=args.max_docs,
            answer_max_tokens=args.answer_max_tokens,
        )
        rows.append(row)
        print(f"[RESULT] mode=baseline_qbm25 EM={row['EM']:.3f} F1={row['F1']:.3f} "
              f"P={row['Precision']:.3f} R={row['Recall']:.3f} nQ={row['n_questions']}")

    elif args.mode == "retrieval_aug":
        if not args.plan_cache:
            raise ValueError("--plan_cache is required for retrieval_aug")
        plan_cache = load_plan_cache(args.plan_cache)
        print(f"[INFO] loaded plan_cache n={len(plan_cache)} from {args.plan_cache}")
        resolved_cache = load_resolved_cache(args.resolved_plan_cache) if args.resolved_plan_cache else None
        if resolved_cache is not None:
            print(f"[INFO] loaded resolved_cache n={len(resolved_cache)} from {args.resolved_plan_cache}")
        row = run_retrieval_aug(
            examples,
            plan_cache,
            retriever,
            api_base=args.api_base,
            llm_model=args.llm_model,
            dataset=dataset,
            policy=args.policy,
            topk=args.topk,
            max_docs=args.max_docs,
            max_state_chars=args.max_state_chars,
            answer_max_tokens=args.answer_max_tokens,
            subq_set=args.aug_subq_set,
            subq_topk=args.aug_subq_topk,
            q_topk=args.aug_q_topk,
            final_k=args.aug_final_k,
            alpha=args.aug_alpha,
            cov_mode=args.aug_cov_mode,
            candidate_pool_source=args.aug_candidate_pool_source,
            query_variant=args.aug_query_variant,
            entity_pool_variant=args.aug_entity_pool,
            entity_question_terms=args.aug_entity_question_terms,
            final_use_state=args.final_use_state,
            max_n=args.max_n,
            resolved_cache=resolved_cache,
            final_retrieve_policy=args.final_retrieve_policy,
            filter_unresolved=args.aug_filter_unresolved,
            repair_mode=args.repair_mode,
            repair_subq_topk=args.repair_subq_topk,
            repair_max_subqs=args.repair_max_subqs,
            repair_rewrite=args.repair_rewrite,
            repair_gate=args.repair_gate,
            repair_doc_budget=args.repair_doc_budget,
            repair_keep_final_k=args.repair_keep_final_k,
            collect_audit=bool(args.save_details or args.audit_out),
            audit_out=args.audit_out,
            keep_audit_in_memory=args.save_details,
        )
        rows.append(row)
        print(f"[RESULT] mode=retrieval_aug subq_set={args.aug_subq_set} cov={args.aug_cov_mode} "
              f"EM={row['EM']:.3f} F1={row['F1']:.3f} "
              f"P={row['Precision']:.3f} R={row['Recall']:.3f} "
              f"nQ={row['n_questions']} missing_plan={row['missing_plan']}")

    else:
        raise ValueError("Unknown mode")

    out_rows = []
    for r in rows:
        rr = dict(r)
        if not args.save_details:
            rr.pop("details", None)
        out_rows.append(rr)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)
    write_evaluation_artifacts(args.out, rows, include_details=args.save_details)
    if args.audit_out and args.mode != "retrieval_aug":
        write_audit_jsonl(args.audit_out, rows)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
