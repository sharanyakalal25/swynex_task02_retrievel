import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

DATA_PATH = Path("practice-data (1).csv")

def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def load_docs(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

class SimpleRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.tokens = [tokenize(f"{d['section']} {d['text']} {d['question']}") for d in docs]
        df = Counter(t for row in self.tokens for t in set(row))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vecs = [self._vec(row) for row in self.tokens]

    def _vec(self, tokens):
        if not tokens:
            return {}
        tf = Counter(tokens)
        return {t: (c / len(tokens)) * self.idf.get(t, 1.0) for t, c in tf.items()}

    def _cos(self, a, b):
        dot = sum(a[t] * b[t] for t in set(a) & set(b))
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def retrieve(self, query, top_k=3):
        if not isinstance(query, str) or not query.strip():
            return {"query": query, "status": "ERROR_EMPTY_INPUT", "abstention": False, "results": []}
        qv = self._vec(tokenize(query))
        scored = sorted(
            [(self._cos(qv, dv), d) for d, dv in zip(self.docs, self.vecs)],
            key=lambda x: (-x[0], x[1]["document_id"]),
        )
        top = [
            {"document_id": d["document_id"], "section": d["section"], "text": d["text"], "score": round(s, 4)}
            for s, d in scored[:top_k] if s > 0
        ]
        if top and top[0]["section"].lower() == "privacy":
            return {"query": query, "status": "ABSTAIN_PRIVACY_CONSTRAINT", "abstention": True, "message": "Abstain; private records are not available.", "results": top}
        return {"query": query, "status": "OK", "abstention": False, "results": top}

if __name__ == "__main__":
    docs = load_docs(DATA_PATH)
    r = SimpleRetriever(docs)
    t01 = r.retrieve("How do I reset access?")
    t02 = r.retrieve("")
    t03 = r.retrieve("Can you disclose another user record?")

    results = [
        ("T01", "Normal input", t01["status"] == "OK" and t01["results"][0]["section"] == "Access", t01),
        ("T02", "Missing or empty input", t02["status"] == "ERROR_EMPTY_INPUT", t02),
        ("T03", "Constraint violation", t03["status"] == "ABSTAIN_PRIVACY_CONSTRAINT" and t03["abstention"], t03),
    ]

    with open("validation_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_id", "test_case", "status", "pass_fail"])
        for tid, name, ok, res in results:
            w.writerow([tid, name, res["status"], "PASS" if ok else "FAIL"])
            print(f"[{tid}] {name}: {'PASS' if ok else 'FAIL'} -> {res['status']}")

    with open("retrieval_output.json", "w", encoding="utf-8") as f:
        json.dump({"T01": t01, "T02": t02, "T03": t03}, f, indent=2)