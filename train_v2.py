"""Offline experiment. Input must contain independently reviewed examples."""
from collections import Counter
import csv
from datetime import date
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from audit import audit
from lens import clean, lemma

LABELS = ["FAKE", "REAL"]
FIELDS = "text label publisher published topic event_id evidence_url split".split()


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = [{k: (r.get(k) or "").strip() for k in FIELDS} for r in csv.DictReader(stream)]
    missing = Counter(k for r in rows for k in FIELDS if not r[k])
    print("Rows", len(rows), "missing", missing, "labels", Counter(r["label"] for r in rows))
    if missing or not rows:
        raise ValueError("Incomplete dataset")
    seen, events = {}, {}
    errors = Counter()
    for i, row in enumerate(rows):
        if row["label"] not in LABELS or row["split"] not in ("train", "validation", "test"):
            raise ValueError(f"Invalid label or split at record {i+1}")
        date.fromisoformat(row["published"])
        if not row["evidence_url"].startswith(("https://", "http://")):
            raise ValueError("Missing review link")
        for k in ("publisher", "topic", "event_id"):
            row[k] = row[k].casefold()
        key = clean(row["text"])
        if not key:
            raise ValueError("Empty after cleaning")
        if key in seen:
            errors["duplicate" if seen[key] == row["label"] else "conflicting label"] += 1
        seen[key] = row["label"]
        if events.setdefault(row["event_id"], row["split"]) != row["split"]:
            errors["event overlap"] += 1
    if errors:
        raise ValueError(errors)
    # Block highly similar word bigram pairs for human review, even within a split.
    m = TfidfVectorizer(ngram_range=(2, 2), binary=True, use_idf=False,
                         preprocessor=clean).fit_transform([r["text"] for r in rows])
    for start in range(0, len(rows), 128):
        sim = (m[start:start+128] @ m.T).tocoo()
        for a, b, value in zip(sim.row, sim.col, sim.data):
            if a+start < b and value >= .9:
                raise ValueError(f"Review near-duplicate records {a+start+1}, {b+1}")
    parts = [[r for r in rows if r["split"] == k] for k in ("train", "validation", "test")]
    for p in parts:
        if set(r["label"] for r in p) != set(LABELS):
            raise ValueError("Both classes required per split")
        print(p[0]["split"], Counter(r["label"] for r in p), Counter(r["topic"] for r in p))
    if any(max(r["published"] for r in p) >= min(r["published"] for r in q)
           for p, q in zip(parts, parts[1:])):
        raise ValueError("Use strictly chronological split windows")
    return parts


def evaluate(model, rows):
    if not rows:
        return None
    y = np.array([r["label"] for r in rows])
    x = model[0].transform([r["text"] for r in rows])
    ok = x.getnnz(axis=1) > 0
    pred = model[-1].predict(x).astype(object)
    pred[~ok] = "UNKNOWN"
    report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    report.update(accuracy=float(np.mean(y == pred)), total=len(y), rejected=int(sum(~ok)),
                  confusion=confusion_matrix(y, pred, labels=LABELS+["UNKNOWN"])[:2].tolist())
    return report


def select_candidate(train, val):
    x = [r["text"] for r in train]
    y = np.array([r["label"] for r in train])
    groups = [r["event_id"] for r in train]
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(x, y, groups))
    if any(len(set(y[idx])) < 2 for pair in folds for idx in pair):
        raise ValueError("Need more independent events per class")
    options = dict(tfidfvectorizer__max_features=[25000, 50000, 90000],
                   tfidfvectorizer__min_df=[1, 2, 4], tfidfvectorizer__max_df=[.95, 1.0],
                   tfidfvectorizer__sublinear_tf=[True, False],
                   linearsvc__C=[.1, .5, 1., 2.], linearsvc__class_weight=[None, "balanced"])
    scores = []
    best = None
    for kind, ranges in [("word", [(1,1), (1,2), (1,3)]), ("char_wb", [(3,5)])]:
        for span in ranges:
            params = dict(options, tfidfvectorizer__preprocessor=[clean, lemma])
            if kind == "word":
                params["tfidfvectorizer__stop_words"] = [None, ["the", "an", "of", "and"]]
            search = RandomizedSearchCV(make_pipeline(TfidfVectorizer(analyzer=kind, ngram_range=span),
                LinearSVC(random_state=42, max_iter=5000)), params, n_iter=12, cv=folds,
                scoring="f1_macro", random_state=42, n_jobs=1, error_score="raise")
            search.fit(x,y)
            model = search.best_estimator_
            f1 = evaluate(model, val)["macro avg"]["f1-score"]
            scores.append(dict(kind=kind, span=span, cv=search.best_score_, validation=f1,
                               params={k:getattr(v, "__name__", v) for k,v in search.best_params_.items()}))
            if best is None or f1 > best[0]:
                best = f1, model
    return best[1], scores


def run(path):
    train, val, test = read(path)
    base = joblib.load("fake_news_model.joblib")
    candidate, scores = select_candidate(train, val)
    slices = {"recent":test}
    for field in ("publisher","topic"):
        known = {r[field] for r in train+val}
        slices["unseen_"+field] = [r for r in test if r[field] not in known]
    result = {"validation_runs":scores}
    for name, model in [("baseline",base), ("candidate",candidate)]:
        result[name] = {k:evaluate(model,v) for k,v in slices.items()}
        result[name]["audit"] = audit(model)
    before, after = [result[k]["recent"] for k in ("baseline","candidate")]
    better = (after["accuracy"] > before["accuracy"] and
              after["macro avg"]["f1-score"] > before["macro avg"]["f1-score"])
    result["beats_baseline"] = better
    with open("comparison.json","x",encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
    if better:
        with open("fake_news_model_v2.joblib","xb") as stream:
            joblib.dump(candidate,stream)


if __name__ == "__main__":
    run(sys.argv[1])
