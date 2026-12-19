"""Offline claim benchmark. No model promotion or raw data export."""
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from urllib.request import urlopen
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components
from train_v2 import select_candidate, evaluate
from audit import audit
from lens import clean

hashes = {}


def download(name):
    with urlopen("https://huggingface.co/" + name, timeout=90) as f:
        data = f.read()
    hashes[name] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def claims():
    rows = []
    labels = {"supported": "REAL", "refuted": "FAKE"}
    for name in ("train", "dev"):
        for r in download(f"chenxwh/AVeriTeC/resolve/main/data/{name}.json"):
            label = labels.get(r["label"].lower())
            if not label or not r["claim_date"] or not r["fact_checking_article"]:
                continue
            date = datetime.strptime(r["claim_date"], "%d-%m-%Y").date().isoformat()
            if date < "2021":
                rows.append(dict(text=r["claim"], date=date, label=label, url=r["fact_checking_article"]))
    for r in download("datasets/TrustworthyComp/ClaimReview2025Q4/resolve/main/claim_review_2025q4.json"):
        label = labels.get(r["label"].lower())
        if label and r["review_url"] and "2025-10" <= r["date_published"] < "2026":
            rows.append(dict(text=r["claim"], date=r["date_published"], label=label,
                             url=r["review_url"], reviewer=r["fact_checker"]["name"]))
    # Group similar claims and shared review links before splitting.
    m = TfidfVectorizer(analyzer="char_wb", ngram_range=(4,4), preprocessor=clean).fit_transform(
        [r["text"] for r in rows])
    edges = (m @ m.T).tocsr()
    edges.data[edges.data < .66] = 0
    edges.eliminate_zeros()
    edges = edges.tolil()
    urls = {}
    for i,r in enumerate(rows):
        edges[i,urls.setdefault(r["url"],i)] = 1
    groups = connected_components(edges.tocsr(), directed=False)[1]
    parts = [[],[],[]]
    seen = set()
    for i in sorted(range(len(rows)), key=lambda i:rows[i]["date"]):
        r = rows[i]
        if groups[i] in seen or not clean(r["text"]):
            continue
        seen.add(groups[i])
        r["event_id"] = str(groups[i])
        parts[int(r["date"] >= "2020-09")+int(r["date"] >= "2025")].append(r)
    return parts


def articles(path):
    import openpyxl
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = [dict(text=r[1]+"\n"+r[2], label=r[7]) for r in list(book["News Dataset"].values)[1:]]
    book.close()
    def split(data, frac):
        return train_test_split(data, test_size=frac, stratify=[r["label"] for r in data], random_state=42)
    train, rest = split(rows,.3)
    val, test = split(rest,.5)
    return train, val, test


def main():
    train, val, test = claims()
    info = dict(hashes=hashes, counts=[Counter(r["label"] for r in p) for p in (train,val,test)],
                reviewers=Counter(r["reviewer"] for r in test))
    print(info, flush=True)
    candidate, scores = select_candidate(train,val)
    info["validation"] = scores
    print(scores, flush=True)
    base = joblib.load("fake_news_model.joblib")
    old, validation, historical = articles(sys.argv[1])
    # Fit the selected preprocessing/configuration on both training sources only.
    combined = train + old
    candidate.fit([r["text"] for r in combined],[r["label"] for r in combined])
    for name, model in [("baseline",base), ("candidate",candidate)]:
        info[name] = dict(audit=audit(model))
        for key, data in [("claims",test), ("articles",historical), ("article_validation",validation)]:
            report = evaluate(model, data)
            info[name][key] = report
            print(name,key,report["accuracy"],report["macro avg"],report["confusion"],flush=True)
    Path("benchmark.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
