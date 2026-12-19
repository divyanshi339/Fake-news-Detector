"""Shared preprocessing for candidates and diagnostics for fitted pipelines."""
import html
import re
import numpy as np

SOURCE = r"(?:reuters|associated press|ap|afp|bbc|cnn|pti)"
DATELINE = re.compile(
    rf"^(?:[A-Z][A-Z .,'-]{{1,45}}\s+)?\((?i:{SOURCE})\)\s*[-\u2013\u2014]+\s*")
BOILER = re.compile(r"^(?:advertisement|skip to (?:main )?content|read more|subscribe now|"
                   r"all rights reserved\.?|(?:\u00a9|copyright)\s+\d{4}\b.*)$", re.I)


def clean(text):
    text = re.sub(r"(?is)<(script|style|nav|footer)\b[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?i)<(?:br|/?p|/?div)\b[^>]*>", "\n", text)
    text = html.unescape(re.sub(r"</?[a-zA-Z][^>]*>", " ", text))
    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+", " ", text)
    lines = [line.strip() for line in text.splitlines()
             if line.strip() and not BOILER.fullmatch(line.strip())]
    text = " ".join(DATELINE.sub("", line) for line in lines)
    text = re.sub(r"(?i)\b(can)not\b", r"\1 not", text)
    text = re.sub(r"(?i)n['\u2019]t\b", " not", text)
    return " ".join(re.sub(r"[\x00-\x1f|*\u200b]+", " ", text).lower().split())


def lemma(text):
    # Conservative inflection dictionary. Keep names, numbers and polarity intact.
    forms = {"announced": "announce", "announces": "announce", "reported": "report",
             "reports": "report", "claims": "claim", "claimed": "claim",
             "children": "child", "cities": "city", "companies": "company"}
    return " ".join(forms.get(t, t) for t in clean(text).split())


def explain(model, text, x):
    vec, clf = model[0], model[-1]
    score = float(clf.decision_function(x)[0])
    terms = vec.build_analyzer()(text)
    coverage = sum(t in vec.vocabulary_ for t in terms) / max(len(terms), 1)
    indices = x.indices
    values = x.data * clf.coef_[0, indices]
    top = np.argsort(-np.abs(values))[:6]
    selected = set(indices[top])
    names = {i: t for t, i in vec.vocabulary_.items() if i in selected}
    factors = [dict(term=names[indices[k]], contribution=float(values[k])) for k in top]
    reasons = []
    if abs(score) < 0.2:
        reasons.append("Close to the decision boundary")
    if coverage < 0.3 or x.nnz < 5:
        reasons.append("Limited vocabulary coverage")
    if len(values) and max(abs(values)) > 0.5 * sum(abs(values)):
        reasons.append("One feature dominates the prediction")
    variants = ["WASHINGTON (Reuters) - " + text, text + "\nRead more"]
    stripped = DATELINE.sub("", text.strip())
    if stripped and stripped != text.strip():
        variants.append(stripped)
    if any((model.decision_function(variants) > 0) != (score > 0)):
        reasons.append("Changing a dateline or footer changes the label")
    return dict(score=score, coverage=coverage, factors=factors, warnings=reasons)
