"""Run with python audit.py. Test edits are probes only, never training data."""
import re
import joblib
import numpy as np
from lens import SOURCE, clean

MOON = "Apollo 11 lands on the Moon."
FULL = MOON + "\nNeil Armstrong and Buzz Aldrin landed on the Moon on July 20, 1969."
CASES = {
    "headline": MOON,
    "report": FULL,
    "location": FULL.replace("the Moon", "Mars"),
    "date": FULL.replace("1969", "1985"),
    "name": FULL.replace("Neil Armstrong", "Isaac Newton"),
    "number": FULL.replace("11", "99"),
    "opposite": FULL.replace("landed", "did not land"),
    "video": "Video via NASA shows Buzz Aldrin on the Moon during Apollo 11.",
    "sensational": "Incredible! Humans walked on the Moon in 1969!",
    "launch": "NASA launched SPHEREx and PUNCH on March 11, 2025, from California.",
}


def audit(model):
    v, c = model[0], model[-1]
    names = v.get_feature_names_out()
    w = c.coef_[0]
    suspect = re.compile(rf"\b(?:{SOURCE}|via|said|video|read more|copyright|subscribe|advertisement)\b")
    flagged = [int(i) for i in np.argsort(-abs(w)) if suspect.search(names[i])]
    result = dict(total=len(w), flagged=len(flagged),
                  strongest=[(str(names[i]), float(w[i])) for i in flagged[:20]], probes={})
    for key, text in CASES.items():
        variants = [text, "WASHINGTON (Reuters) - " + text, "Reuters " + text,
                    "LONDON (AP) - " + text, text + "\nRead more"]
        scores = model.decision_function(variants)
        result["probes"][key] = [round(float(s), 5) for s in scores]
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(audit(joblib.load("fake_news_model.joblib")), indent=2))
