"""Export the fitted random forest and build a static Gradio Lite website."""
import argparse
import base64
import gzip
from html import escape
import json
from pathlib import Path
import sys

import joblib
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAME = "A888168_CreditCardAnomalyDetection_20261230_OpenAICodex"
CDN = "https://cdn.jsdelivr.net/npm/@gradio/lite@4.44.1/dist"


def export(artifact):
    model, scaler = artifact["model"], artifact["scaler"]
    if not isinstance(model, RandomForestClassifier) or artifact["reducer"] is not None:
        raise ValueError("The browser exporter supports random forests trained without reduction.")
    if list(model.classes_) != [0, 1]:
        raise ValueError("The forest must use labels 0 and 1.")
    trees = []
    for estimator in model.estimators_:
        source = estimator.tree_
        nodes = []
        for i, left in enumerate(source.children_left):
            if left == -1:
                counts = source.value[i, 0]
                nodes.append([float(counts[1] / counts.sum())])
            else:
                nodes.append([int(source.feature[i]), float(source.threshold[i]),
                              int(left), int(source.children_right[i])])
        trees.append(nodes)
    return {"features": artifact["features"], "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "threshold": artifact["selection"]["threshold"],
            "trees": trees}


def build(artifact, output):
    payload = json.dumps(export(artifact), separators=(",", ":"), allow_nan=False)
    encoded = base64.b64encode(gzip.compress(payload.encode(), mtime=0)).decode()
    source = Path(__file__).with_name("lite_app.py").read_text(encoding="utf-8").rstrip()
    page = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(NAME)}</title>
<script type="module" crossorigin src="{CDN}/lite.js"></script>
<link rel="stylesheet" href="{CDN}/lite.css">
</head>
<body>
<main>
<noscript>請啟用 JavaScript 以載入 Gradio 表單。</noscript>
<gradio-lite>
<gradio-file name="app.py" entrypoint>
{escape(source, quote=False)}

import base64
import gzip
import json
model = json.loads(gzip.decompress(base64.b64decode("{encoded}")))
launch(model)
</gradio-file>
</gradio-lite>
</main>
</body>
</html>
"""
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "results" / "model.joblib")
    parser.add_argument("--output", type=Path, default=ROOT / "deploy" / "site")
    args = parser.parse_args()
    build(joblib.load(args.model), args.output)

