"""Generate the same Gradio entry point for the three hosting targets."""
import argparse
from html import escape
from pathlib import Path
from urllib.parse import urlsplit


def build(name, backend, output):
    parsed = urlsplit(backend)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Provide the public HTTPS base URL of the FastAPI service.")
    title = escape(name)
    gradio_url = escape(backend.rstrip("/") + "/gradio/")
    api_url = escape(backend.rstrip("/") + "/docs")
    document = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: dark; font-family: system-ui, sans-serif; background: #091222; color: #e6edf7 }}
body {{ margin: 0 auto; padding: 2rem 1rem; max-width: 80rem }}
h1 {{ margin: 0 0 1rem; font-size: clamp(1.8rem, 6vw, 3rem) }}
nav {{ margin-bottom: 1.2rem; display: flex; gap: 1rem; flex-wrap: wrap }}
a {{ color: #66e5db }}
iframe {{ display: block; width: 100%; min-height: 42rem; height: 72vh; border: 1px solid #38506f; border-radius: .65rem; background: #fff }}
</style>
</head>
<body>
<main>
<h1>信用卡異常偵測</h1>
<nav aria-label="專案連結"><a href="{gradio_url}">開啟 Gradio</a><a href="{api_url}">API 文件</a></nav>
<iframe src="{gradio_url}" title="信用卡異常偵測 Gradio 表單"></iframe>
</main>
</body>
</html>"""
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="A888168_CreditCardAnomalyDetection_20261230_OpenAICodex")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--output", type=Path, default=Path("deploy/site"))
    args = parser.parse_args()
    build(args.name, args.backend, args.output)

