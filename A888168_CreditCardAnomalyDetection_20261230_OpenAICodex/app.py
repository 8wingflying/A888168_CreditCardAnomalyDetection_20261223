"""FastAPI service and Gradio interface for the selected model."""
from functools import lru_cache
import os
from pathlib import Path


from fastapi import FastAPI, HTTPException
import gradio as gr
import joblib
import numpy as np

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError
from threadpoolctl import threadpool_limits

from modeling import FEATURES

ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("MODEL_PATH", ROOT / "results" / "model.joblib"))
app = FastAPI(title="信用卡異常偵測 API", version="1.0.0")


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: list[FiniteFloat] = Field(min_length=30, max_length=30)


class Prediction(BaseModel):
    anomaly_score: float
    threshold: float
    flagged: bool
    classifier: str
    sampler: str
    reduction: str


@lru_cache(maxsize=1)
def load_model():
    if not MODEL.is_file():
        raise HTTPException(503, "模型尚未建立，請先執行 train.py。")
    artifact = joblib.load(MODEL)
    if artifact["features"] != FEATURES:
        raise HTTPException(503, "模型特徵與 API 規格不符。")
    return artifact


@app.get("/health")
def health():
    artifact = load_model()
    return {"status": "ready", "selection": artifact["selection"]}


@app.get("/features")
def feature_schema():
    return {"features": FEATURES}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    artifact = load_model()
    selection = artifact["selection"]
    vector = np.asarray([transaction.features], dtype=np.float64)
    with threadpool_limits(limits=1):
        vector = artifact["scaler"].transform(vector)
        if artifact["reducer"] is not None:
            vector = artifact["reducer"].transform(vector)
        score = float(artifact["model"].predict_proba(vector)[0, 1])
    return Prediction(anomaly_score=score, flagged=score >= selection["threshold"], **selection)


def predict_from_form(*features):
    try:
        prediction = predict(Transaction(features=list(features)))
    except ValidationError as exc:
        raise gr.Error("30 個欄位皆須填入有限數值。") from exc
    except HTTPException as exc:
        raise gr.Error(str(exc.detail)) from exc
    result = "標記為異常" if prediction.flagged else "未標記為異常"
    return (f"### {result}\n異常分數 **{prediction.anomaly_score:.5f}** ｜ "
            f"門檻 **{prediction.threshold:.5f}**\n\n"
            f"{prediction.classifier} · {prediction.sampler} · {prediction.reduction}")


with gr.Blocks(title="信用卡異常偵測") as demo:
    gr.Markdown("# 信用卡異常偵測\n輸入交易特徵 Time、V1–V28、Amount，查看異常分數。")
    inputs = []
    for start in range(0, len(FEATURES), 5):
        with gr.Row():
            for feature in FEATURES[start:start + 5]:
                inputs.append(gr.Number(label=feature, value=0.0))
    submit = gr.Button("偵測異常", variant="primary")
    display = gr.Markdown()
    submit.click(predict_from_form, inputs, display, concurrency_limit=1)

app = gr.mount_gradio_app(app, demo, path="/gradio", show_error=False)

