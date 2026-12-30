"""Standard-library forest inference for Gradio Lite."""
from math import isfinite
from struct import pack, unpack


def score(values, model):
    if len(values) != len(model["features"]) or any(v is None or not isfinite(v) for v in values):
        raise ValueError("請填寫全部 30 個有限數值。")
    try:
        vector = [unpack("f", pack("f", (value - mean) / scale))[0]
                  for value, mean, scale in zip(values, model["mean"], model["scale"], strict=True)]
    except OverflowError as exc:
        raise ValueError("交易特徵超出模型可處理的數值範圍。") from exc
    if not all(map(isfinite, vector)):
        raise ValueError("交易特徵超出模型可處理的數值範圍。")
    votes = []
    for tree in model["trees"]:
        node = 0
        while True:
            branch = tree[node]
            if len(branch) == 1:
                votes.append(branch[0])
                break
            feature, threshold, left, right = branch
            node = left if vector[feature] <= threshold else right
    return sum(votes) / len(votes)


def launch(model):
    import gradio as gr

    def predict(*values):
        try:
            probability = score(values, model)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        threshold = model["threshold"]
        decision = "標記為異常" if probability >= threshold else "未標記為異常"
        return f"### {decision}\n異常分數 **{probability:.5f}** ｜ 門檻 **{threshold:.5f}**"

    with gr.Blocks() as demo:
        gr.Markdown("# 信用卡異常偵測\n輸入 Time、V1–V28 和 Amount，使用 Random Forest 模型取得異常分數。")
        inputs = []
        for start in range(0, len(model["features"]), 5):
            with gr.Row():
                for name in model["features"][start:start + 5]:
                    inputs.append(gr.Number(label=name, value=0.0))
        submit = gr.Button("偵測異常", variant="primary")
        result = gr.Markdown()
        submit.click(predict, inputs, result)
    demo.launch()

