FROM python:3.14-slim
WORKDIR /app
ENV GRADIO_ANALYTICS_ENABLED=False PYTHONUNBUFFERED=1 PORT=8080
COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY app.py modeling.py ./
COPY results/model.joblib ./results/model.joblib
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port \"$PORT\""]

