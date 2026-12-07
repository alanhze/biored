# Phase 10: the extraction API. Build from the repo root:
#   docker build -f serving/Dockerfile -t $IMAGE .
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# pyyaml and bioc only because biored.data may import them at module level; torch is never installed
RUN pip install --no-cache-dir onnxruntime tokenizers fastapi "uvicorn[standard]" numpy pydantic pyyaml bioc \
 && pip install --no-cache-dir --no-deps .
COPY serving/app.py ./app.py
COPY artifacts/serve/model.int8.onnx artifacts/serve/serving_config.json ./artifacts/
COPY artifacts/serve/tokenizer ./artifacts/tokenizer
ENV PORT=8080
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
