# Classifier/embedding worker. Build context: repository root.
#   docker build -f classifier/Dockerfile .                           -> slim, fake mode (no torch)
#   docker build -f classifier/Dockerfile --build-arg WITH_MODEL=true . -> CPU torch + transformers
FROM python:3.12-slim
ARG WITH_MODEL=false
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn[standard]>=0.30" "pydantic>=2.7"
COPY classifier/requirements-model.txt /tmp/requirements-model.txt
RUN if [ "$WITH_MODEL" = "true" ]; then pip install --no-cache-dir -r /tmp/requirements-model.txt; fi
COPY classifier ./classifier
# Create the Hugging Face cache dir as `app`: Compose mounts a named volume there, and an empty
# volume takes its owner from the image. Without this it is root-owned and model downloads fail.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/huggingface && chown -R app:app /home/app/.cache
USER app
ENV PYTHONUNBUFFERED=1 HF_HOME=/home/app/.cache/huggingface
EXPOSE 8001
CMD ["uvicorn", "classifier.app:app", "--host", "0.0.0.0", "--port", "8001", "--no-access-log"]
