# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface CHHUPI_DEVICE=cpu
WORKDIR /app
COPY deployment/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.15.0 --index-url ${TORCH_INDEX_URL} \
    && pip install --no-cache-dir -r /tmp/requirements.txt
COPY app.py /app/app.py
COPY redaction/ /app/redaction/
COPY deployment/serve.py /app/serve.py
COPY --from=model /config.json /generation_config.json /tokenizer.json /tokenizer_config.json /merges.txt /vocab.json /model.safetensors.index.json /LICENSE /opt/model/
COPY --from=model /model-00001-of-00002.safetensors /model-00002-of-00002.safetensors /opt/model/
COPY outputs/base-test-and-finetune-20261212T161403.591283Z/fine-tuning/20261212T162356.958900Z/adapter/adapter_config.json /opt/adapter/
COPY --chmod=0444 outputs/base-test-and-finetune-20261212T161403.591283Z/fine-tuning/20261212T162356.958900Z/adapter/adapter_model.safetensors /opt/adapter/
USER 10001:10001
EXPOSE 8000
CMD ["python", "/app/serve.py"]
