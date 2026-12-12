# Streamlit demo of the explainable STS models (CPU only).
#
#   docker build -t nlp-project .
#   docker run -p 8501:8501 nlp-project      # then open http://localhost:8501
#
# The checkpoints are not in git: train the final models first
# (python -m src.training --config configs/final.yaml and configs/final_cross.yaml)
# so that models/checkpoints/{m3_minilm,bi_minilm,cross_distilroberta}-s42 exist.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY requirements-demo.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-demo.txt

COPY models/*.py models/
COPY src/*.py src/
COPY app.py .
COPY models/checkpoints/m3_minilm-s42 models/checkpoints/m3_minilm-s42
COPY models/checkpoints/bi_minilm-s42 models/checkpoints/bi_minilm-s42
COPY models/checkpoints/cross_distilroberta-s42 models/checkpoints/cross_distilroberta-s42

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
