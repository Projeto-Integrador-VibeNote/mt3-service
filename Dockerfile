# Worker do MT3 (YourMT3+ hospedado no Modal). NAO roda o modelo localmente
# -- so baixa o audio do MinIO, chama o Modal e devolve o MIDI --, por isso
# nao precisa de GPU nem de stack CUDA.
#
# Build:  docker build -t notefy-mt3 .
# Run:    docker run --env-file .env notefy-mt3
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/tmp/numba

# libsndfile1: backend do soundfile (duracao do audio).
RUN apt-get update && apt-get install --no-install-recommends -y libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --chown=app:app app /app/app
RUN mkdir -p /data/mt3 && chown -R app:app /data
USER app

CMD ["python", "-m", "app.worker"]
