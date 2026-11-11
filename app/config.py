"""
Configuracao do worker do MT3 (YourMT3+ no Modal). Mesmo padrao dos outros
servicos: variaveis de ambiente, com .env em dev.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Redis / filas ---
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
# O Go publica aqui os jobs que escolheram o modelo MT3 (nao passam pelo separator).
FILA_JOBS_MT3 = os.getenv("FILA_JOBS_MT3", "fila:mt3:jobs")
# Mesma fila de eventos do transcriber padrao: o orquestrador Go ja a consome
# e os tipos de evento (transcricao.concluida / transcricao.falhou) sao os mesmos.
FILA_EVENTOS = os.getenv("FILA_EVENTOS", "fila:transcricao:eventos")

# --- MinIO ---
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "notefy-audio")
MINIO_USE_SSL = os.getenv("MINIO_USE_SSL", "false").lower() == "true"

# --- Modal ---
# O app e a classe publicados por `modal deploy modal_app/yourmt3_modal.py`.
MODAL_APP_NAME = os.getenv("MODAL_APP_NAME", "yourmt3-plus")
MODAL_CLASS_NAME = os.getenv("MODAL_CLASS_NAME", "YourMT3")
# MODAL_TOKEN_ID / MODAL_TOKEN_SECRET sao lidos direto pelo cliente do Modal.

# --- Guardas de custo (o credito do Modal e limitado) ---
# Audio mais longo que isso e recusado aqui, antes de acordar a GPU. Precisa
# ser <= MT3_MAX_DURACAO do modal_app (la e a segunda barreira).
MT3_MAX_DURACAO_SEGUNDOS = int(os.getenv("MT3_MAX_DURACAO_SEGUNDOS", "360"))
# Teto de jobs por dia (UTC); 0 desliga. Protege o credito de um loop/abuso.
MT3_MAX_JOBS_POR_DIA = int(os.getenv("MT3_MAX_JOBS_POR_DIA", "40"))

# --- Diretorio local de trabalho (dentro do container) ---
DIR_TRABALHO = os.getenv("DIR_TRABALHO", "/data/mt3")
