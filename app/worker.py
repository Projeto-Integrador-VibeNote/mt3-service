"""
Worker do MT3 (YourMT3+ no Modal). Consome a fila de jobs (lista Redis, JSON)
publicada pelo Go -- mesmo padrao do transcription-service/app/worker.py.

Formato de cada job (RPUSH pelo Go em FILA_JOBS_MT3):
{
  "job_id": "uuid",
  "audio_bucket": "notefy-audio",
  "audio_key": "uuid/original.mp3"
}

Diferente do fluxo padrao, o job MT3 NAO passa pelo separator: o YourMT3+ e
multi-instrumento e transcreve a mistura inteira, entao recebe o audio
original e devolve UM MIDI com todos os instrumentos (stem "multi").
"""
import logging
import os
import shutil
from datetime import datetime, timezone

import redis
import soundfile

from app.config import (
    DIR_TRABALHO,
    FILA_JOBS_MT3,
    MINIO_BUCKET,
    MT3_MAX_DURACAO_SEGUNDOS,
    MT3_MAX_JOBS_POR_DIA,
    REDIS_URL,
)
from app.events import publicar_concluido, publicar_falha
from app.modal_client import transcrever_via_modal
from app.storage import baixar_objeto, enviar_objeto

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("mt3.worker")

STEM_MT3 = "multi"

# timeout do BLPOP individual -- mesmo motivo do transcription-service: um
# BLPOP sem timeout deixa o socket ocioso e o Docker Desktop o derruba.
TIMEOUT_BLPOP_SEGUNDOS = 5


class LimiteExcedido(RuntimeError):
    """Job recusado por uma guarda de custo (duracao ou teto diario)."""


def duracao_segundos(caminho: str) -> float | None:
    """Duracao do audio, ou None se o libsndfile nao conseguir ler (o Modal
    tem uma segunda checagem, com o torchaudio)."""
    try:
        return soundfile.info(caminho).duration
    except Exception:
        return None


def reservar_vaga_do_dia(conexao: "redis.Redis") -> None:
    """Conta o job no teto diario. Levanta LimiteExcedido se passou do teto."""
    if MT3_MAX_JOBS_POR_DIA <= 0:
        return
    chave = f"mt3:jobs:{datetime.now(timezone.utc):%Y-%m-%d}"
    total = conexao.incr(chave)
    conexao.expire(chave, 3 * 24 * 3600)
    if total > MT3_MAX_JOBS_POR_DIA:
        raise LimiteExcedido(
            f"limite diario do modelo MT3 (beta) atingido: {MT3_MAX_JOBS_POR_DIA} transcricoes por dia"
        )


def processar_mt3(conexao: "redis.Redis", job_id: str, audio_bucket: str, audio_key: str) -> None:
    dir_job = os.path.join(DIR_TRABALHO, job_id)
    try:
        extensao = os.path.splitext(audio_key)[1] or ".wav"
        caminho_audio = baixar_objeto(audio_bucket, audio_key, os.path.join(dir_job, f"entrada{extensao}"))

        # Guardas ANTES de acordar a GPU: so o que passa daqui gasta credito.
        duracao = duracao_segundos(caminho_audio)
        if duracao is not None and duracao > MT3_MAX_DURACAO_SEGUNDOS:
            raise LimiteExcedido(
                f"audio de {duracao:.0f}s excede o limite de {MT3_MAX_DURACAO_SEGUNDOS}s do modelo MT3 (beta)"
            )
        reservar_vaga_do_dia(conexao)

        resultado = transcrever_via_modal(caminho_audio)
        logger.info(
            f"[{job_id}] Modal: audio={resultado.get('duracao_audio_s')}s "
            f"total={resultado.get('tempo_total_s')}s etapas={resultado.get('tempos_s')} "
            f"hardware={resultado.get('hardware')} precisao={resultado.get('precisao')}"
        )

        caminho_midi = os.path.join(dir_job, "saida.mid")
        with open(caminho_midi, "wb") as f:
            f.write(resultado["midi"])

        midi_key = f"{job_id}/midi/{STEM_MT3}.mid"
        enviar_objeto(MINIO_BUCKET, midi_key, caminho_midi)

        # O MT3 nao calcula BPM/tonalidade nem passa pelo filtro de validacao
        # do transcriber padrao: os dois campos vao vazios (sao opcionais no Go).
        publicar_concluido(
            job_id,
            midis=[{"stem": STEM_MT3, "bucket": MINIO_BUCKET, "key": midi_key}],
            metadados_musicais={},
            resumo_validacao={},
        )
        logger.info(f"[{job_id}] Transcrição MT3 concluída — {midi_key}")

    except Exception as exc:
        logger.exception(f"[{job_id}] Falha na transcrição MT3")
        publicar_falha(job_id, str(exc) or exc.__class__.__name__)
        raise
    finally:
        shutil.rmtree(dir_job, ignore_errors=True)


def main() -> None:
    import json

    # socket_timeout > timeout do BLPOP: se o socket morrer em silencio (Docker
    # Desktop derruba conexoes ociosas), o redis-py levanta TimeoutError em vez
    # de esperar para sempre, e o loop abaixo reconecta.
    conexao = redis.from_url(
        REDIS_URL,
        decode_responses=True,
        socket_timeout=TIMEOUT_BLPOP_SEGUNDOS + 10,
        socket_connect_timeout=10,
        health_check_interval=30,
    )
    logger.info(f"Aguardando jobs em '{FILA_JOBS_MT3}'...")

    while True:
        try:
            resultado = conexao.blpop(FILA_JOBS_MT3, timeout=TIMEOUT_BLPOP_SEGUNDOS)
        except redis.exceptions.TimeoutError:
            continue
        except redis.exceptions.ConnectionError as exc:
            logger.warning(f"Conexão com o Redis caiu, tentando de novo: {exc}")
            continue

        if resultado is None:
            continue

        _, mensagem_bruta = resultado
        try:
            job = json.loads(mensagem_bruta)
            job_id, bucket, key = job["job_id"], job["audio_bucket"], job["audio_key"]
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.error(f"Mensagem inválida na fila, ignorando: {mensagem_bruta}")
            continue

        try:
            processar_mt3(conexao, job_id, bucket, key)
        except Exception:
            # processar_mt3 ja publicou o evento de falha; aqui so evitamos
            # que o worker morra e pare de consumir a fila.
            logger.error(f"[{job_id}] Job falhou, worker continua rodando")


if __name__ == "__main__":
    main()
