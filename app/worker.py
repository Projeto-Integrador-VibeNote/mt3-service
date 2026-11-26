"""
Worker do MT3 (YourMT3+ no Modal). Consome a fila de jobs (lista Redis, JSON)
publicada pelo Go -- mesmo padrao do transcription-service/app/worker.py.

Dois formatos de job (RPUSH pelo Go em FILA_JOBS_MT3):

1) Mistura inteira (usuario NAO pediu para separar) -- vem do upload:
{ "job_id": "uuid", "audio_bucket": "notefy-audio", "audio_key": "uuid/original.mp3" }
   O YourMT3+ e multi-instrumento, entao transcreve o audio original e devolve
   UM MIDI com todos os instrumentos (stem "multi").

2) Stems separados (usuario pediu para separar e escolheu o preset) -- vem do
   orquestrador depois do separator, igual ao job do transcriber padrao:
{ "job_id": "uuid", "preset": "voz_piano",
  "stems": {"Vocals": {"bucket": "...", "key": "..."}, "Piano": {...}} }
   Cada stem e transcrito separadamente (uma chamada ao Modal por stem) e vira
   um MIDI proprio, sem somar -- como no fluxo padrao.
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
from app.storage import baixar_objeto, enviar_objeto, remover_prefixo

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


def metadados_musicais(job_id: str, locais: list) -> dict:
    """BPM e tom estimados de um stem (a voz, se houver, como no transcriber
    padrao). E informativo: se falhar, o job segue sem os metadados."""
    nome, caminho = next((item for item in locais if item[0] == "Vocals"), locais[0])
    try:
        # import tardio: o librosa e pesado e so e preciso aqui
        from app.features import estimar_metadados

        return estimar_metadados(caminho)
    except Exception:
        logger.exception(f"[{job_id}] Nao foi possivel estimar BPM/tonalidade ({nome})")
        return {}


def reservar_vagas_do_dia(conexao: "redis.Redis", quantidade: int = 1) -> None:
    """Conta `quantidade` chamadas ao Modal no teto diario. Levanta
    LimiteExcedido se passou do teto (as vagas ja contadas nao sao devolvidas:
    e um teto de seguranca, nao uma cota exata)."""
    if MT3_MAX_JOBS_POR_DIA <= 0:
        return
    chave = f"mt3:jobs:{datetime.now(timezone.utc):%Y-%m-%d}"
    total = conexao.incrby(chave, quantidade)
    conexao.expire(chave, 3 * 24 * 3600)
    if total > MT3_MAX_JOBS_POR_DIA:
        raise LimiteExcedido(
            f"limite diario do modelo MT3 (beta) atingido: {MT3_MAX_JOBS_POR_DIA} transcricoes por dia"
        )


def entradas_do_job(job: dict) -> tuple[list[tuple[str, str, str]], bool]:
    """
    Devolve ([(nome_do_stem, bucket, key), ...], veio_da_separacao).

    Dois formatos de job (ver o docstring do modulo):
      - mistura inteira: {"audio_bucket", "audio_key"} -> uma entrada "multi";
      - stems da separacao: {"stems": {"Piano": {"bucket", "key"}, ...}} -> uma
        entrada por stem, no vocabulario do separator.
    """
    if job.get("stems"):
        return [(nome, ref["bucket"], ref["key"]) for nome, ref in job["stems"].items()], True
    return [(STEM_MT3, job["audio_bucket"], job["audio_key"])], False


def processar_mt3(conexao: "redis.Redis", job_id: str, entradas: list, veio_da_separacao: bool = False) -> None:
    """Transcreve cada entrada no Modal (uma chamada por stem) e publica o
    resultado: um MIDI por entrada, em {job_id}/midi/{stem}.mid."""
    dir_job = os.path.join(DIR_TRABALHO, job_id)
    try:
        # 1. Baixa tudo e aplica as guardas ANTES de acordar o Modal: so o que
        # passa daqui gasta credito, e um stem acima do limite derruba o job
        # inteiro sem ter transcrito os outros.
        locais = []
        for nome, bucket, key in entradas:
            extensao = os.path.splitext(key)[1] or ".wav"
            caminho = baixar_objeto(bucket, key, os.path.join(dir_job, f"{nome.lower()}{extensao}"))
            duracao = duracao_segundos(caminho)
            if duracao is not None and duracao > MT3_MAX_DURACAO_SEGUNDOS:
                raise LimiteExcedido(
                    f"audio de {duracao:.0f}s excede o limite de {MT3_MAX_DURACAO_SEGUNDOS}s do modelo MT3 (beta)"
                )
            locais.append((nome, caminho))
        reservar_vagas_do_dia(conexao, len(locais))

        # 2. Uma chamada ao Modal por entrada, sequencial (max_containers=1).
        midis = []
        for nome, caminho in locais:
            resultado = transcrever_via_modal(caminho)
            logger.info(
                f"[{job_id}] Modal ({nome}): audio={resultado.get('duracao_audio_s')}s "
                f"total={resultado.get('tempo_total_s')}s etapas={resultado.get('tempos_s')} "
                f"hardware={resultado.get('hardware')} precisao={resultado.get('precisao')}"
            )

            caminho_midi = os.path.join(dir_job, f"{nome.lower()}.mid")
            with open(caminho_midi, "wb") as f:
                f.write(resultado["midi"])
            midi_key = f"{job_id}/midi/{nome.lower()}.mid"
            enviar_objeto(MINIO_BUCKET, midi_key, caminho_midi)
            midis.append({"stem": nome, "bucket": MINIO_BUCKET, "key": midi_key})

        # O MT3 nao passa pelo filtro de validacao do transcriber padrao: o
        # resumo vai vazio (e opcional no Go).
        publicar_concluido(
            job_id, midis=midis, metadados_musicais=metadados_musicais(job_id, locais), resumo_validacao={},
        )
        logger.info(f"[{job_id}] Transcrição MT3 concluída — " + ", ".join(m["key"] for m in midis))

    except Exception as exc:
        logger.exception(f"[{job_id}] Falha na transcrição MT3")
        publicar_falha(job_id, str(exc) or exc.__class__.__name__)
        raise
    finally:
        shutil.rmtree(dir_job, ignore_errors=True)

    # 3. Os stems intermediarios so saem depois do MIDI e do evento estarem
    # publicados (mesma regra do transcriber padrao). Fora do try: uma falha na
    # limpeza nao pode transformar sucesso em falha.
    if veio_da_separacao:
        try:
            remover_prefixo(MINIO_BUCKET, f"{job_id}/stems/")
        except Exception:
            logger.exception(f"[{job_id}] Falha ao remover stems intermediários")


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
            job_id = job["job_id"]
            entradas, veio_da_separacao = entradas_do_job(job)
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.error(f"Mensagem inválida na fila, ignorando: {mensagem_bruta}")
            continue

        try:
            processar_mt3(conexao, job_id, entradas, veio_da_separacao)
        except Exception:
            # processar_mt3 ja publicou o evento de falha; aqui so evitamos
            # que o worker morra e pare de consumir a fila.
            logger.error(f"[{job_id}] Job falhou, worker continua rodando")


if __name__ == "__main__":
    main()
