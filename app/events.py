"""
Publicacao de eventos de resultado na fila que o Go (orquestrador) consome.

Mesmo principio do transcription-service/app/events.py: este servico so
publica o PROPRIO resultado; quem decide o proximo passo e o Go. Como o MT3
substitui a etapa de transcricao inteira, usa os mesmos tipos de evento do
transcriber padrao.
"""
import json
from datetime import datetime, timezone

import redis

from app.config import FILA_EVENTOS, REDIS_URL

SERVICO = "mt3-transcriber"

_redis_client = redis.from_url(REDIS_URL, decode_responses=True)


def publicar_evento(tipo: str, job_id: str, payload: dict) -> None:
    evento = {
        "tipo": tipo,
        "job_id": job_id,
        "servico": SERVICO,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }
    _redis_client.rpush(FILA_EVENTOS, json.dumps(evento))


def publicar_concluido(job_id: str, midis: list, metadados_musicais: dict, resumo_validacao: dict) -> None:
    publicar_evento(
        "transcricao.concluida",
        job_id,
        {
            "midis": midis,
            "metadados_musicais": metadados_musicais,
            "resumo_validacao": resumo_validacao,
        },
    )


def publicar_falha(job_id: str, erro: str) -> None:
    publicar_evento("transcricao.falhou", job_id, {"erro": erro})
