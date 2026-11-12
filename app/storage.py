"""Cliente MinIO do worker do MT3 -- mesmo padrao do transcription-service."""
import os

from minio import Minio

from app.config import MINIO_ACCESS_KEY, MINIO_ENDPOINT, MINIO_SECRET_KEY, MINIO_USE_SSL

_client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=MINIO_USE_SSL,
)


def baixar_objeto(bucket: str, key: str, destino_local: str) -> str:
    os.makedirs(os.path.dirname(destino_local), exist_ok=True)
    _client.fget_object(bucket, key, destino_local)
    return destino_local


def remover_prefixo(bucket: str, prefixo: str) -> None:
    """Remove todos os objetos sob um prefixo (ex: '{job_id}/stems/')."""
    for objeto in _client.list_objects(bucket, prefix=prefixo, recursive=True):
        _client.remove_object(bucket, objeto.object_name)


def enviar_objeto(bucket: str, key: str, caminho_local: str, content_type: str = "audio/midi") -> None:
    _client.fput_object(bucket, key, caminho_local, content_type=content_type)
