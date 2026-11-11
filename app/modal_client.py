"""
Chamada ao YourMT3+ hospedado no Modal.

Usa o cliente Python do Modal (autenticado por MODAL_TOKEN_ID/SECRET), e NAO
um endpoint HTTP publico: nao ha URL na internet que alguem possa martelar
para gastar o credito, e a chamada nao sofre o limite de ~150 s dos endpoints
web (a transcricao + cold start da GPU pode passar disso).
"""
import logging
import os

import modal

from app.config import MODAL_APP_NAME, MODAL_CLASS_NAME

logger = logging.getLogger("mt3.modal")

_instancia = None


def _obter():
    global _instancia
    if _instancia is None:
        classe = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
        _instancia = classe()
    return _instancia


def transcrever_via_modal(caminho_audio: str) -> dict:
    """
    Envia o audio ao Modal e devolve o dict da funcao remota:
    {"midi": bytes, "duracao_audio_s", "tempo_total_s", "tempos_s", "gpu", "precisao"}.

    Bloqueia ate terminar (cold start + inferencia). Levanta qualquer excecao
    do lado remoto -- o worker a converte em evento de falha.
    """
    with open(caminho_audio, "rb") as f:
        conteudo = f.read()
    extensao = os.path.splitext(caminho_audio)[1] or ".wav"
    logger.info(f"Enviando {len(conteudo) / 1e6:.1f} MB ao Modal ({MODAL_APP_NAME}/{MODAL_CLASS_NAME})")
    return _obter().transcrever.remote(conteudo, extensao)
