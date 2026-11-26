"""
BPM e tonalidade do audio, para o tier premium devolver os mesmos metadados do
transcriber padrao. Copia das funcoes de transcription-service
(app/utils/features.py): os servicos nao se conhecem nem importam um do outro.
"""

import numpy as np
import librosa


# Perfis de Krumhansl-Kessler -- pesos empiricos de o quanto cada grau
# da escala "soa como tonica" para ouvintes humanos, um por modo
# (maior/menor). Sao a base classica do algoritmo de deteccao de
# tonalidade por correlacao com o vetor de chroma do audio.
PERFIL_MAIOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PERFIL_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def detectar_bpm(y: np.ndarray, sr: int) -> float:
    """
    Detecta o andamento (tempo/BPM) da musica.
    """
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    # em versoes recentes do librosa, tempo pode vir como array de 1 elemento
    if hasattr(tempo, "__len__"):
        tempo = tempo[0]
    return float(tempo)


def detectar_tonalidade(y: np.ndarray, sr: int) -> dict:
    """
    Detecta a tonalidade (nota + modo maior/menor) usando o algoritmo
    classico de Krumhansl-Schmuckler: extrai o vetor de chroma (energia
    por classe de nota, agregada ao longo do tempo) e correlaciona com
    os 24 perfis possiveis (12 notas x 2 modos), retornando o de maior
    correlacao.
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    perfil_audio = np.mean(chroma, axis=1)  # energia media por classe de nota

    melhor_correlacao = -np.inf
    melhor_nota = None
    melhor_modo = None

    for deslocamento in range(12):
        perfil_maior_rotacionado = np.roll(PERFIL_MAIOR, deslocamento)
        perfil_menor_rotacionado = np.roll(PERFIL_MENOR, deslocamento)

        corr_maior = np.corrcoef(perfil_audio, perfil_maior_rotacionado)[0, 1]
        corr_menor = np.corrcoef(perfil_audio, perfil_menor_rotacionado)[0, 1]

        if corr_maior > melhor_correlacao:
            melhor_correlacao = corr_maior
            melhor_nota = NOTAS[deslocamento]
            melhor_modo = "maior"

        if corr_menor > melhor_correlacao:
            melhor_correlacao = corr_menor
            melhor_nota = NOTAS[deslocamento]
            melhor_modo = "menor"

    return {
        "tonalidade": f"{melhor_nota} {melhor_modo}",
        "nota": melhor_nota,
        "modo": melhor_modo,
        "confianca": round(float(melhor_correlacao), 3),
    }


def estimar_metadados(caminho_audio: str) -> dict:
    """{"bpm": float, "tonalidade": {...}}, no formato do evento do transcriber."""
    y, sr = librosa.load(caminho_audio, sr=None, mono=True)
    return {"bpm": detectar_bpm(y, sr), "tonalidade": detectar_tonalidade(y, sr)}
