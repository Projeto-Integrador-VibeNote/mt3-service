"""Estimativa de BPM/tom com audio sintetico. Rodar:  python -m pytest tests"""
import numpy as np
import soundfile

from app import worker


def _acorde(caminho, sr=22050, segundos=8):
    t = np.arange(sr * segundos) / sr
    y = sum(np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.00)) / 4  # do maior
    y *= np.where((t % 0.5) < 0.1, 1.0, 0.3)  # pulso a 120 BPM
    soundfile.write(caminho, y, sr)


def test_estima_bpm_e_tom_no_formato_do_evento(tmp_path):
    caminho = str(tmp_path / "piano.flac")
    _acorde(caminho)

    meta = worker.metadados_musicais("j", [("Piano", caminho)])

    assert meta["bpm"] > 0
    assert meta["tonalidade"]["nota"] == "C"
    assert meta["tonalidade"]["modo"] == "maior"


def test_audio_ilegivel_nao_derruba_o_job(tmp_path):
    assert worker.metadados_musicais("j", [("Piano", str(tmp_path / "nao-existe.flac"))]) == {}
