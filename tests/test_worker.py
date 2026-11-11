"""
Testes do worker do MT3 sem Redis, MinIO nem Modal: tudo que toca rede e
substituido por fakes. Rodar de dentro de mt3-service:  python -m pytest tests
"""
import os

import pytest

os.environ.setdefault("MINIO_ENDPOINT", "localhost:9000")  # o cliente MinIO nao conecta no import

from app import worker  # noqa: E402


class RedisFalso:
    def __init__(self):
        self.contagens = {}

    def incr(self, chave):
        self.contagens[chave] = self.contagens.get(chave, 0) + 1
        return self.contagens[chave]

    def expire(self, *_):
        pass


def _baixar_falso(_bucket, _key, destino):
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with open(destino, "wb") as f:
        f.write(b"x")
    return destino


@pytest.fixture
def ambiente(monkeypatch, tmp_path):
    """Troca rede/Modal por fakes e devolve os registros do que foi chamado."""
    reg = {"modal": 0, "concluidos": [], "falhas": [], "enviados": []}

    monkeypatch.setattr(worker, "DIR_TRABALHO", str(tmp_path))
    monkeypatch.setattr(worker, "baixar_objeto", _baixar_falso)
    monkeypatch.setattr(worker, "duracao_segundos", lambda _: 30.0)

    def modal(_caminho):
        reg["modal"] += 1
        return {"midi": b"MThd-fake", "duracao_audio_s": 30.0, "tempo_total_s": 5.0, "tempos_s": {}, "hardware": "cpu", "precisao": "32"}

    monkeypatch.setattr(worker, "transcrever_via_modal", modal)
    monkeypatch.setattr(worker, "enviar_objeto", lambda bucket, key, caminho: reg["enviados"].append((bucket, key)))
    monkeypatch.setattr(worker, "publicar_concluido", lambda job_id, **kw: reg["concluidos"].append((job_id, kw)))
    monkeypatch.setattr(worker, "publicar_falha", lambda job_id, erro: reg["falhas"].append((job_id, erro)))
    monkeypatch.setattr(worker, "MT3_MAX_DURACAO_SEGUNDOS", 360)
    monkeypatch.setattr(worker, "MT3_MAX_JOBS_POR_DIA", 2)
    return reg


def test_job_ok_sobe_o_midi_e_publica_concluido(ambiente):
    worker.processar_mt3(RedisFalso(), "job1", "bucket", "job1/original.mp3")

    assert ambiente["modal"] == 1
    assert ambiente["enviados"] == [(worker.MINIO_BUCKET, "job1/midi/multi.mid")]
    ((job_id, kw),) = ambiente["concluidos"]
    assert job_id == "job1"
    assert kw["midis"] == [{"stem": "multi", "bucket": worker.MINIO_BUCKET, "key": "job1/midi/multi.mid"}]
    assert ambiente["falhas"] == []


def test_audio_longo_e_recusado_antes_de_chamar_o_modal(ambiente, monkeypatch):
    monkeypatch.setattr(worker, "duracao_segundos", lambda _: 361.0)

    with pytest.raises(worker.LimiteExcedido):
        worker.processar_mt3(RedisFalso(), "job2", "bucket", "job2/original.wav")

    assert ambiente["modal"] == 0, "nao pode gastar o Modal com audio acima do limite"
    assert ambiente["falhas"] and "excede" in ambiente["falhas"][0][1]


def test_teto_diario_recusa_antes_de_chamar_o_modal(ambiente):
    redis = RedisFalso()
    worker.processar_mt3(redis, "a", "b", "a/original.wav")
    worker.processar_mt3(redis, "b", "b", "b/original.wav")

    with pytest.raises(worker.LimiteExcedido):
        worker.processar_mt3(redis, "c", "b", "c/original.wav")

    assert ambiente["modal"] == 2
    assert "limite diario" in ambiente["falhas"][0][1]


def test_erro_do_modal_vira_evento_de_falha(ambiente, monkeypatch):
    def quebra(_):
        raise RuntimeError("modal fora do ar")

    monkeypatch.setattr(worker, "transcrever_via_modal", quebra)

    with pytest.raises(RuntimeError):
        worker.processar_mt3(RedisFalso(), "job4", "bucket", "job4/original.wav")

    assert ambiente["falhas"] == [("job4", "modal fora do ar")]
    assert ambiente["concluidos"] == []


def test_teto_diario_zero_desliga_a_guarda(ambiente, monkeypatch):
    monkeypatch.setattr(worker, "MT3_MAX_JOBS_POR_DIA", 0)
    redis = RedisFalso()

    for i in range(5):
        worker.processar_mt3(redis, f"j{i}", "b", f"j{i}/original.wav")

    assert ambiente["modal"] == 5
