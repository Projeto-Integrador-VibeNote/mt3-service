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

    def incrby(self, chave, quantidade=1):
        self.contagens[chave] = self.contagens.get(chave, 0) + quantidade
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
    reg = {"modal": 0, "concluidos": [], "falhas": [], "enviados": [], "removidos": []}

    monkeypatch.setattr(worker, "DIR_TRABALHO", str(tmp_path))
    monkeypatch.setattr(worker, "baixar_objeto", _baixar_falso)
    monkeypatch.setattr(worker, "duracao_segundos", lambda _: 30.0)

    def modal(_caminho):
        reg["modal"] += 1
        return {"midi": b"MThd-fake", "duracao_audio_s": 30.0, "tempo_total_s": 5.0, "tempos_s": {}, "hardware": "cpu", "precisao": "32"}

    monkeypatch.setattr(worker, "transcrever_via_modal", modal)
    monkeypatch.setattr(worker, "enviar_objeto", lambda bucket, key, caminho: reg["enviados"].append((bucket, key)))
    monkeypatch.setattr(worker, "remover_prefixo", lambda bucket, prefixo: reg["removidos"].append(prefixo))
    monkeypatch.setattr(worker, "publicar_concluido", lambda job_id, **kw: reg["concluidos"].append((job_id, kw)))
    monkeypatch.setattr(worker, "publicar_falha", lambda job_id, erro: reg["falhas"].append((job_id, erro)))
    monkeypatch.setattr(worker, "metadados_musicais", lambda job_id, locais: {"bpm": 120.0})
    monkeypatch.setattr(worker, "MT3_MAX_DURACAO_SEGUNDOS", 360)
    monkeypatch.setattr(worker, "MT3_MAX_JOBS_POR_DIA", 2)
    return reg


def test_job_ok_sobe_o_midi_e_publica_concluido(ambiente):
    worker.processar_mt3(RedisFalso(), "job1", [("multi", "bucket", "job1/original.mp3")])

    assert ambiente["modal"] == 1
    assert ambiente["enviados"] == [(worker.MINIO_BUCKET, "job1/midi/multi.mid")]
    ((job_id, kw),) = ambiente["concluidos"]
    assert job_id == "job1"
    assert kw["midis"] == [{"stem": "multi", "bucket": worker.MINIO_BUCKET, "key": "job1/midi/multi.mid"}]
    assert kw["metadados_musicais"] == {"bpm": 120.0}
    assert ambiente["falhas"] == []


def test_audio_longo_e_recusado_antes_de_chamar_o_modal(ambiente, monkeypatch):
    monkeypatch.setattr(worker, "duracao_segundos", lambda _: 361.0)

    with pytest.raises(worker.LimiteExcedido):
        worker.processar_mt3(RedisFalso(), "job2", [("multi", "bucket", "job2/original.wav")])

    assert ambiente["modal"] == 0, "nao pode gastar o Modal com audio acima do limite"
    assert ambiente["falhas"] and "excede" in ambiente["falhas"][0][1]


def test_teto_diario_recusa_antes_de_chamar_o_modal(ambiente):
    redis = RedisFalso()
    worker.processar_mt3(redis, "a", [("multi", "b", "a/original.wav")])
    worker.processar_mt3(redis, "b", [("multi", "b", "b/original.wav")])

    with pytest.raises(worker.LimiteExcedido):
        worker.processar_mt3(redis, "c", [("multi", "b", "c/original.wav")])

    assert ambiente["modal"] == 2
    assert "limite diario" in ambiente["falhas"][0][1]


def test_erro_do_modal_vira_evento_de_falha(ambiente, monkeypatch):
    def quebra(_):
        raise RuntimeError("modal fora do ar")

    monkeypatch.setattr(worker, "transcrever_via_modal", quebra)

    with pytest.raises(RuntimeError):
        worker.processar_mt3(RedisFalso(), "job4", [("multi", "bucket", "job4/original.wav")])

    assert ambiente["falhas"] == [("job4", "modal fora do ar")]
    assert ambiente["concluidos"] == []


def test_teto_diario_zero_desliga_a_guarda(ambiente, monkeypatch):
    monkeypatch.setattr(worker, "MT3_MAX_JOBS_POR_DIA", 0)
    redis = RedisFalso()

    for i in range(5):
        worker.processar_mt3(redis, f"j{i}", [("multi", "b", f"j{i}/original.wav")])

    assert ambiente["modal"] == 5


def test_entradas_do_job_mistura_inteira_e_stems():
    mistura, separado = worker.entradas_do_job({"job_id": "x", "audio_bucket": "b", "audio_key": "x/original.mp3"})
    assert mistura == [("multi", "b", "x/original.mp3")] and separado is False

    stems, separado = worker.entradas_do_job(
        {"job_id": "x", "preset": "voz_piano", "stems": {"Vocals": {"bucket": "b", "key": "x/stems/v.wav"}, "Piano": {"bucket": "b", "key": "x/stems/p.wav"}}}
    )
    assert stems == [("Vocals", "b", "x/stems/v.wav"), ("Piano", "b", "x/stems/p.wav")] and separado is True


def test_stems_viram_um_midi_por_stem_e_os_stems_sao_removidos(ambiente):
    entradas = [("Vocals", "b", "j/stems/vocals.wav"), ("Piano", "b", "j/stems/piano.wav")]
    worker.processar_mt3(RedisFalso(), "j", entradas, veio_da_separacao=True)

    assert ambiente["modal"] == 2, "uma chamada ao Modal por stem"
    ((_, kw),) = ambiente["concluidos"]
    assert [(m["stem"], m["key"]) for m in kw["midis"]] == [("Vocals", "j/midi/vocals.mid"), ("Piano", "j/midi/piano.mid")]
    assert ambiente["removidos"] == ["j/stems/"]


def test_mistura_inteira_nao_remove_nada_do_minio(ambiente):
    worker.processar_mt3(RedisFalso(), "j", [("multi", "b", "j/original.mp3")])

    assert ambiente["removidos"] == []


def test_stem_acima_do_limite_derruba_o_job_antes_de_qualquer_chamada(ambiente, monkeypatch):
    duracoes = iter([30.0, 400.0])
    monkeypatch.setattr(worker, "duracao_segundos", lambda _: next(duracoes))
    entradas = [("Vocals", "b", "j/stems/v.wav"), ("Piano", "b", "j/stems/p.wav")]

    with pytest.raises(worker.LimiteExcedido):
        worker.processar_mt3(RedisFalso(), "j", entradas, veio_da_separacao=True)

    assert ambiente["modal"] == 0
    assert ambiente["removidos"] == [], "em falha os stems ficam, para nao perder o trabalho da separacao"


def test_teto_diario_conta_um_por_stem(ambiente):
    entradas = [("Vocals", "b", "j/stems/v.wav"), ("Piano", "b", "j/stems/p.wav"), ("Guitar", "b", "j/stems/g.wav")]

    with pytest.raises(worker.LimiteExcedido):  # teto do fixture = 2, o job pede 3
        worker.processar_mt3(RedisFalso(), "j", entradas, veio_da_separacao=True)

    assert ambiente["modal"] == 0


def test_falha_na_limpeza_nao_vira_falha_do_job(ambiente, monkeypatch):
    def quebra(*_):
        raise RuntimeError("minio fora do ar")

    monkeypatch.setattr(worker, "remover_prefixo", quebra)

    worker.processar_mt3(RedisFalso(), "job5", [("Piano", "b", "job5/stems/piano.wav")], True)

    assert len(ambiente["concluidos"]) == 1
    assert ambiente["falhas"] == []
