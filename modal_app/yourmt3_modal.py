"""
YourMT3+ no Modal.com -- transcricao multi-instrumento audio -> MIDI.

Deploy (uma unica vez, e a cada mudanca neste arquivo):
    modal deploy modal_app/yourmt3_modal.py

Teste isolado (gasta GPU -- poucos centavos):
    modal run modal_app/yourmt3_modal.py --audio caminho/para/musica.mp3

O que roda aqui e o codigo do notebook oficial "YourMT3+ Demo 2024"
(github.com/mimbres/YourMT3), sem o Colab/Gradio: o codigo-fonte e o
checkpoint saem do bucket S3 publico do projeto, no BUILD da imagem -- nada
e baixado em tempo de execucao, entao o cold start so paga carregar o
modelo na GPU.

CUSTO (credito do Modal e limitado -- ver README.md):
  - scale-to-zero: sem requisicao, sem container, sem cobranca.
  - scaledown_window curto: depois de uma transcricao o container so fica
    de pe por SCALEDOWN_SEGUNDOS (cobrado) esperando outra.
  - max_containers=1: nunca escala para varias GPUs ao mesmo tempo.
  - timeout: teto de segundos por chamada (limita o pior caso por job).
  - limite de duracao do audio (MAX_DURACAO_SEGUNDOS), checado ANTES de
    carregar o modelo.
  - NAO ha endpoint web: so quem tem o token do Modal consegue chamar, entao
    ninguem de fora consegue gastar o credito.
"""
import os

import modal

APP_NAME = "yourmt3-plus"

# --- Knobs de custo/desempenho (sobrescreva com env vars no `modal deploy`) ---
# Hardware: o Modal recusa QUALQUER GPU ("T4", "L4", "ANY"...) em workspace sem
# cartao cadastrado ("Please add a payment method to use ... GPU functions").
# Enquanto nao houver cartao, o padrao e CPU: roda, mas bem mais devagar que
# GPU (veja o README para os tempos medidos). Com cartao (o credito gratis e
# gasto primeiro; defina um limite de gasto no painel do Modal):
#   MT3_GPU=T4 MT3_PRECISION=16 modal deploy modal_app/yourmt3_modal.py
# T4 ~US$0,59/h, sem bf16 nativo (por isso "16"); L4 ~US$0,80/h aceita
# "bf16-mixed", que e a precisao original do notebook.
GPU = os.environ.get("MT3_GPU", "cpu")
USA_GPU = GPU.lower() not in ("", "none", "cpu")
PRECISAO = os.environ.get("MT3_PRECISION", "16" if USA_GPU else "32")
SCALEDOWN_SEGUNDOS = int(os.environ.get("MT3_SCALEDOWN", "30"))
TIMEOUT_SEGUNDOS = int(os.environ.get("MT3_TIMEOUT", "600" if USA_GPU else "900"))
MAX_DURACAO_SEGUNDOS = int(os.environ.get("MT3_MAX_DURACAO", "360"))

# Modelo escolhido: "YPTF.MoE+Multi (noPS)" -- o padrao do notebook, e o que o
# aviso do proprio notebook recomenda para audio fora do dataset (os modelos
# com pitch-shift erram semitons).
CHECKPOINT_EXP = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
CHECKPOINT_ARQ = "last.ckpt"
PROJETO = "2024"
ARGS_MODELO = [
    f"{CHECKPOINT_EXP}@{CHECKPOINT_ARQ}",
    "-p", PROJETO,
    "-tk", "mc13_full_plus_256", "-dec", "multi-t5",
    "-nl", "26", "-enc", "perceiver-tf", "-sqr", "1", "-ff", "moe",
    "-wf", "4", "-nmoe", "8", "-kmoe", "2", "-act", "silu", "-epe", "rope",
    "-rp", "1", "-ac", "spec", "-hop", "300", "-atc", "1",
]

S3 = "s3://amt-deploy-public/amt"
RAIZ = "/root/amt"  # RAIZ/src = codigo; RAIZ/logs = checkpoints (layout que o codigo espera)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "sox", "libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "numpy<2",
        "transformers==4.45.1",
        "lightning>=2.2.1,<2.6",
        "mirdata",
        "mido",
        "librosa",
        "einops",
        "wandb",
        "deprecated",
        "smart-open",
        "matplotlib",
        "awscli",
        "git+https://github.com/craffel/mir_eval.git",
        "git+https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup.git",
    )
    # Codigo-fonte (pequeno) + UM checkpoint (~560 MB) -- o bucket tem outros
    # 2 GB de checkpoints que nao usamos.
    .run_commands(
        f"aws s3 sync {S3}/src {RAIZ}/src --no-sign-request --only-show-errors "
        "--exclude '*.DS_Store' --exclude '.pytest_cache/*' --exclude 'extras/*'",
        f"aws s3 cp {S3}/logs/{PROJETO}/{CHECKPOINT_EXP}/checkpoints/{CHECKPOINT_ARQ} "
        f"{RAIZ}/logs/{PROJETO}/{CHECKPOINT_EXP}/checkpoints/{CHECKPOINT_ARQ} "
        "--no-sign-request --only-show-errors",
    )
    .env({"WANDB_MODE": "disabled", "WANDB_SILENT": "true", "PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME, image=image)


class AudioLongoDemais(ValueError):
    """Audio acima de MAX_DURACAO_SEGUNDOS: recusado antes de gastar GPU."""


@app.cls(
    gpu=GPU if USA_GPU else None,
    cpu=None if USA_GPU else 4.0,
    memory=None if USA_GPU else 8192,
    timeout=TIMEOUT_SEGUNDOS,
    scaledown_window=SCALEDOWN_SEGUNDOS,
    max_containers=1,
    retries=0,  # uma falha nao deve se repetir sozinha gastando credito em dobro
)
class YourMT3:
    @modal.enter()
    def carregar_modelo(self):
        import argparse
        import sys
        import time

        t0 = time.time()
        os.chdir(f"{RAIZ}/src")  # o codigo usa caminhos relativos (../logs)
        sys.path.insert(0, f"{RAIZ}/src")

        import torch

        from config.vocabulary import drum_vocab_presets  # noqa: F401  (valida o import do pacote)
        from model.init_train import initialize_trainer, update_config
        from model.ymt3 import YourMT3 as ModeloYourMT3
        from utils.task_manager import TaskManager
        from utils.utils import str2bool

        parser = _montar_parser(str2bool)
        args = parser.parse_args(ARGS_MODELO + ["-pr", PRECISAO])
        if torch.__version__ >= "1.13":
            torch.set_float32_matmul_precision("high")
        args.epochs = None

        _, _, dir_info, shared_cfg = initialize_trainer(args, stage="test")
        shared_cfg, audio_cfg, model_cfg = update_config(args, shared_cfg, stage="test")
        tm = TaskManager(
            task_name=args.task,
            max_shift_steps=int(shared_cfg["TOKENIZER"]["max_shift_steps"]),
            debug_mode=args.debug_mode,
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        modelo = ModeloYourMT3(
            audio_cfg=audio_cfg,
            model_cfg=model_cfg,
            shared_cfg=shared_cfg,
            optimizer=None,
            task_manager=tm,
            eval_subtask_key=args.eval_subtask_key,
            # so para o modelo criar midi_output_inverse_vocab (como no notebook);
            # nada e gravado ali, a escrita do MIDI e feita em _inferir
            write_output_dir=dir_info["lightning_dir"],
        ).to(self.device)
        ckpt = torch.load(dir_info["last_ckpt_path"], weights_only=False, map_location=self.device)
        estado = {k: v for k, v in ckpt["state_dict"].items() if "pitchshift" not in k}
        modelo.load_state_dict(estado, strict=False)
        self.modelo = modelo.eval()
        self.precisao = PRECISAO
        print(f"[yourmt3] modelo carregado em {time.time() - t0:.1f}s em {self.device}")

    @modal.method()
    def transcrever(self, audio: bytes, extensao: str = ".wav") -> dict:
        """
        audio: bytes do arquivo (mp3/wav/flac...). extensao: com ponto.
        Devolve {"midi": bytes, "duracao_audio_s", "tempo_total_s", ...}.
        """
        import tempfile
        import time

        import torchaudio

        t_ini = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            caminho = os.path.join(tmp, "entrada" + (extensao or ".wav"))
            with open(caminho, "wb") as f:
                f.write(audio)

            info = torchaudio.info(caminho)
            duracao = info.num_frames / info.sample_rate
            if duracao > MAX_DURACAO_SEGUNDOS:
                raise AudioLongoDemais(
                    f"audio de {duracao:.0f}s excede o limite de {MAX_DURACAO_SEGUNDOS}s do modelo beta"
                )

            midi_bytes, tempos = self._inferir(caminho, tmp)

        return {
            "midi": midi_bytes,
            "duracao_audio_s": round(duracao, 2),
            "tempo_total_s": round(time.time() - t_ini, 2),
            "tempos_s": tempos,
            "hardware": GPU if USA_GPU else "cpu",
            "precisao": self.precisao,
        }

    def _inferir(self, caminho_audio: str, dir_tmp: str):
        """Mesma sequencia da funcao transcribe() do notebook, sem Colab."""
        import time
        from collections import Counter

        import torch
        import torchaudio

        from utils.audio import slice_padded_array
        from utils.event2note import merge_zipped_note_events_and_ties_to_notes
        from utils.note2event import mix_notes
        from utils.utils import write_model_output_as_midi

        modelo = self.modelo
        tempos = {}

        t = time.time()
        audio, sr = torchaudio.load(uri=caminho_audio)
        audio = torch.mean(audio, dim=0).unsqueeze(0)
        audio = torchaudio.functional.resample(audio, sr, modelo.audio_cfg["sample_rate"])
        segmentos = slice_padded_array(
            audio, modelo.audio_cfg["input_frames"], modelo.audio_cfg["input_frames"]
        )
        segmentos = torch.from_numpy(segmentos.astype("float32")).to(self.device).unsqueeze(1)
        tempos["audio"] = round(time.time() - t, 2)

        t = time.time()
        pred_tokens, _ = modelo.inference_file(bsz=8, audio_segments=segmentos)
        tempos["inferencia"] = round(time.time() - t, 2)

        t = time.time()
        n_canais = modelo.task_manager.num_decoding_channels
        n_itens = segmentos.shape[0]
        inicios = [
            modelo.audio_cfg["input_frames"] * i / modelo.audio_cfg["sample_rate"]
            for i in range(n_itens)
        ]
        notas_por_canal = []
        erros = Counter()
        for ch in range(n_canais):
            tokens_ch = [arr[:, ch, :] for arr in pred_tokens]
            zipped, _, _ = modelo.task_manager.detokenize_list_batches(
                tokens_ch, inicios, return_events=True
            )
            notas_ch, erros_ch = merge_zipped_note_events_and_ties_to_notes(zipped)
            notas_por_canal.append(notas_ch)
            erros += erros_ch
        notas = mix_notes(notas_por_canal)

        write_model_output_as_midi(notas, dir_tmp, "saida", modelo.midi_output_inverse_vocab)
        caminho_midi = os.path.join(dir_tmp, "model_output", "saida.mid")
        with open(caminho_midi, "rb") as f:
            midi_bytes = f.read()
        tempos["pos_processamento"] = round(time.time() - t, 2)
        return midi_bytes, tempos


def _montar_parser(str2bool):
    """Parser de argumentos do notebook (load_model_checkpoint), so com o
    que o modelo escolhido usa; o resto fica nos defaults do config.py."""
    import argparse

    p = argparse.ArgumentParser(description="YourMT3")
    p.add_argument("exp_id", type=str)
    p.add_argument("-p", "--project", type=str, default="ymt3")
    p.add_argument("-ac", "--audio-codec", type=str, default=None)
    p.add_argument("-hop", "--hop-length", type=int, default=None)
    p.add_argument("-nmel", "--n-mels", type=int, default=None)
    p.add_argument("-if", "--input-frames", type=int, default=None)
    p.add_argument("-sqr", "--sca-use-query-residual", type=str2bool, default=None)
    p.add_argument("-enc", "--encoder-type", type=str, default=None)
    p.add_argument("-dec", "--decoder-type", type=str, default=None)
    p.add_argument("-preenc", "--pre-encoder-type", type=str, default="default")
    p.add_argument("-predec", "--pre-decoder-type", type=str, default="default")
    p.add_argument("-cout", "--conv-out-channels", type=int, default=None)
    p.add_argument("-tenc", "--task-cond-encoder", type=str2bool, default=True)
    p.add_argument("-tdec", "--task-cond-decoder", type=str2bool, default=True)
    p.add_argument("-df", "--d-feat", type=int, default=None)
    p.add_argument("-pt", "--pretrained", type=str2bool, default=False)
    p.add_argument("-b", "--base-name", type=str, default="google/t5-v1_1-small")
    p.add_argument("-epe", "--encoder-position-encoding-type", type=str, default="default")
    p.add_argument("-dpe", "--decoder-position-encoding-type", type=str, default="default")
    p.add_argument("-twe", "--tie-word-embedding", type=str2bool, default=None)
    p.add_argument("-el", "--event-length", type=int, default=None)
    p.add_argument("-dl", "--d-latent", type=int, default=None)
    p.add_argument("-nl", "--num-latents", type=int, default=None)
    p.add_argument("-dpm", "--perceiver-tf-d-model", type=int, default=None)
    p.add_argument("-npb", "--num-perceiver-tf-blocks", type=int, default=None)
    p.add_argument("-npl", "--num-perceiver-tf-local-transformers-per-block", type=int, default=None)
    p.add_argument("-npt", "--num-perceiver-tf-temporal-transformers-per-block", type=int, default=None)
    p.add_argument("-atc", "--attention-to-channel", type=str2bool, default=None)
    p.add_argument("-ln", "--layer-norm-type", type=str, default=None)
    p.add_argument("-ff", "--ff-layer-type", type=str, default=None)
    p.add_argument("-wf", "--ff-widening-factor", type=int, default=None)
    p.add_argument("-nmoe", "--moe-num-experts", type=int, default=None)
    p.add_argument("-kmoe", "--moe-topk", type=int, default=None)
    p.add_argument("-act", "--hidden-act", type=str, default=None)
    p.add_argument("-rt", "--rotary-type", type=str, default=None)
    p.add_argument("-rk", "--rope-apply-to-keys", type=str2bool, default=None)
    p.add_argument("-rp", "--rope-partial-pe", type=str2bool, default=None)
    p.add_argument("-dff", "--decoder-ff-layer-type", type=str, default=None)
    p.add_argument("-dwf", "--decoder-ff-widening-factor", type=int, default=None)
    p.add_argument("-tk", "--task", type=str, default="mt3_full_plus")
    p.add_argument("-epv", "--eval-program-vocab", type=str, default=None)
    p.add_argument("-edv", "--eval-drum-vocab", type=str, default=None)
    p.add_argument("-etk", "--eval-subtask-key", type=str, default="default")
    p.add_argument("-t", "--onset-tolerance", type=float, default=0.05)
    p.add_argument("-os", "--test-octave-shift", type=str2bool, default=False)
    p.add_argument("-w", "--write-model-output", type=str2bool, default=True)
    p.add_argument("-pr", "--precision", type=str, default="bf16-mixed")
    p.add_argument("-st", "--strategy", type=str, default="auto")
    p.add_argument("-n", "--num-nodes", type=int, default=1)
    p.add_argument("-g", "--num-gpus", type=str, default="auto")
    p.add_argument("-wb", "--wandb-mode", type=str, default="disabled")
    p.add_argument("-debug", "--debug-mode", type=str2bool, default=False)
    p.add_argument("-tps", "--test-pitch-shift", type=int, default=None)
    return p


@app.local_entrypoint()
def teste(audio: str):
    """modal run modal_app/yourmt3_modal.py --audio musica.mp3  -> grava musica.mid"""
    import pathlib

    caminho = pathlib.Path(audio)
    resultado = YourMT3().transcrever.remote(caminho.read_bytes(), caminho.suffix)
    saida = caminho.with_suffix(".mt3.mid")
    saida.write_bytes(resultado.pop("midi"))
    print(f"MIDI salvo em {saida}")
    print(resultado)
