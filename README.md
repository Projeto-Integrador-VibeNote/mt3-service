# mt3-service

Transcrição **audio → MIDI multi-instrumento** com o **YourMT3+** (modelo em beta),
rodando no [Modal.com](https://modal.com). É um serviço **separado** do
`transcription-service` (que segue inalterado): o usuário escolhe o modelo no front e
o `core-api` encaminha o job para cá.

```
front ──modelo=mt3──▶ core-api ──▶ fila:mt3:jobs ──▶ mt3-service (worker) ──modal client──▶ Modal (YourMT3+)
                          ▲                                   │
                          └── fila:transcricao:eventos ◀──────┘   (MIDI vai para o MinIO: {job_id}/midi/multi.mid)
```

O usuário escolhe, no front, entre dois modos do MT3:

| | MT3 direto (padrão) | MT3 com separação (*Separar as faixas antes*) |
|---|---|---|
| separação de stems | **não** — recebe o áudio original | sim, no separator, como no modelo Padrão |
| escolha do instrumento | não se aplica (preset `multi`) | sim: o preset diz quais faixas separar |
| chamadas ao Modal | 1 | 1 **por stem** (`voz_piano` = 2) |
| saída | 1 MIDI com todos os instrumentos (stem `multi`) | 1 MIDI por stem, sem somar (igual ao fluxo padrão) |

No modo com separação o `core-api` publica o job de separação normalmente e o orquestrador, ao receber os
stems, manda-os para `fila:mt3:jobs` (em vez de `fila:transcricao:jobs`). Em ambos os modos o BPM e a
tonalidade não são calculados (campos vazios) e não há o filtro de validação do transcriber padrão.

## Pastas

- `modal_app/yourmt3_modal.py` — o app do Modal (imagem, modelo, classe `YourMT3`). Código-fonte e
  checkpoint (`YPTF.MoE+Multi (noPS)`, 561 MB) vêm do bucket S3 público do projeto
  ([mimbres/YourMT3](https://github.com/mimbres/YourMT3)) **durante o build da imagem**.
- `app/` — o worker Docker: consome `fila:mt3:jobs`, baixa o áudio (ou os stems) do MinIO, chama o Modal, sobe o MIDI
  e publica `transcricao.concluida` / `transcricao.falhou` (mesmos eventos do transcriber padrão).
- `tests/` — testes do worker com fakes (`python -m pytest tests`).

## Subir

1. **Deploy no Modal** (uma vez, e a cada mudança do `yourmt3_modal.py`):
   ```
   pip install modal && modal setup        # se ainda não autenticou
   modal deploy modal_app/yourmt3_modal.py
   ```
2. **Token dedicado** para o worker: Modal → Settings → API Tokens → *New Token*. Copie para
   `mt3-service/.env` (a partir do `.env.example`) em `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`.
   Use um token novo, não o do seu `~/.modal.toml`: dá para revogá-lo sem afetar o seu login.
3. **Subir o worker** junto do resto: `docker compose up -d --build mt3 core-api` (na raiz do projeto).
4. No front, painel *Transcrição* → **Modelo → MT3 (beta)**.

Teste direto no Modal, sem Docker/front: `modal run modal_app/yourmt3_modal.py --audio musica.mp3`.

## Custo (crédito do Modal é limitado)

Medido: **78 s de áudio** transcritos em **~59 s** de inferência numa CPU do Modal (4 vCPU, 8 GB, fp32),
mais ~14 s para carregar o modelo no cold start. A ~US$ 0,00007/s de container isso dá **≈ US$ 0,005 por
faixa de ~1 min** e algo como **US$ 0,02 por música de 5 min** — dezenas de músicas com US$ 1.

Proteções já ligadas (todas ajustáveis):

- **scale-to-zero**: sem job não há container, logo não há cobrança. `scaledown_window=30s` (container
  fica 30 s de pé depois de um job esperando o próximo; é cobrado).
- **sem endpoint web**: só quem tem o token do Modal chama o app. Ninguém de fora gasta o crédito.
- `max_containers=1`, `retries=0`, `timeout` (900 s CPU / 600 s GPU) = teto de gasto por job.
- **duração máxima** do áudio: 360 s, checada no worker (antes de chamar o Modal) e de novo no Modal.
- **teto de chamadas ao Modal por dia** (`MT3_MAX_JOBS_POR_DIA`, padrão 40; `0` desliga). Conta uma por stem.

> Veja o gasto real em modal.com → *Usage / Billing*; defina também um **limite de gasto** lá.

### GPU

Hoje o app roda em **CPU**, porque o Modal recusa qualquer GPU (`T4`, `L4`, `ANY`) em workspace **sem
cartão cadastrado** (*"Please add a payment method to use … GPU functions"*). Se cadastrar um cartão
(o crédito grátis é gasto primeiro), dá para trocar com um redeploy:

```
MT3_GPU=T4 MT3_PRECISION=16 modal deploy modal_app/yourmt3_modal.py
```

A T4 não tem bf16 nativo (por isso `16`); a L4 aceita `MT3_PRECISION=bf16-mixed`, a precisão original do
notebook. Compare qualidade (fp16 pode divergir do fp32) e custo antes de adotar.

## Limites conhecidos (beta)

- Nenhuma recuperação de job perdido: se o worker cair no meio, o job fica em "transcrevendo" (igual ao
  fluxo padrão hoje).
- Primeiro job após ficar parado: ~15–30 s extras (cold start + carregar o modelo).
- O código e o checkpoint saem de um bucket S3 público de terceiros, sem versionamento: se mudarem, o
  próximo `modal deploy` muda também. O build atual funcionou em 2026-11.
- O modelo `noPS` pode errar mais em áudio fora do dataset de treino em outros aspectos; avalie nos seus áudios.
