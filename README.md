# LLM2EXE

Motore di inferenza in C per modelli MoE in formato GGUF, pensato per far girare
modelli più grandi della RAM o della VRAM, caricando gli esperti dal disco solo
quando servono.

Primo modello di riferimento: `Qwen3.6-35B-A3B` (architettura `qwen35moe`:
Gated DeltaNet + attention ibrida, 256 esperti di cui 8 attivi per token).

## Stato

| Fase | Contenuto | Stato |
|---|---|---|
| 1 | Lettore GGUF (mmap), kernel Q4_K / Q6_K / Q8_K, benchmark | fatto |
| 2 | Tokenizer BPE (pre-tokenizer qwen35), identico a llama.cpp | fatto |
| 3 | Forward pass (DeltaNet, attention, MoE), confronto con llama.cpp | fatto |
| 4 | Generazione e benchmark reale | fatto (greedy) |
| 5 | Esperti su file separati + cache + lettura diretta da SSD | fatto |
| 6 | Server compatibile OpenAI (per opencode) | fatto |

## Risultati attuali (Ryzen 7 8700G, solo CPU)

| | LLM2EXE | llama.cpp (build 9553) |
|---|---|---|
| Generazione, 16 thread | 18,3 token/s | — |
| Generazione, 8 thread | 16,3 token/s | 19,0 token/s |
| Prompt 512 token, 16 thread | 77,4 token/s | 116,3 token/s |
| Prompt 512 token, 8 thread | 52,4 token/s | 92,0 token/s |
| Perplexity (6 blocchi da 256) | 3,9321 | 3,9091 ± 0,34 |

Prompt misurato con `-b 512 --max-prompt 512` (come `llama-bench -p 512`).
Il default di `l2e_run` e' 8 thread; `-t 16` usa anche l'SMT.

## Esperti dall'SSD (fase 5)

Gli esperti (20,2 GB dei 21,8 del modello) si copiano una volta in un file a
parte, un record allineato a 4096 byte per esperto (gate, up e down vicini):

```powershell
.\build\l2e_split.exe modello.gguf experts\modello.l2ex
.\build\l2e_run.exe modello.gguf -f prompt.txt --chat --experts experts\modello.l2ex --cache 8
```

Il resto dei pesi (~1,6 GB) viene ancora dal GGUF. Degli esperti resta in RAM
solo una cache di `--cache` GB; i mancanti si leggono dall'SSD con letture
asincrone senza buffer del sistema (molte richieste in coda insieme, ~6,5 GB/s).

- **Generazione**: dopo aver scelto gli esperti di un layer, il router del layer
  successivo applicato allo stato corrente ne indovina gran parte; la lettura
  parte subito (`--prefetch 8`) e si sovrappone al calcolo.
- **Prompt**: un blocco usa quasi tutti gli esperti di ogni layer, quindi si
  legge in anticipo l'intero layer successivo mentre si calcola quello corrente.
- `--warm` riempie la cache all'avvio con una lettura sequenziale.
- La cache minima e' di due layer (~1,4 GB).

L'uscita e' identica bit per bit a quella con il modello intero in RAM
(stessi top-10 e log-probabilita', PPL 3,9321).

Generazione, 16 thread, 128 token (cache vuota all'avvio):

| Cache esperti | Esperti trovati in RAM | Letti dall'SSD | token/s |
|---|---|---|---|
| minima (1,4 GB) | 84 % | 51 GB | 11,5 |
| 2 GB | 87 % | 42 GB | 12,3 |
| 4 GB | 91 % | 26 GB | 13,9 |
| 8 GB | 95 % | 13 GB | 15,8 |
| 16 GB | 97 % | 6 GB | 17,5 |
| 24 GB + `--warm` | 99 % | 1 GB | 19,6 |
| modello intero via mmap | — | — | 18,2–19,0 |

Prompt 512 token, 16 thread: **~88–92 token/s con qualsiasi cache**, contro
~82 del modello intero via mmap: le letture sono nascoste dal calcolo, e i
prodotti sugli esperti contigui in memoria sono piu' veloci (gate/up 1,0 s
contro 1,8 s). A 8 thread: 71,9 contro 52,4.

Le misure con il modello intero via mmap dipendono dalla cache dei file di
Windows: se il GGUF ne esce (es. dopo aver usato molta RAM), il primo passaggio
lo rilegge dal disco a pagine da 4 KB ed e' molto piu' lento. Con il file
esperti questo non succede.

## Server per opencode (fase 6)

```powershell
.\build\l2e_server.exe modello.gguf --port 8091 -c 65536 --name qwen3.6-35b-a3b
# con gli esperti dall'SSD:
.\build\l2e_server.exe modello.gguf --port 8091 -c 65536 --experts experts\modello.l2ex --cache 8
```

API compatibile OpenAI: `GET /v1/models`, `POST /v1/chat/completions`
(streaming SSE o risposta unica, `tools` / `tool_calls`, `reasoning_content`,
`chat_template_kwargs.enable_thinking`, `temperature`, `top_p`, `top_k`,
`min_p`, `presence_penalty`, `max_tokens`, `seed`, `stream_options.include_usage`).

- **Template**: quello Jinja del GGUF riscritto in C (`src/chat.c`); identico
  a llama-server su 8 casi (`scripts\compare_template.py`), compresi cicli di
  strumenti e testo Unicode.
- **Chiamate a strumenti**: il modello scrive `<tool_call><function=...>
  <parameter=...>`; il server le converte in `tool_calls` OpenAI, con i tipi dei
  parametri presi dallo schema dello strumento.
- **Riuso del prompt**: ogni richiesta riparte dal punto piu' lungo gia'
  calcolato. Gli stati DeltaNet non si possono riavvolgere, quindi se ne salva
  una copia (63 MB) alla fine del prompt di sistema e all'inizio di ogni
  risposta. `--slots 2` (default) tiene due conversazioni: quella principale e
  le richieste brevi di opencode (titoli) non si cancellano a vicenda.
- Le richieste si servono una alla volta.

Prova con opencode (in WSL, rete `mirrored`): basta aggiungere un provider

```json
"llm2exe": {
  "npm": "@ai-sdk/openai-compatible",
  "options": { "baseURL": "http://localhost:8091/v1", "apiKey": "local" },
  "models": { "qwen3.6-35b-a3b": { "tool_call": true, "limit": { "context": 65536, "output": 16384 } } }
}
```

Sessione reale di opencode (scrive un file e lo esegue con `bash`):

| Richiesta | Prompt | Riusati | Tempo prompt | Risposta |
|---|---|---|---|---|
| 1a (prompt di sistema di opencode) | 9990 token | 0 | 104,6 s (95,5 t/s) | 16,5 t/s |
| 2a (dopo `write`) | 10140 | 10119 | 0,3 s | 17,7 t/s |
| 3a (dopo `bash`) | 10215 | 10135 | 1,0 s | 17,7 t/s |

`scripts\test_server.py` prova le richieste principali (anche contro llama-server).

### Attention su contesti lunghi

Il nucleo dell'attention lavora a blocchi (stile flash attention): le 8 teste
Q che condividono una testa K/V e piu' token insieme, contro blocchi di 64
posizioni, con softmax "online" ed `exp` vettoriale. In generazione le
posizioni si dividono tra i thread. Con 10.000 token di contesto: prompt da 50
a 95,6 token/s, generazione da 13,9 a 18,5 token/s. `L2E_ATT_REF=1` usa il
nucleo semplice (stesse log-probabilita' a 4 decimali).

## Build
Richiede Visual Studio Build Tools 2022 (compilatore `cl`).

```powershell
cmd /c build.bat
```

## Strumenti

```powershell
.\build\l2e_inspect.exe modello.gguf        # metadati e ripartizione dei byte
.\build\test_kernels.exe modello.gguf       # test dei kernel
.\build\l2e_bench.exe modello.gguf 4 8 16   # banda RAM e token simulato
.\.venv\Scripts\python.exe scripts\verify_dequant.py modello.gguf   # confronto con la libreria gguf
.\build\l2e_run.exe modello.gguf -f prompt.txt --chat -n 200   # genera testo
.\build\l2e_run.exe modello.gguf -f testo.txt --ppl 256 --chunks 6   # perplexity
.\.venv\Scripts\python.exe scripts\compare_llama.py modello.gguf <bin di llama.cpp>   # confronto passo per passo
.\build\l2e_tokenize.exe modello.gguf -f testo.txt [--decode] [--roundtrip] [--bench N]
.\.venv\Scripts\python.exe scripts\verify_tokenizer.py modello.gguf <percorso>\llama-tokenize.exe
```

Il testo da tokenizzare va passato con `-f` (file UTF-8): con `-p` da PowerShell
i caratteri non ASCII arrivano nella codifica di Windows, non in UTF-8.

Debug: con la variabile d'ambiente `L2E_EXACT=1` tutti i prodotti usano pesi
dequantizzati in float e attivazioni non quantizzate (lento, serve a misurare
il rumore della quantizzazione).

Altre variabili:
- `L2E_PROF=1`: tempo per sotto-fase (proiezioni, ricorrenza, esperti...).
- `L2E_AVX512=1`: usa i kernel AVX-512 VNNI (`src/quant_avx512.c`). Corretti,
  ma sull'8700G sono risultati piu' lenti di AVX2 (prompt 66 contro 78 token/s),
  quindi sono spenti di default.

## Struttura

- `src/gguf.*`: lettura del file GGUF tramite mmap
- `src/quant.*`: (de)quantizzazione e prodotti scalari, versioni di riferimento e AVX2
- `src/model.*`: forward pass qwen35moe (attention gated, Gated DeltaNet, MoE)
- `src/expert_store.*`: file esperti, cache LRU, letture asincrone dall'SSD, prefetch
- `src/json.*`: parser e scrittura JSON
- `src/chat.*`: template di chat Qwen3.5/3.6 e lettura di ragionamento e chiamate a strumenti
- `src/tokenizer.*`: tokenizer BPE byte-level con pre-tokenizer qwen35
- `src/unicode_tables.h`: categorie Unicode, generato da `scripts/gen_unicode.py`
- `src/util.*`: fp16, timer, allocazione, PRNG
- `tools/`: inspect, dump, bench, run, tokenize, split (crea il file esperti), server
- `tests/`: test dei kernel e del template di chat
- `scripts/`: verifica in Python
