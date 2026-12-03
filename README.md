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
| 6 | Server compatibile OpenAI (per opencode) | da fare |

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
- `src/tokenizer.*`: tokenizer BPE byte-level con pre-tokenizer qwen35
- `src/unicode_tables.h`: categorie Unicode, generato da `scripts/gen_unicode.py`
- `src/util.*`: fp16, timer, allocazione, PRNG
- `tools/`: inspect, dump, bench, run, tokenize, split (crea il file esperti)
- `tests/`: test dei kernel
- `scripts/`: verifica in Python
