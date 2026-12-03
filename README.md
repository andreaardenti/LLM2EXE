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
| 5 | Esperti su file separati + cache + lettura diretta da SSD | da fare |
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
- `src/tokenizer.*`: tokenizer BPE byte-level con pre-tokenizer qwen35
- `src/unicode_tables.h`: categorie Unicode, generato da `scripts/gen_unicode.py`
- `src/util.*`: fp16, timer, allocazione, PRNG
- `tools/`: inspect, dump, bench
- `tests/`: test dei kernel
- `scripts/`: verifica in Python
