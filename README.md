# LLM2EXE

Motore di inferenza in C per modelli MoE in formato GGUF, pensato per far girare
modelli più grandi della RAM o della VRAM, caricando gli esperti dal disco solo
quando servono.

Primo modello di riferimento: `Qwen3.6-35B-A3B` (architettura `qwen35moe`:
Gated DeltaNet + attention ibrida, 256 esperti di cui 8 attivi per token).
Modello grande provato: `Qwen3.5-397B-A17B` Q4_K_M (227 GB, piu' di tre volte
la RAM), vedi "Modello piu' grande della RAM" sotto.

## Stato

| Fase | Contenuto | Stato |
|---|---|---|
| 1 | Lettore GGUF (mmap), kernel Q4_K / Q6_K / Q8_K, benchmark | fatto |
| 2 | Tokenizer BPE (pre-tokenizer qwen35), identico a llama.cpp | fatto |
| 3 | Forward pass (DeltaNet, attention, MoE), confronto con llama.cpp | fatto |
| 4 | Generazione e benchmark reale | fatto (greedy) |
| 5 | Esperti su file separati + cache + lettura diretta da SSD | fatto |
| 6 | Server compatibile OpenAI (per opencode) | fatto |
| 7 | GGUF divisi in piu' file, kernel Q5_K / Q8_0, Qwen3.5-397B-A17B | fatto |
| 8 | GPU opzionale (Vulkan) per il prompt: esperti e proiezioni | fatto (397B) |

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
.\build\l2e_split.exe modello.gguf experts\modello.l2ex [--base experts\modello-base.gguf]
.\build\l2e_run.exe modello.gguf -f prompt.txt --chat --experts experts\modello.l2ex --cache 8
```

Il resto dei pesi (~1,6 GB) viene ancora dal GGUF. Degli esperti resta in RAM
solo una cache di `--cache` GB; i mancanti si leggono dall'SSD con letture
asincrone senza buffer del sistema (molte richieste in coda insieme, ~6,5 GB/s).

- **Generazione**: dopo aver scelto gli esperti di un layer, il router del layer
  successivo applicato allo stato corrente ne indovina gran parte; la lettura
  parte subito (`--prefetch 8`) e si sovrappone al calcolo.
- **Prompt**: stessa idea per ogni token del blocco; si legge in anticipo
  l'unione dei loro esperti probabili. Con un prompt corto sono pochi; da ~200
  token in su e' praticamente tutto il layer, che allora si legge intero senza
  calcolare la stima.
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

## Modello piu' grande della RAM: Qwen3.5-397B-A17B

Q4_K_M di unsloth, 6 file GGUF da 227 GB in tutto (64 GB di RAM). 60 layer,
512 esperti di cui 10 attivi per token. Gli esperti sono Q4_K (gate, up) e
Q5_K (down); il resto e' Q8_0.

```powershell
.\build\l2e_split.exe C:\llm\models\Qwen3.5-397B-A17B\Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf experts\qwen35-397b.l2ex --base experts\qwen35-397b-base.gguf
.\build\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b.l2ex --cache 40 -b 2048 --name qwen3.5-397b
```

- Il GGUF si apre dalla prima parte; le altre si trovano da sole.
- La conversione degli esperti richiede 14 minuti e scrive 217,5 GB, con un
  record da 7,25 MB per esperto.
- `--base` scrive anche un **GGUF base** di 9,8 GB, con metadati, tokenizer e
  pesi non esperti. Base + `.l2ex` (227 GB in tutto, come l'originale) bastano
  per usare il modello, quindi il GGUF originale non serve piu'.
- Il base e' un GGUF standard: la libreria `gguf` di llama.cpp lo legge, e i
  suoi 918 tensori sono identici all'originale. Ricorda la dimensione del GGUF
  di partenza (`l2e.source_size`), cosi' un `.l2ex` di un altro modello viene
  rifiutato.
- Con il base l'uscita e' identica bit per bit a quella con il GGUF originale.
- `--no-experts` scrive solo il base, se il `.l2ex` esiste gia'.
- Senza `--experts`, il base da' un errore chiaro invece di partire senza esperti.

### Verifiche

- La dequantizzazione Q5_K e Q8_0 e' identica a quella della libreria `gguf`
  di llama.cpp, anche sulle parti 2–6 del file.
- La generazione greedy da' le stesse sequenze di llama.cpp su 5 prompt su 5.
  Le differenze di log-probabilita' sono dello stesso ordine di quelle del 35B.
- Perplexity sullo stesso testo: 7,17, contro 9,21 del 35B.

### Velocita' (16 thread)

| | LLM2EXE | llama.cpp (mmap, 8 thread) |
|---|---|---|
| Generazione, cache 16 GB | 2,1 token/s | 0,46 token/s |
| Generazione, cache 32 GB | 2,4 token/s | |
| Generazione, cache 40 GB | 2,6 token/s | |
| Prompt 2048 token (`-b 2048`) | 16,8 token/s | |
| Prompt 2048 token (`-b 512`) | 14,1 token/s | |

**Generazione.** Circa l'89 % degli esperti e' gia' in cache. Il tetto
dipende pero' dalla banda della RAM: ogni token legge ~9,5 GB di pesi non
esperti e ~4,3 GB di esperti, il che limita la generazione a ~3,3 token/s anche
senza attese sull'SSD.

**Prompt.** Il limite e' il calcolo, con 17 miliardi di parametri attivi per
token. Ogni blocco usa quasi tutti gli esperti di ogni layer, quindi blocchi
piu' grandi (`-b 2048`) rileggono meno volte il file esperti.

Un prompt di sistema da 10.000 token, come quello di opencode, richiede circa
10 minuti la prima volta. Le richieste successive riusano il prompt gia'
calcolato.

## GPU per il prompt (fase 8, Vulkan)

Opzionale: `--gpu` (con `l2e_run` e `l2e_server`) usa una scheda video
dedicata per i blocchi di prompt da almeno 256 token (`--gpu-min N`). La
generazione resta sulla CPU. Le GPU integrate nel processore non si usano mai:
dividono RAM e banda con la CPU. Il motore resta solo CPU, senza errori, se:
- non c'e' una scheda dedicata;
- non c'e' il driver Vulkan;
- il programma e' compilato senza Vulkan SDK.

```powershell
.\build\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b.l2ex --cache 24 -b 2048 --gpu --name qwen3.5-397b
```

Come funziona (per ora serve il file esperti `--experts`):
- **Esperti MoE.** I pesi passano dalla cache in RAM alla GPU a gruppi di 64.
  La copia su PCIe usa la coda di trasferimento dedicata, in parallelo al
  calcolo.
- **Divisione CPU/GPU.** La GPU paga il PCIe, cioe' un costo fisso per esperto.
  La CPU paga il calcolo, che cresce con i token. Alla CPU vanno gli esperti
  con meno token; quanti, lo decide ogni layer in base ai tempi misurati, in
  modo che CPU e GPU finiscano insieme.
- **Proiezioni del mixer.** Le proiezioni di DeltaNet e attention (Q8_0) si
  calcolano sulla GPU.
- **Shader.** Il prodotto usa interi a 8 bit (`dotPacked4x8EXT`, Vulkan 1.3).
  Le attivazioni sono quantizzate in int8 a blocchi da 32.
- **Prerequisiti.** Serve una scheda dedicata con Vulkan 1.3, prodotto int8 e
  timeline semaphore. Provata: GTX 1660 Super. `tests\test_gpu.exe` verifica
  gli shader contro la CPU.

Qwen3.5-397B-A17B, prompt di 2048 token (`-b 2048`), GTX 1660 Super 6 GB:

| | token/s |
|---|---|
| Solo CPU, cache 40 GB | 16,2 |
| `--gpu`, cache 40 GB | 28,1 |
| `--gpu`, cache 24 GB | 45,7 |

- **Cache esperti.** Con `--gpu` conviene una cache piu' piccola (24 GB su
  64 GB di RAM). Con 40 GB Windows toglie dalla RAM parti del GGUF base, che
  poi vengono rilette dall'SSD durante il calcolo.
- **Precisione.** Contro un ricalcolo in double con pesi dequantizzati, la
  somma degli esperti sulla GPU ha un errore medio dello 0,9%, contro l'1,7%
  della CPU. La quantizzazione int8 a 32 valori e' piu' fine del Q8_K a 256.
  La perplexity su 2 blocchi da 2048 token e' 4,41 con la GPU e 4,38 con la
  CPU: rumore di quantizzazione, non un errore.
- **Diagnostica.**
  - `L2E_GPU_LOG=1` stampa la divisione CPU/GPU di ogni layer.
  - `L2E_MOE_CHECK=1` fa il confronto in double.
  - `L2E_GPU_PROJ=0` lascia le proiezioni sulla CPU.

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
  a llama-server su 9 casi (`scripts\compare_template.py`), compresi cicli di
  strumenti e testo Unicode. Le varianti Qwen3.5 e Qwen3.6 differiscono solo
  nella scrittura dei parametri non stringa (`True`/`None` contro
  `true`/`null`): il server la sceglie leggendo il template del GGUF.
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

- `src/gguf.*`: lettura del file GGUF tramite mmap (anche diviso in piu' parti)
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
