# LLM2EXE

**Qwen3.5-397B-A17B (244 GB) su un PC Windows con 64 GB di RAM, a 2–2,6
token/s: circa 5 volte llama.cpp sullo stesso PC.**

[English](README.md) · [Release](https://github.com/andreaardenti/LLM2EXE/releases) ·
[Il 397B gia' convertito su Hugging Face](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE)

> **Progetto giovane, in fase di sviluppo.** LLM2EXE e' stato costruito e
> provato su un solo PC (Ryzen 7 8700G, 64 GB DDR5, SSD NVMe, GTX 1660 Super)
> e supporta una sola architettura di modello. Ci saranno spigoli da
> smussare: segnalazioni di problemi e risultati su altri PC sono benvenuti.

![Qwen3.5-397B-A17B risponde nella pagina di chat di LLM2EXE](docs/images/chat-397b.png)

Motore di inferenza in C per modelli linguistici Mixture-of-Experts (MoE) in
formato GGUF, per PC Windows senza una grande scheda video. Fa girare modelli
piu' grandi della RAM: in memoria resta solo una parte degli esperti, e gli
altri si leggono dall'SSD quando servono. Il caso estremo e' Qwen3.5-397B-A17B
(244 GB) su un PC con 64 GB di RAM.

- **Esperti dall'SSD.** I pesi degli esperti si convertono una volta in un file
  dedicato (`.l2ex`). Il motore li tiene in una cache in RAM di dimensione
  scelta e legge in anticipo quelli che il modello usera' (letture asincrone
  senza buffer, ~6,5 GB/s su NVMe).
- **Solo CPU, GPU facoltativa.** Funziona con il solo processore (AVX2, piu'
  thread). Se c'e' una scheda video dedicata con Vulkan, `--gpu` la usa per
  accelerare la lettura dei prompt lunghi. Le GPU integrate non si usano.
- **Server compatibile OpenAI.** `l2e_server` espone `/v1/chat/completions`
  con streaming, chiamate a strumenti e ragionamento, e riusa il prompt gia'
  calcolato tra una richiesta e l'altra. Funziona con client come opencode.
- **Verificato contro llama.cpp.** Tokenizer, template di chat, pesi e uscite
  sono confrontati con llama.cpp (stessi token, stesse sequenze greedy,
  perplexity equivalente).
- **Senza dipendenze.** Un eseguibile per strumento, piu' la DLL di OpenMP di
  Microsoft. Nessun Python o CUDA da installare per usarlo.

Modelli provati: `Qwen3.6-35B-A3B` e `Qwen3.5-397B-A17B` (architettura
`qwen35moe`: Gated DeltaNet + attention ibrida, 256 o 512 esperti di cui 8 o 10
attivi per token). Vedi "Modello piu' grande della RAM" sotto.

## Requisiti

**Sistema.** Windows 10 o 11 a 64 bit.

**Processore.** Una CPU x86-64 con AVX2 e FMA: Intel dal 2013 (Haswell) o AMD
dal 2015 (Excavator, tutti i Ryzen). Su una CPU senza, i programmi escono con un
messaggio. Piu' core e una RAM veloce contano piu' della frequenza: la
generazione e' limitata dalla banda della memoria.

**RAM.** Servono i pesi non esperti del modello, piu' la cache degli esperti
(`--cache`, minimo due layer), piu' il contesto.

| Modello | GGUF Q4 | Pesi non esperti | RAM provata | Velocita' |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | 21,8 GB | 1,6 GB | 64 GB (cache da 1,4 a 24 GB) | 11–20 token/s |
| Qwen3.5-397B-A17B | 244 GB | 9,8 GB | 64 GB (cache da 16 a 40 GB) | 2–2,6 token/s |

Con il file esperti, il 35B dovrebbe partire anche con 16 GB di RAM e una cache
piccola, ma piu' lento: non e' stato provato.

**Disco.** Un SSD NVMe. Gli esperti mancanti dalla cache si leggono durante il
calcolo, e su un disco lento o un HDD diventano il collo di bottiglia. Spazio:
- il file esperti `.l2ex` occupa quanto il GGUF;
- con `--base`, base + `.l2ex` sostituiscono il GGUF originale, che poi si puo'
  cancellare;
- durante la conversione servono entrambi: ~490 GB per il 397B, ~44 GB per il
  35B. Scaricando il 397B gia' convertito (vedi sotto) non serve.

**Scheda video (facoltativa).** Una scheda dedicata NVIDIA, AMD o Intel con
driver Vulkan 1.3 aggiornato e prodotto int8 (`shaderIntegerDotProduct`). Serve
solo al prompt; con 6 GB di VRAM il 397B passa da 16 a 46 token/s. Senza
scheda, o con una scheda non adatta, il motore resta sulla CPU.
`test_gpu.exe` dice se la scheda va bene.

**Modelli.** File GGUF con architettura `qwen35moe` (Qwen3.5 e Qwen3.6 MoE),
anche divisi in piu' parti. Tipi di peso supportati: Q4_K, Q5_K, Q6_K, Q8_0,
F16, BF16, F32 (per esempio le quantizzazioni Q4_K_M). Altre architetture
vengono rifiutate con un messaggio. `l2e_inspect.exe modello.gguf` mostra
architettura e tipi di un file.

## Avvio rapido (release precompilata)

1. Scarica `LLM2EXE-<versione>-win-x64.zip` dalla pagina Release e scompattalo
   in una cartella. Non serve installare nulla. Se Windows SmartScreen avvisa,
   e' perche' gli eseguibili non sono firmati.
2. Procurati un modello:
   - **Qwen3.5-397B-A17B gia' convertito:** scarica i 7 file da
     [Hugging Face](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE)
     (244 GB) e salta il punto 3:

     ```powershell
     hf download andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE --local-dir experts
     ```
   - **Un altro GGUF `qwen35moe`**, per esempio Qwen3.6-35B-A3B in Q4_K_M:
     scaricalo e convertilo (punto 3).
3. Converti gli esperti (una volta sola):

   ```powershell
   mkdir experts
   .\l2e_split.exe modello.gguf experts\modello.l2ex --base experts\modello-base.gguf
   ```

   Per un GGUF diviso in piu' parti si indica la prima (`...-00001-of-0000N.gguf`).

4. Prova una domanda:

   ```powershell
   .\l2e_run.exe experts\modello-base.gguf --experts experts\modello.l2ex --cache 8 --chat -p "Ciao, chi sei?" -n 200
   ```

5. Avvia il server per i client OpenAI (opencode e simili):

   ```powershell
   .\l2e_server.exe experts\modello-base.gguf --experts experts\modello.l2ex --cache 8 --port 8091 -c 65536 --name qwen3.6-35b-a3b
   ```

   Aggiungi `--gpu` se hai una scheda video dedicata. Con `-t N` scegli i
   thread: di solito conviene usare tutti i thread logici. Per collegare
   opencode, segui "Usare il modello con opencode" piu' sotto; il file di
   configurazione d'esempio e' `opencode.json` nello zip.

Lo zip contiene:

| File | Uso |
|---|---|
| `l2e_run.exe` | Generazione da riga di comando, perplexity |
| `l2e_server.exe` | Server HTTP compatibile OpenAI |
| `l2e_split.exe` | Crea il file esperti `.l2ex` e il GGUF base |
| `l2e_inspect.exe` | Metadati e composizione di un GGUF |
| `l2e_tokenize.exe` | Tokenizza un testo |
| `l2e_bench.exe` | Banda della RAM e velocita' dei kernel |
| `test_kernels.exe`, `test_gpu.exe` | Verificano CPU e GPU su questa macchina |
| `vcomp140.dll` | Runtime OpenMP di Microsoft, va tenuto vicino agli exe |
| `opencode.json` | Configurazione d'esempio per opencode |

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

Q4_K_M di unsloth, 6 file GGUF da 244 GB in tutto (64 GB di RAM). I file
gia' convertiti sono su
[Hugging Face](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE). 60 layer,
512 esperti di cui 10 attivi per token. Gli esperti sono Q4_K (gate, up) e
Q5_K (down); il resto e' Q8_0.

```powershell
.\build\l2e_split.exe <percorso>\Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf experts\qwen35-397b.l2ex --base experts\qwen35-397b-base.gguf --part-size 45
.\build\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b-00001-of-00006.l2ex --cache 40 -b 2048 --name qwen3.5-397b
```

- Il GGUF si apre dalla prima parte; le altre si trovano da sole.
- La conversione degli esperti richiede circa 14 minuti e scrive 233,5 GB,
  con un record da 7,25 MB per esperto.
- `--base` scrive anche un **GGUF base** di 10,6 GB, con metadati, tokenizer e
  pesi non esperti. Base + `.l2ex` (244 GB in tutto, come l'originale) bastano
  per usare il modello, quindi il GGUF originale non serve piu'.
- Il base e' un GGUF standard: la libreria `gguf` di llama.cpp lo legge, e i
  suoi 918 tensori sono identici all'originale. Ricorda la dimensione del GGUF
  di partenza (`l2e.source_size`), cosi' un `.l2ex` di un altro modello viene
  rifiutato.
- Con il base l'uscita e' identica bit per bit a quella con il GGUF originale.
- `--no-experts` scrive solo il base, se il `.l2ex` esiste gia'.
- Senza `--experts`, il base da' un errore chiaro invece di partire senza esperti.

### File esperti in piu' parti

Molti siti di download (per esempio Hugging Face) limitano la dimensione di un
singolo file. `--part-size GB` divide il `.l2ex` in parti da al massimo GB
gigabyte (10^9 byte), con i nomi usati anche dai GGUF divisi:

```powershell
# direttamente dal GGUF
.\l2e_split.exe modello.gguf experts\modello.l2ex --base experts\modello-base.gguf --part-size 45
# da un .l2ex gia' convertito (non serve il GGUF originale)
.\l2e_split.exe experts\modello.l2ex parti\modello.l2ex --part-size 45
# per riunire le parti in un solo file
.\l2e_split.exe parti\modello-00001-of-00006.l2ex experts\modello.l2ex --part-size 0
```

- **Uso:** a `--experts` si passa la prima parte
  (`modello-00001-of-0000N.l2ex`), le altre si trovano da sole nella stessa
  cartella.
- **Contenuto:** le parti contengono gli stessi dati del file unico, tagliati
  tra un esperto e l'altro. Leggerle e' veloce come leggere il file unico, e
  riunite danno un file identico byte per byte all'originale.
- **Controlli all'avvio:** il motore verifica che ci siano tutte, che vengano
  dallo stesso file e che nessuna sia troncata, per esempio per un download
  interrotto. In questi casi dice quale parte manca o e' sbagliata.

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
.\build\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 --gpu --name qwen3.5-397b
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
`GET /health` dice se il server e' pronto.

Aprendo l'indirizzo del server nel browser (per esempio
`http://localhost:8091/`) si ottiene una semplice pagina di chat. Ha lo
streaming, un interruttore per il ragionamento e mostra tempo di attesa e
velocita' di ogni risposta.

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

### Usare il modello con opencode

[opencode](https://opencode.ai) parla con `l2e_server` come con qualsiasi
server compatibile OpenAI. Servono due cose: il server avviato e un
`opencode.json` che lo descrive.

**1. Avvia il server** in un terminale PowerShell e lascialo aperto. `--name`
e' il nome del modello che opencode chiedera'.

```powershell
# Qwen3.6-35B-A3B, contesto 64k
.\l2e_server.exe experts\qwen36-35b-base.gguf --experts experts\qwen36-35b.l2ex --cache 8 -c 65536 --port 8091 --name qwen3.6-35b-a3b

# Qwen3.5-397B-A17B, contesto 128k, con scheda video dedicata
.\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 -t 16 --gpu -c 131072 --port 8091 --name qwen3.5-397b
```

Il server e' pronto quando scrive `[in ascolto su http://127.0.0.1:8091/v1 ...]`.
Si puo' provare con `curl http://localhost:8091/v1/models`.

**2. Configura opencode.** Crea un file `opencode.json` con questo contenuto:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "llm2exe/qwen3.5-397b",
  "small_model": "llm2exe/qwen3.5-397b-titoli",
  "provider": {
    "llm2exe": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "LLM2EXE (locale)",
      "options": {
        "baseURL": "http://localhost:8091/v1",
        "apiKey": "local",
        "timeout": 14400000,
        "headerTimeout": 7200000,
        "chunkTimeout": 3600000
      },
      "models": {
        "qwen3.5-397b": {
          "name": "Qwen3.5 397B-A17B (LLM2EXE)",
          "tool_call": true,
          "limit": { "context": 128000, "output": 16384 }
        },
        "qwen3.5-397b-titoli": {
          "id": "qwen3.5-397b",
          "name": "Qwen3.5 397B titoli (LLM2EXE)",
          "tool_call": false,
          "limit": { "context": 128000, "output": 256 },
          "options": { "chat_template_kwargs": { "enable_thinking": false } }
        }
      }
    }
  }
}
```

Per il 35B si cambia `qwen3.5-397b` in `qwen3.6-35b-a3b` (nomi dei modelli,
`model` e `small_model`) e `context` in `65536`. Lo stesso file, con entrambi
i modelli, e' in [examples/opencode.json](examples/opencode.json) e nello zip
della release.

Dove metterlo:
- **solo per un progetto:** nella cartella del progetto, come `opencode.json`;
- **per tutti i progetti:** il blocco `"llm2exe"` va aggiunto dentro
  `"provider"` nel file di configurazione globale di opencode:
  `~/.config/opencode/opencode.json` su Linux, macOS e WSL, oppure
  `%USERPROFILE%\.config\opencode\opencode.json` su Windows.

Nel file:
- `model` e' il modello predefinito delle sessioni. Il nome dopo `llm2exe/`
  deve essere quello dato con `--name` al server.
- `small_model` serve a opencode per i titoli delle sessioni. E' lo stesso
  modello con il ragionamento spento, quindi risponde subito; il server lo
  tiene in uno slot separato (`--slots 2`) per non perdere il prompt gia'
  calcolato della conversazione.
- `limit.context` deve essere al massimo il `-c` del server.
- I timeout sono in millisecondi e molto alti. Con il 397B la prima risposta
  puo' arrivare dopo minuti, e senza questi valori opencode interrompe la
  richiesta.

**3. Avvia opencode nella cartella del progetto:**

```powershell
cd C:\percorso\del\progetto
opencode          # interfaccia nel terminale
opencode web      # interfaccia nel browser
```

Con `opencode web` si apre la pagina indicata, per esempio
`http://127.0.0.1:4096`. Per usare la configurazione:
- se e' nel progetto, aggiungi quella cartella a sinistra in
  **Progetti → Aggiungi progetto**, poi apri **Nuova sessione**;
- se e' globale, va bene qualunque progetto.

Il modello si vede accanto alla casella del prompt. Per cambiarlo, scrivi
`/model` (oppure Ctrl+') e scegli "Qwen3.5 397B-A17B (LLM2EXE)" o
"Qwen3.6 35B-A3B (LLM2EXE)".

**Se opencode gira in WSL e il server su Windows**, `localhost` funziona solo
con la rete `mirrored` di WSL. Per attivarla, aggiungi in
`%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
networkingMode=mirrored
```

poi esegui `wsl --shutdown`. Senza `mirrored`, in `baseURL` va l'indirizzo IP
di Windows visto da WSL al posto di `localhost`.

**Tempi.** opencode manda circa 10.000 token di istruzioni a ogni sessione nuova.

| Modello | Prima risposta | Richieste successive | Generazione |
|---|---|---|---|
| 35B | ~2 minuti | pochi secondi | ~17 token/s |
| 397B con `--gpu` | ~4 minuti | pochi secondi | ~2 token/s |
| 397B solo CPU | ~10 minuti | pochi secondi | ~2 token/s |

Le richieste successive sono veloci perche' il server riusa il prompt.

Sessione reale di opencode (scrive un file e lo esegue con `bash`):

| Richiesta | Prompt | Riusati | Tempo prompt | Risposta |
|---|---|---|---|---|
| 1a (prompt di sistema di opencode) | 9990 token | 0 | 104,6 s (95,5 t/s) | 16,5 t/s |
| 2a (dopo `write`) | 10140 | 10119 | 0,3 s | 17,7 t/s |
| 3a (dopo `bash`) | 10215 | 10135 | 1,0 s | 17,7 t/s |

`scripts\test_server.py` prova le richieste principali (anche contro llama-server).

### Usare il modello con llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) avvia e chiude da solo
i server dei modelli quando un client li chiede. Con una voce nel suo
`config.yaml`, il 397B diventa uno dei modelli che opencode (o qualunque
client OpenAI) puo' scegliere, senza dover avviare `l2e_server` a mano.
`l2e_server` ha tutto quello che serve a llama-swap:
- la porta si sceglie con `--port`, quindi accetta `${PORT}`;
- risponde a `/health`, che llama-swap controlla per sapere quando e' pronto;
- risponde a `/v1/models`.

**1. Metti gli exe in una cartella fissa**, per esempio `C:\llm\llm2exe`,
scompattando lo zip della release. Se compili dai sorgenti, copia gli exe da
`build\`: mentre llama-swap tiene il server aperto, l'exe in `build\` non si
puo' sovrascrivere e la compilazione fallisce.

**2. Aggiungi il modello a `config.yaml`** di llama-swap (percorsi da
adattare):

```yaml
models:
  "qwen3.5-397b":
    name: "Qwen3.5 397B-A17B (LLM2EXE)"
    cmd: >
      C:\llm\llm2exe\l2e_server.exe
      D:\modelli\qwen35-397b-base.gguf
      --experts D:\modelli\qwen35-397b-00001-of-00006.l2ex
      --cache 24 -b 2048 -t 16 --gpu -c 131072
      --port ${PORT} --name qwen3.5-397b
    ttl: 0
```

- **Il nome della voce e `--name` devono coincidere:** e' il nome del modello
  che i client chiedono.
- **`--gpu` e' facoltativo.** Senza scheda video dedicata il server resta
  sulla CPU.
- **`ttl: 0`** tiene il modello caricato finche' un client non ne chiede un
  altro.
- **`--slots 1`** (meno RAM) va bene se usi un solo client.

**3. Fallo girare da solo.** Il 397B usa gran parte della RAM, e con `--gpu`
anche la scheda video: non puo' stare caricato insieme ad altri modelli
grandi. Con il routing `matrix` di llama-swap, gli si da' un insieme tutto suo:

```yaml
routing:
  router:
    use: matrix
    settings:
      matrix:
        vars:
          l397: qwen3.5-397b
        sets:
          llm2exe: "l397"
```

Senza `routing`, llama-swap tiene caricato un modello alla volta, che va gia'
bene.

**4. Prova:**

```powershell
curl.exe http://localhost:8080/v1/models
curl.exe http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{\"model\":\"qwen3.5-397b\",\"messages\":[{\"role\":\"user\",\"content\":\"Ciao\"}],\"max_tokens\":20}'
```

In PowerShell si scrive `curl.exe`: `curl` da solo e' un altro comando
(`Invoke-WebRequest`). La prima richiesta carica il modello e puo' richiedere
alcuni minuti.

Si puo' provare anche dal browser: nella pagina di llama-swap
(`http://localhost:8080/ui`), il link del modello apre la pagina di chat di
`l2e_server` (`http://localhost:8080/upstream/qwen3.5-397b/`).

**5. In opencode** serve un provider che punta a llama-swap. Se non c'e' gia',
questo e' un `opencode.json` completo:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "llama-swap/qwen3.5-397b",
  "small_model": "llama-swap/qwen3.5-397b-titoli",
  "provider": {
    "llama-swap": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llama-swap",
      "options": {
        "baseURL": "http://localhost:8080/v1",
        "apiKey": "local",
        "timeout": 14400000,
        "headerTimeout": 7200000,
        "chunkTimeout": 3600000
      },
      "models": {
        "qwen3.5-397b": {
          "name": "Qwen3.5 397B-A17B (LLM2EXE)",
          "tool_call": true,
          "limit": { "context": 128000, "output": 16384 }
        },
        "qwen3.5-397b-titoli": {
          "id": "qwen3.5-397b",
          "name": "Qwen3.5 397B titoli (LLM2EXE)",
          "tool_call": false,
          "limit": { "context": 128000, "output": 256 },
          "options": { "chat_template_kwargs": { "enable_thinking": false } }
        }
      }
    }
  }
}
```

Se il provider c'e' gia', basta aggiungere i due modelli sotto `"models"` e
alzare i tre timeout come sopra: con quelli predefiniti opencode interrompe i
prompt lunghi del 397B.

Attenzione ai titoli delle sessioni: opencode li chiede a `small_model`. Se
quello e' un altro modello di llama-swap, ogni titolo fa scaricare il 397B per
caricare l'altro, e poi il contrario. Per questo l'esempio usa come
`small_model` il 397B stesso con il ragionamento spento
(`qwen3.5-397b-titoli`).

**Memoria** (Qwen3.5-397B, `--cache 24 -c 131072 --gpu`, misurata su 64 GB
con GTX 1660 Super):

| Parte | RAM | Note |
|---|---|---|
| GGUF base (pesi non esperti) | 9,8 GB | letto via mmap, resta nella cache dei file di Windows |
| Cache esperti | 24 GB | `--cache`, riservata all'avvio, si riempie con l'uso |
| Contesto (K/V) | 60 KB per token per slot | 7,5 GB per slot a 131.072 token, occupati man mano che la conversazione cresce |
| Buffer GPU e copie di stato | ~1,5 GB | |
| **Totale** | **~35 GB a inizio conversazione, ~45 GB a contesto pieno** | |
| VRAM | 1,5 GB | 0,6 GB attivazioni + 0,9 GB pesi in transito |

Per lasciare piu' RAM agli altri programmi si puo':
- abbassare `--cache`, ma la generazione rallenta: con 16 GB si scende da
  2,6 a 2,1 token/s;
- abbassare `-c`;
- usare `--slots 1`.

**Tempi.**
- **Avvio:** il server e' pronto in circa un secondo. I pesi si leggono
  dall'SSD alla prima richiesta, che con la cache vuota richiede alcuni
  minuti.
- **Velocita':** il prompt va a ~35–46 token/s con `--gpu` (~16 senza), la
  risposta a ~2 token/s.
- **opencode:** in una sessione reale, il prompt iniziale di 10.181 token ha
  richiesto 293 secondi (34,8 token/s), e le richieste successive pochi
  secondi.

### Attention su contesti lunghi

Il nucleo dell'attention lavora a blocchi (stile flash attention): le 8 teste
Q che condividono una testa K/V e piu' token insieme, contro blocchi di 64
posizioni, con softmax "online" ed `exp` vettoriale. In generazione le
posizioni si dividono tra i thread. Con 10.000 token di contesto: prompt da 50
a 95,6 token/s, generazione da 13,9 a 18,5 token/s. `L2E_ATT_REF=1` usa il
nucleo semplice (stesse log-probabilita' a 4 decimali).

## Compilare dai sorgenti

Serve Visual Studio Build Tools 2022, con il carico di lavoro "Sviluppo di
applicazioni desktop con C++" (compilatore `cl`). `build.bat` lo cerca nella
cartella predefinita di Build Tools; con un'altra edizione di Visual Studio va
lanciato dal "Developer PowerShell for VS 2022". Il Vulkan SDK
(https://vulkan.lunarg.com) e' facoltativo. Se c'e', `build.bat` lo trova in
`C:\VulkanSDK` o da `VULKAN_SDK` e compila gli shader: serve solo per
compilare, non per usare i programmi. Senza SDK si ottiene un motore solo CPU.

```powershell
.\build.bat
```

Gli eseguibili finiscono in `build\`. Per il pacchetto della release
(compilazione con GPU, `vcomp140.dll`, licenza e README in
`dist\LLM2EXE-<versione>-win-x64.zip`, piu' il file `.sha256`):

```powershell
.\scripts\release.bat 0.8.1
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
- `src/gpu_vk.c`, `shaders/`: percorso facoltativo con Vulkan
- `src/json.*`: parser e scrittura JSON
- `src/chat.*`: template di chat Qwen3.5/3.6 e lettura di ragionamento e chiamate a strumenti
- `src/tokenizer.*`: tokenizer BPE byte-level con pre-tokenizer qwen35
- `src/unicode_tables.h`: categorie Unicode, generato da `scripts/gen_unicode.py`
- `src/util.*`: fp16, timer, allocazione, PRNG
- `tools/`: inspect, dump, bench, run, tokenize, split (crea il file esperti), server
- `tests/`: test dei kernel e del template di chat
- `scripts/`: verifica in Python

## Licenza

MIT, vedi [LICENSE](LICENSE). I modelli hanno licenze proprie (Qwen3.5 e
Qwen3.6: Apache-2.0); `vcomp140.dll` e' un componente ridistribuibile di
Microsoft Visual C++.

## Ringraziamenti

Il formato GGUF, i tipi di quantizzazione e il forward pass di `qwen35moe` sono
quelli di [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), usato come
riferimento per tutte le verifiche. I modelli sono di Qwen (Alibaba Cloud); la
quantizzazione del 397B e' di [Unsloth](https://huggingface.co/unsloth).
