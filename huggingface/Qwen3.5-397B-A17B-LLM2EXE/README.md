---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE
base_model: Qwen/Qwen3.5-397B-A17B
base_model_relation: quantized
pipeline_tag: text-generation
language:
  - it
  - en
tags:
  - llm2exe
  - gguf
  - mixture-of-experts
  - moe
  - qwen3.5
  - q4_k_m
  - cpu-inference
---

# Qwen3.5-397B-A17B per LLM2EXE (Q4_K_M)

Questi file servono a far girare **Qwen3.5-397B-A17B** (244 GB in Q4_K_M) su un normale
PC Windows con **64 GB di RAM**, usando
[LLM2EXE](https://github.com/andreaardenti/LLM2EXE). LLM2EXE e' un motore di
inferenza in C per modelli Mixture-of-Experts che tiene in RAM solo una parte
degli esperti e legge gli altri dall'SSD quando servono.

Sono gia' convertiti nel formato di LLM2EXE: non serve scaricare il GGUF
originale ne' convertirlo con `l2e_split`. In questo modo:
- si evitano circa 15 minuti di conversione;
- bastano 244 GB liberi su disco invece di circa 490 (GGUF originale piu' file convertiti).

- **Motore e istruzioni:** https://github.com/andreaardenti/LLM2EXE
- **Programmi gia' compilati (Windows x64):** https://github.com/andreaardenti/LLM2EXE/releases

## File

| File | Dimensione | Contenuto |
|---|---|---|
| `qwen35-397b-base.gguf` | 10,55 GB | GGUF "base": metadati, tokenizer, template di chat e pesi non esperti (attention, DeltaNet, esperto condiviso), Q8_0 |
| `qwen35-397b-00001-of-00006.l2ex` | 45,00 GB | esperti MoE, parte 1 di 6 |
| `qwen35-397b-00002-of-00006.l2ex` | 45,00 GB | parte 2 |
| `qwen35-397b-00003-of-00006.l2ex` | 45,00 GB | parte 3 |
| `qwen35-397b-00004-of-00006.l2ex` | 45,00 GB | parte 4 |
| `qwen35-397b-00005-of-00006.l2ex` | 45,00 GB | parte 5 |
| `qwen35-397b-00006-of-00006.l2ex` | 8,55 GB | parte 6 |

Servono tutti e 7, nella stessa cartella. Il GGUF base da solo non basta: gli
esperti sono solo nei file `.l2ex`.

**Origine.** I pesi sono quelli della quantizzazione **Q4_K_M di
[Unsloth](https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF)**, con
imatrix: esperti in Q4_K (gate, up) e Q5_K (down), il resto in Q8_0. La
conversione con `l2e_split` copia i pesi senza modificarli, quindi i risultati
sono gli stessi del GGUF originale.

## Requisiti

- **Sistema e processore:** Windows 10/11 a 64 bit, CPU con AVX2 e FMA (Intel
  dal 2013, AMD Ryzen).
- **RAM:** 64 GB consigliati. Il motore ne usa circa 35 GB a inizio
  conversazione e circa 45 GB con 128k token di contesto, con `--cache 24`.
- **Disco:** SSD **NVMe** con 244 GB liberi. Su un SSD SATA la generazione
  scende da ~2 a ~0,2 token/s, perche' gli esperti si leggono durante il
  calcolo.
- **Scheda video (facoltativa):** una scheda dedicata con Vulkan 1.3 accelera
  la lettura dei prompt (da ~16 a ~46 token/s con una GTX 1660 Super 6 GB).

## Scaricare

```powershell
hf download andreaardenti/Qwen3.5-397B-A17B-LLM2EXE --local-dir C:\modelli\qwen35-397b
```

(`hf` e' il programma a riga di comando di Hugging Face; in alternativa si
scaricano i file dalla scheda "Files" di questa pagina.) Se un download si
interrompe, si rilancia lo stesso comando e riprende da dove era rimasto. Se
una parte e' incompleta, LLM2EXE lo segnala all'avvio dicendo quale.

## Usare

Con gli exe della [release di LLM2EXE](https://github.com/andreaardenti/LLM2EXE/releases)
scompattati in una cartella:

```powershell
# domanda singola
.\l2e_run.exe C:\modelli\qwen35-397b\qwen35-397b-base.gguf --experts C:\modelli\qwen35-397b\qwen35-397b-00001-of-00006.l2ex --cache 24 -t 16 --chat -p "Ciao, chi sei?" -n 200

# server compatibile OpenAI (opencode, llama-swap, ...), contesto 128k, con scheda video
.\l2e_server.exe C:\modelli\qwen35-397b\qwen35-397b-base.gguf --experts C:\modelli\qwen35-397b\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 -t 16 --gpu -c 131072 --port 8091 --name qwen3.5-397b
```

- A `--experts` si passa la **prima parte**: le altre si trovano da sole.
- Aprendo `http://localhost:8091/` nel browser si ottiene una semplice pagina
  di chat.
- Le guide per [opencode](https://github.com/andreaardenti/LLM2EXE#usare-il-modello-con-opencode)
  e [llama-swap](https://github.com/andreaardenti/LLM2EXE#usare-il-modello-con-llama-swap)
  sono nel README del motore.

## Prestazioni

Ryzen 7 8700G, 64 GB DDR5, SSD NVMe, GTX 1660 Super 6 GB, 16 thread.

| | token/s |
|---|---|
| Generazione, cache esperti 16 GB | 2,1 |
| Generazione, cache esperti 40 GB | 2,6 |
| Prompt 2048 token, solo CPU | 16,2 |
| Prompt 2048 token, `--gpu` e cache 24 GB | 45,7 |
| llama.cpp sullo stesso PC (GGUF via mmap, 8 thread), generazione | 0,46 |

Con opencode, il primo prompt (circa 10.000 token di istruzioni) richiede circa
5 minuti con `--gpu`. Le richieste successive riusano il prompt gia' calcolato
e partono in pochi secondi.

## Verifiche

- **Contro llama.cpp:** la generazione greedy da' le stesse sequenze su 5 prompt
  su 5.
- **Contro il GGUF originale:** con il GGUF base e il file esperti l'uscita e'
  identica bit per bit.
- **Divisione in parti:** le 6 parti sono state confrontate byte per byte con
  il file esperti unico. Il motore le usa con token e log-probabilita'
  identici.

## Licenza e crediti

- **Modello:** [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
  di Qwen (Alibaba Cloud), licenza Apache-2.0.
- **Quantizzazione:** Q4_K_M con imatrix di
  [Unsloth](https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF).
- **Conversione:** fatta con [LLM2EXE](https://github.com/andreaardenti/LLM2EXE)
  (licenza MIT), che si basa su formato e tipi di quantizzazione di
  [llama.cpp](https://github.com/ggml-org/llama.cpp).
