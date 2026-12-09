---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE
base_model: Qwen/Qwen3.5-397B-A17B
base_model_relation: quantized
pipeline_tag: text-generation
language:
  - en
  - it
tags:
  - llm2exe
  - gguf
  - mixture-of-experts
  - moe
  - qwen3.5
  - q4_k_m
  - cpu-inference
  - ssd-offload
---

# Qwen3.5-397B-A17B for LLM2EXE (Q4_K_M)

These files run **Qwen3.5-397B-A17B** (244 GB in Q4_K_M) on an ordinary
Windows PC with **64 GB of RAM**, at **2–2.6 tokens/s**, using
[LLM2EXE](https://github.com/andreaardenti/LLM2EXE). LLM2EXE is an inference
engine written in C for Mixture-of-Experts models: it keeps only part of the
experts in RAM and reads the others from the SSD when they are needed.

- **Engine and instructions:** https://github.com/andreaardenti/LLM2EXE
- **Prebuilt programs (Windows x64):** https://github.com/andreaardenti/LLM2EXE/releases

> **Early-stage project.** LLM2EXE is young and under active development. It
> has been tested on a single PC (Ryzen 7 8700G, 64 GB DDR5, NVMe SSD,
> GTX 1660 Super). Bug reports and results from other hardware are very
> welcome on [GitHub](https://github.com/andreaardenti/LLM2EXE/issues).

![Qwen3.5-397B-A17B answering in the LLM2EXE chat page](chat-397b.png)

The files are already converted to LLM2EXE's format, so you do not need the
original GGUF or `l2e_split`:
- no conversion (about 15 minutes saved);
- 244 GB of free disk space instead of about 490 (original GGUF plus converted
  files).

## Files

| File | Size | Content |
|---|---|---|
| `qwen35-397b-base.gguf` | 10.55 GB | "Base" GGUF: metadata, tokenizer, chat template and non-expert weights (attention, DeltaNet, shared expert), Q8_0 |
| `qwen35-397b-00001-of-00006.l2ex` | 45.00 GB | MoE experts, part 1 of 6 |
| `qwen35-397b-00002-of-00006.l2ex` | 45.00 GB | part 2 |
| `qwen35-397b-00003-of-00006.l2ex` | 45.00 GB | part 3 |
| `qwen35-397b-00004-of-00006.l2ex` | 45.00 GB | part 4 |
| `qwen35-397b-00005-of-00006.l2ex` | 45.00 GB | part 5 |
| `qwen35-397b-00006-of-00006.l2ex` | 8.55 GB | part 6 |

You need all 7, in the same folder. The base GGUF alone is not enough: the
experts are only in the `.l2ex` files, and it is not usable with llama.cpp or
other engines.

**Origin.** The weights are those of
[Unsloth's Q4_K_M quantization](https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF)
with imatrix: experts in Q4_K (gate, up) and Q5_K (down), everything else in
Q8_0. `l2e_split` copies the weights without changing them, so the results are
the same as with the original GGUF.

## Requirements

- **System and CPU:** Windows 10/11 64-bit, a CPU with AVX2 and FMA (Intel
  since 2013, any AMD Ryzen).
- **RAM:** 64 GB recommended. The engine uses about 35 GB at the start of a
  conversation and about 45 GB with 128k tokens of context, with `--cache 24`.
- **Disk:** an **NVMe** SSD with 244 GB free. On a SATA SSD generation drops
  from ~2 to ~0.2 tokens/s, because experts are read during computation.
- **Graphics card (optional):** a dedicated card with Vulkan 1.3 speeds up
  prompt processing (from ~16 to ~46 tokens/s with a GTX 1660 Super 6 GB).

## Download

```powershell
hf download andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE --local-dir C:\models\qwen35-397b
```

(`hf` is Hugging Face's command-line tool, `pip install -U huggingface_hub`;
you can also download the files from the "Files" tab.) If a download stops,
run the same command again and it resumes. If a part is incomplete, LLM2EXE
says which one at startup.

## Use

With the exes from the [LLM2EXE release](https://github.com/andreaardenti/LLM2EXE/releases)
unzipped in a folder:

```powershell
# single question
.\l2e_run.exe C:\models\qwen35-397b\qwen35-397b-base.gguf --experts C:\models\qwen35-397b\qwen35-397b-00001-of-00006.l2ex --cache 24 -t 16 --chat -p "Hi, who are you?" -n 200

# OpenAI-compatible server (opencode, llama-swap, ...), 128k context, with a graphics card
.\l2e_server.exe C:\models\qwen35-397b\qwen35-397b-base.gguf --experts C:\models\qwen35-397b\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 -t 16 --gpu -c 131072 --port 8091 --name qwen3.5-397b
```

- Pass the **first part** to `--experts`: the others are found automatically.
- Open `http://localhost:8091/` in a browser for a simple chat page.
- Guides for [opencode](https://github.com/andreaardenti/LLM2EXE#using-the-model-with-opencode)
  and [llama-swap](https://github.com/andreaardenti/LLM2EXE#using-the-model-with-llama-swap)
  are in the engine's README.

## Performance

Ryzen 7 8700G, 64 GB DDR5, NVMe SSD, GTX 1660 Super 6 GB, 16 threads.

| | tokens/s |
|---|---|
| Generation, 16 GB expert cache | 2.1 |
| Generation, 40 GB expert cache | 2.6 |
| Prompt 2048 tokens, CPU only | 16.2 |
| Prompt 2048 tokens, `--gpu` and 24 GB cache | 45.7 |
| llama.cpp on the same PC (GGUF via mmap, 8 threads), generation | 0.46 |

With opencode the first prompt (about 10,000 tokens of instructions) takes
about 5 minutes with `--gpu`. Following requests reuse the computed prompt and
start in a few seconds.

## Verification

- **Against llama.cpp:** greedy generation gives the same sequences on 5
  prompts out of 5.
- **Against the original GGUF:** with the base GGUF and the expert file the
  output is bit-for-bit identical.
- **Split into parts:** the 6 parts were compared byte for byte with the
  single expert file; the engine produces identical tokens and
  log-probabilities with them.

## License and credits

- **Model:** [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
  by Qwen (Alibaba Cloud), Apache-2.0 license.
- **Quantization:** Q4_K_M with imatrix by
  [Unsloth](https://huggingface.co/unsloth/Qwen3.5-397B-A17B-GGUF).
- **Conversion:** done with [LLM2EXE](https://github.com/andreaardenti/LLM2EXE)
  (MIT license), which builds on the format and quantization types of
  [llama.cpp](https://github.com/ggml-org/llama.cpp).
