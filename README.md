# LLM2EXE

**Run Qwen3.5-397B-A17B (244 GB) on a Windows PC with 64 GB of RAM, at
2–2.6 tokens/s — about 5x llama.cpp on the same machine.**

[Italiano](README.it.md) · [Releases](https://github.com/andreaardenti/LLM2EXE/releases) ·
[Converted 397B on Hugging Face](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE)

> **Early-stage project.** LLM2EXE is young and under active development. It
> has been built and tested on a single PC (Ryzen 7 8700G, 64 GB DDR5, NVMe
> SSD, GTX 1660 Super) and supports only one model architecture. Expect rough
> edges; bug reports and test results from other hardware are very welcome.

![Qwen3.5-397B-A17B answering in the LLM2EXE chat page](docs/images/chat-397b.png)

LLM2EXE is an inference engine written in C for Mixture-of-Experts (MoE)
language models in GGUF format, for Windows PCs without a big graphics card.
It runs models larger than RAM: only part of the experts stays in memory, the
rest is read from the SSD when needed.

- **Experts from the SSD.** Expert weights are converted once into a dedicated
  file (`.l2ex`). The engine keeps them in a RAM cache of the size you choose
  and reads ahead the experts the model is about to use (unbuffered
  asynchronous reads, ~6.5 GB/s on NVMe).
- **CPU only, GPU optional.** Runs on the processor alone (AVX2, multiple
  threads). With a dedicated Vulkan GPU, `--gpu` speeds up long prompts.
  Integrated GPUs are never used.
- **OpenAI-compatible server.** `l2e_server` serves `/v1/chat/completions` with
  streaming, tool calls and reasoning, and reuses the already computed prompt
  between requests. Works with clients such as opencode, and with llama-swap.
- **Checked against llama.cpp.** Tokenizer, chat template, weights and outputs
  are compared with llama.cpp (same tokens, same greedy sequences, equivalent
  perplexity).
- **No dependencies.** One executable per tool, plus Microsoft's OpenMP DLL. No
  Python or CUDA to install.

Tested models: `Qwen3.6-35B-A3B` and `Qwen3.5-397B-A17B` (architecture
`qwen35moe`: Gated DeltaNet + hybrid attention, 256 or 512 experts with 8 or
10 active per token).

## Requirements

**System.** Windows 10 or 11, 64-bit.

**CPU.** x86-64 with AVX2 and FMA: Intel since 2013 (Haswell) or AMD since
2015 (Excavator, every Ryzen). On a CPU without them the programs exit with a
message. More cores and faster RAM matter more than clock speed: generation is
limited by memory bandwidth.

**RAM.** The model's non-expert weights, plus the expert cache (`--cache`, at
least two layers), plus the context.

| Model | GGUF Q4 | Non-expert weights | RAM tested | Speed |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | 21.8 GB | 1.6 GB | 64 GB (cache 1.4 to 24 GB) | 11–20 tokens/s |
| Qwen3.5-397B-A17B | 244 GB | 9.8 GB | 64 GB (cache 16 to 40 GB) | 2–2.6 tokens/s |

With the expert file the 35B should also start with 16 GB of RAM and a small
cache, more slowly: not tested.

**Disk.** An NVMe SSD. Experts missing from the cache are read during
computation; on a SATA SSD the 397B drops from ~2 to ~0.2 tokens/s, and an HDD
is not usable. Space:
- the `.l2ex` expert file is about as large as the GGUF;
- with `--base`, base GGUF + `.l2ex` replace the original GGUF, which can then
  be deleted;
- during conversion you need both: ~490 GB for the 397B, ~44 GB for the 35B.
  Downloading the already converted 397B (below) avoids this.

**Graphics card (optional).** A dedicated NVIDIA, AMD or Intel card with an
up-to-date Vulkan 1.3 driver and int8 dot product (`shaderIntegerDotProduct`).
It only speeds up the prompt: with 6 GB of VRAM the 397B goes from 16 to 46
tokens/s. Without a suitable card the engine stays on the CPU.
`test_gpu.exe` tells you whether your card works.

**Models.** GGUF files with architecture `qwen35moe` (Qwen3.5 and Qwen3.6 MoE),
also split into several files. Supported weight types: Q4_K, Q5_K, Q6_K, Q8_0,
F16, BF16, F32 (for example Q4_K_M quantizations). Other architectures are
refused with a message. `l2e_inspect.exe model.gguf` shows a file's
architecture and types.

## Quick start (prebuilt release)

1. Download `LLM2EXE-<version>-win-x64.zip` from the
   [Releases](https://github.com/andreaardenti/LLM2EXE/releases) page and unzip
   it into a folder. Nothing to install. If Windows SmartScreen warns you, it
   is because the executables are not signed.
2. Get a model:
   - **Qwen3.5-397B-A17B, already converted:** download the 7 files from
     [Hugging Face](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE)
     (244 GB) and skip step 3:

     ```powershell
     hf download andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE --local-dir experts
     ```
   - **Any other `qwen35moe` GGUF**, for example Qwen3.6-35B-A3B in Q4_K_M:
     download it and convert it (step 3).
3. Convert the experts (once):

   ```powershell
   mkdir experts
   .\l2e_split.exe model.gguf experts\model.l2ex --base experts\model-base.gguf
   ```

   For a GGUF split into several files, pass the first one
   (`...-00001-of-0000N.gguf`).
4. Ask a question:

   ```powershell
   .\l2e_run.exe experts\model-base.gguf --experts experts\model.l2ex --cache 8 --chat -p "Hi, who are you?" -n 200
   ```

   With the 397B: `--experts experts\qwen35-397b-00001-of-00006.l2ex --cache 24 -t 16`.
5. Start the server for OpenAI clients:

   ```powershell
   .\l2e_server.exe experts\model-base.gguf --experts experts\model.l2ex --cache 8 --port 8091 -c 65536 --name qwen3.6-35b-a3b
   ```

   Open `http://localhost:8091/` in a browser for a simple chat page. Add
   `--gpu` if you have a dedicated graphics card. `-t N` sets the threads:
   usually all logical threads is best. To connect opencode see
   [Using the model with opencode](#using-the-model-with-opencode).

The zip contains:

| File | Use |
|---|---|
| `l2e_run.exe` | Command-line generation, perplexity |
| `l2e_server.exe` | OpenAI-compatible HTTP server with a chat page |
| `l2e_split.exe` | Creates the `.l2ex` expert file and the base GGUF |
| `l2e_inspect.exe` | Metadata and composition of a GGUF |
| `l2e_tokenize.exe` | Tokenizes a text |
| `l2e_bench.exe` | RAM bandwidth and kernel speed |
| `test_kernels.exe`, `test_gpu.exe` | Check CPU and GPU on this machine |
| `vcomp140.dll` | Microsoft OpenMP runtime, keep it next to the exes |
| `opencode.json` | Example configuration for opencode |

## Status

| Phase | Content | Status |
|---|---|---|
| 1 | GGUF reader (mmap), Q4_K / Q6_K / Q8_K kernels, benchmark | done |
| 2 | BPE tokenizer (qwen35 pre-tokenizer), identical to llama.cpp | done |
| 3 | Forward pass (DeltaNet, attention, MoE), compared with llama.cpp | done |
| 4 | Generation and real benchmark | done (greedy) |
| 5 | Experts in a separate file + cache + direct SSD reads | done |
| 6 | OpenAI-compatible server (for opencode) | done |
| 7 | Split GGUFs, Q5_K / Q8_0 kernels, Qwen3.5-397B-A17B | done |
| 8 | Optional GPU (Vulkan) for the prompt: experts and projections | done (397B) |

Not done yet: other architectures, Linux/macOS, GPU for generation, parallel
requests in the server.

## Results: Qwen3.6-35B-A3B (Ryzen 7 8700G, CPU only)

| | LLM2EXE | llama.cpp (build 9553) |
|---|---|---|
| Generation, 16 threads | 18.3 tokens/s | — |
| Generation, 8 threads | 16.3 tokens/s | 19.0 tokens/s |
| Prompt 512 tokens, 16 threads | 77.4 tokens/s | 116.3 tokens/s |
| Prompt 512 tokens, 8 threads | 52.4 tokens/s | 92.0 tokens/s |
| Perplexity (6 chunks of 256) | 3.9321 | 3.9091 ± 0.34 |

Prompt measured with `-b 512 --max-prompt 512` (like `llama-bench -p 512`).
`l2e_run` defaults to 8 threads; `-t 16` also uses SMT. When the model fits in
RAM llama.cpp is still faster; LLM2EXE's strength is models that do not fit.

## Experts from the SSD (phase 5)

The experts (20.2 of the model's 21.8 GB) are copied once into a separate file,
one 4096-byte-aligned record per expert (gate, up and down side by side):

```powershell
.\build\l2e_split.exe model.gguf experts\model.l2ex [--base experts\model-base.gguf]
.\build\l2e_run.exe model.gguf -f prompt.txt --chat --experts experts\model.l2ex --cache 8
```

Only a `--cache` GB cache of experts stays in RAM; missing ones are read from
the SSD with unbuffered asynchronous reads (many requests queued together,
~6.5 GB/s).

- **Generation:** once a layer's experts are chosen, the next layer's router
  applied to the current state predicts most of them; the read starts at once
  (`--prefetch 8`) and overlaps the computation.
- **Prompt:** same idea for every token of the batch; the union of their likely
  experts is read ahead. From ~200 tokens up that is practically the whole
  layer, which is then read in full without computing the prediction.
- `--warm` fills the cache at startup with a sequential read.
- The minimum cache is two layers (~1.4 GB).

The output is bit-for-bit identical to the model fully in RAM (same top-10 and
log-probabilities, PPL 3.9321).

Generation, 16 threads, 128 tokens (empty cache at start):

| Expert cache | Experts found in RAM | Read from SSD | tokens/s |
|---|---|---|---|
| minimum (1.4 GB) | 84 % | 51 GB | 11.5 |
| 2 GB | 87 % | 42 GB | 12.3 |
| 4 GB | 91 % | 26 GB | 13.9 |
| 8 GB | 95 % | 13 GB | 15.8 |
| 16 GB | 97 % | 6 GB | 17.5 |
| 24 GB + `--warm` | 99 % | 1 GB | 19.6 |
| whole model via mmap | — | — | 18.2–19.0 |

Prompt of 512 tokens, 16 threads: **~88–92 tokens/s with any cache size**,
against ~82 for the whole model via mmap: reads are hidden behind computation,
and products over experts contiguous in memory are faster.

## A model larger than RAM: Qwen3.5-397B-A17B

Unsloth's Q4_K_M with imatrix, 6 GGUF files, 244 GB in total, on 64 GB of RAM.
60 layers, 512 experts with 10 active per token. Experts are Q4_K (gate, up)
and Q5_K (down); everything else is Q8_0.

The converted files are on
[Hugging Face](https://huggingface.co/andrea-ardenti/Qwen3.5-397B-A17B-LLM2EXE).
To convert it yourself:

```powershell
.\l2e_split.exe <path>\Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf experts\qwen35-397b.l2ex --base experts\qwen35-397b-base.gguf --part-size 45
.\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 -t 16 --name qwen3.5-397b
```

- The GGUF is opened from its first part; the others are found automatically.
- Converting the experts takes about 14 minutes and writes 233.5 GB, one
  7.25 MB record per expert.
- `--base` also writes a 10.6 GB **base GGUF** with metadata, tokenizer and the
  non-expert weights. Base + `.l2ex` are all you need; the original GGUF is no
  longer used.
- The base is a standard GGUF: llama.cpp's `gguf` library reads it and its 918
  tensors are identical to the original. It records the size of the source GGUF
  (`l2e.source_size`), so a `.l2ex` from another model is refused.
- With the base the output is bit-for-bit identical to the original GGUF.
- `--no-experts` writes only the base, if the `.l2ex` already exists.
- Without `--experts` the base gives a clear error instead of running without
  experts.

### Expert files in several parts

Many download sites (Hugging Face, for example) limit the size of a single
file. `--part-size GB` splits the `.l2ex` into parts of at most GB gigabytes
(10^9 bytes), named like split GGUFs:

```powershell
# directly from the GGUF
.\l2e_split.exe model.gguf experts\model.l2ex --base experts\model-base.gguf --part-size 45
# from an existing .l2ex (no original GGUF needed)
.\l2e_split.exe experts\model.l2ex parts\model.l2ex --part-size 45
# join the parts back into one file
.\l2e_split.exe parts\model-00001-of-00006.l2ex experts\model.l2ex --part-size 0
```

- **Use:** pass the first part to `--experts`
  (`model-00001-of-0000N.l2ex`); the others are found in the same folder.
- **Content:** the parts hold the same data as the single file, cut between
  experts. Reading them is as fast as the single file, and joined back they
  give a byte-for-byte identical file.
- **Startup checks:** the engine checks that all parts are present, come from
  the same file and none is truncated (an interrupted download, for example),
  and says which part is missing or wrong.

### Verification

- Q5_K and Q8_0 dequantization is identical to llama.cpp's `gguf` library,
  also on parts 2–6 of the file.
- Greedy generation gives the same sequences as llama.cpp on 5 prompts out of
  5. Log-probability differences are of the same order as with the 35B.
- Perplexity on the same text: 7.17, against 9.21 for the 35B.

### Speed (16 threads)

| | LLM2EXE | llama.cpp (mmap, 8 threads) |
|---|---|---|
| Generation, cache 16 GB | 2.1 tokens/s | 0.46 tokens/s |
| Generation, cache 32 GB | 2.4 tokens/s | |
| Generation, cache 40 GB | 2.6 tokens/s | |
| Prompt 2048 tokens (`-b 2048`), CPU | 16.8 tokens/s | |
| Prompt 2048 tokens, `--gpu`, cache 24 GB | 45.7 tokens/s | |

**Generation.** About 89 % of the experts are already in the cache. The
ceiling is RAM bandwidth: each token reads ~9.5 GB of non-expert weights and
~4.3 GB of experts, which limits generation to ~3.3 tokens/s even with no SSD
waits.

**Prompt.** Limited by computation, with 17 billion active parameters per
token. Each batch uses almost every expert of every layer, so larger batches
(`-b 2048`) re-read the expert file fewer times.

## GPU for the prompt (phase 8, Vulkan)

Optional: `--gpu` (in `l2e_run` and `l2e_server`) uses a dedicated graphics
card for prompt batches of at least 256 tokens (`--gpu-min N`). Generation
stays on the CPU. GPUs integrated in the processor are never used: they share
RAM and bandwidth with the CPU. The engine silently stays CPU-only if:
- there is no dedicated card;
- there is no Vulkan driver;
- the program was built without the Vulkan SDK.

```powershell
.\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 --gpu --name qwen3.5-397b
```

How it works (it currently needs the `--experts` file):
- **MoE experts.** Weights go from the RAM cache to the GPU in groups of 64. The
  PCIe copy uses the dedicated transfer queue, in parallel with computation.
- **CPU/GPU split.** The GPU pays for PCIe, a fixed cost per expert; the CPU
  pays for computation, which grows with the tokens. Experts with fewer tokens
  go to the CPU; how many is decided per layer from measured timings, so that
  CPU and GPU finish together.
- **Mixer projections.** DeltaNet and attention projections (Q8_0) run on the
  GPU.
- **Shaders.** The products use 8-bit integers (`dotPacked4x8EXT`, Vulkan 1.3),
  with activations quantized to int8 in blocks of 32.
- **Prerequisites.** A dedicated card with Vulkan 1.3, int8 dot product and
  timeline semaphores. Tested: GTX 1660 Super. `test_gpu.exe` checks the
  shaders against the CPU.

Qwen3.5-397B-A17B, 2048-token prompt (`-b 2048`), GTX 1660 Super 6 GB:

| | tokens/s |
|---|---|
| CPU only, cache 40 GB | 16.2 |
| `--gpu`, cache 40 GB | 28.1 |
| `--gpu`, cache 24 GB | 45.7 |

- **Expert cache.** With `--gpu` a smaller cache is better (24 GB out of 64 GB
  of RAM). With 40 GB Windows evicts parts of the base GGUF from RAM, and they
  are then re-read from the SSD during computation.
- **Accuracy.** Against a double-precision recomputation with dequantized
  weights, the expert sum on the GPU has a mean error of 0.9 %, against 1.7 %
  on the CPU (int8 blocks of 32 are finer than Q8_K blocks of 256). Perplexity
  on 2 chunks of 2048 tokens is 4.41 on the GPU and 4.38 on the CPU:
  quantization noise, not an error.
- **Diagnostics.**
  - `L2E_GPU_LOG=1` prints the CPU/GPU split of each layer.
  - `L2E_MOE_CHECK=1` runs the double-precision comparison.
  - `L2E_GPU_PROJ=0` keeps the projections on the CPU.

## Server (phase 6)

```powershell
.\l2e_server.exe model.gguf --port 8091 -c 65536 --name qwen3.6-35b-a3b
# with experts from the SSD:
.\l2e_server.exe model.gguf --port 8091 -c 65536 --experts experts\model.l2ex --cache 8
```

OpenAI-compatible API: `GET /v1/models`, `POST /v1/chat/completions` (SSE
streaming or single response, `tools` / `tool_calls`, `reasoning_content`,
`chat_template_kwargs.enable_thinking`, `temperature`, `top_p`, `top_k`,
`min_p`, `presence_penalty`, `max_tokens`, `seed`,
`stream_options.include_usage`). `GET /health` says whether the server is
ready. The server listens on `127.0.0.1` only unless you pass `--host`.

Opening the server address in a browser (for example `http://localhost:8091/`)
gives a simple chat page with streaming, a reasoning switch, and the waiting
time and speed of each answer.

- **Template:** the GGUF's Jinja template rewritten in C (`src/chat.c`);
  identical to llama-server on 9 cases (`scripts\compare_template.py`),
  including tool loops and Unicode text. The Qwen3.5 and Qwen3.6 variants
  differ only in how non-string parameters are written (`True`/`None` against
  `true`/`null`): the server picks it by reading the GGUF's template.
- **Tool calls:** the model writes `<tool_call><function=...><parameter=...>`;
  the server turns them into OpenAI `tool_calls`, with parameter types taken
  from the tool's schema.
- **Prompt reuse:** each request restarts from the longest point already
  computed. DeltaNet states cannot be rewound, so a copy (63 MB) is saved at the
  end of the system prompt and at the start of each answer. `--slots 2`
  (default) keeps two conversations, so the main one and opencode's short
  requests (titles) do not evict each other.
- Requests are served one at a time.

### Using the model with opencode

[opencode](https://opencode.ai) talks to `l2e_server` like any
OpenAI-compatible server. You need the server running and an `opencode.json`
that describes it.

**1. Start the server** in a PowerShell terminal and leave it open. `--name` is
the model name opencode will request.

```powershell
# Qwen3.6-35B-A3B, 64k context
.\l2e_server.exe experts\qwen36-35b-base.gguf --experts experts\qwen36-35b.l2ex --cache 8 -c 65536 --port 8091 --name qwen3.6-35b-a3b

# Qwen3.5-397B-A17B, 128k context, with a dedicated graphics card
.\l2e_server.exe experts\qwen35-397b-base.gguf --experts experts\qwen35-397b-00001-of-00006.l2ex --cache 24 -b 2048 -t 16 --gpu -c 131072 --port 8091 --name qwen3.5-397b
```

The server is ready when it prints `[in ascolto su http://127.0.0.1:8091/v1 ...]`
("listening on"; the console messages are in Italian). Test it with
`curl.exe http://localhost:8091/v1/models`.

**2. Configure opencode.** Create an `opencode.json` with this content:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "llm2exe/qwen3.5-397b",
  "small_model": "llm2exe/qwen3.5-397b-titles",
  "provider": {
    "llm2exe": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "LLM2EXE (local)",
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
        "qwen3.5-397b-titles": {
          "id": "qwen3.5-397b",
          "name": "Qwen3.5 397B titles (LLM2EXE)",
          "tool_call": false,
          "limit": { "context": 128000, "output": 256 },
          "options": { "chat_template_kwargs": { "enable_thinking": false } }
        }
      }
    }
  }
}
```

For the 35B, replace `qwen3.5-397b` with `qwen3.6-35b-a3b` (model names,
`model` and `small_model`) and `context` with `65536`. The same file with both
models is in [examples/opencode.json](examples/opencode.json) and in the
release zip.

Where to put it:
- **one project only:** in the project folder, as `opencode.json`;
- **all projects:** add the `"llm2exe"` block inside `"provider"` in opencode's
  global configuration: `~/.config/opencode/opencode.json` on Linux, macOS and
  WSL, or `%USERPROFILE%\.config\opencode\opencode.json` on Windows.

In the file:
- `model` is the default model for sessions. The name after `llm2exe/` must be
  the one given to the server with `--name`.
- `small_model` is used by opencode for session titles. It is the same model
  with reasoning off, so it answers immediately; the server keeps it in a
  separate slot (`--slots 2`) so the conversation's computed prompt is not
  lost.
- `limit.context` must be at most the server's `-c`.
- The timeouts are in milliseconds and very high. With the 397B the first
  answer can take minutes, and with the defaults opencode aborts the request.

**3. Start opencode in the project folder:**

```powershell
cd C:\path\to\project
opencode          # terminal interface
opencode web      # browser interface
```

With `opencode web` open the page it prints, for example
`http://127.0.0.1:4096`. If the configuration is per project, add that folder
with **Projects → Add project**, then open a **New session**. The model is
shown next to the prompt box; to change it type `/model` and choose
"Qwen3.5 397B-A17B (LLM2EXE)" or "Qwen3.6 35B-A3B (LLM2EXE)".

**If opencode runs in WSL and the server on Windows**, `localhost` only works
with WSL's `mirrored` networking. To enable it add to
`%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
networkingMode=mirrored
```

then run `wsl --shutdown`. Without `mirrored`, put Windows' IP address as seen
from WSL in `baseURL` instead of `localhost`.

**Timings.** opencode sends about 10,000 tokens of instructions with every new
session.

| Model | First answer | Following requests | Generation |
|---|---|---|---|
| 35B | ~2 minutes | a few seconds | ~17 tokens/s |
| 397B with `--gpu` | ~4–5 minutes | a few seconds | ~2 tokens/s |
| 397B CPU only | ~10 minutes | a few seconds | ~2 tokens/s |

Following requests are fast because the server reuses the prompt.
`scripts\test_server.py` tests the main requests (also against llama-server).

### Using the model with llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) starts and stops model
servers automatically when a client asks for them. With one entry in its
`config.yaml`, the 397B becomes one of the models opencode (or any OpenAI
client) can pick, without starting `l2e_server` by hand. `l2e_server` has what
llama-swap needs: the port is set with `--port` (so `${PORT}` works), and it
answers `/health` and `/v1/models`.

**1. Put the exes in a fixed folder**, for example `C:\llm\llm2exe`, by
unzipping the release. If you build from source, copy the exes out of
`build\`: while llama-swap keeps the server running the exe in `build\` cannot
be overwritten and the build fails.

**2. Add the model to llama-swap's `config.yaml`** (adjust the paths):

```yaml
models:
  "qwen3.5-397b":
    name: "Qwen3.5 397B-A17B (LLM2EXE)"
    cmd: >
      C:\llm\llm2exe\l2e_server.exe
      D:\models\qwen35-397b\qwen35-397b-base.gguf
      --experts D:\models\qwen35-397b\qwen35-397b-00001-of-00006.l2ex
      --cache 24 -b 2048 -t 16 --gpu -c 131072
      --port ${PORT} --name qwen3.5-397b
    ttl: 0
```

- **The entry name and `--name` must match:** it is the model name clients
  request.
- **`--gpu` is optional.** Without a dedicated card the server stays on the CPU.
- **`ttl: 0`** keeps the model loaded until a client asks for another one.
- **`--slots 1`** (less RAM) is fine if you use a single client.

**3. Run it alone.** The 397B uses most of the RAM, and with `--gpu` the
graphics card too: it cannot stay loaded together with other large models.
With llama-swap's `matrix` routing, give it a set of its own:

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

Without `routing`, llama-swap keeps one model loaded at a time, which is fine.

**4. Test it:**

```powershell
curl.exe http://localhost:8080/v1/models
curl.exe http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{\"model\":\"qwen3.5-397b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":20}'
```

In PowerShell write `curl.exe`: plain `curl` is a different command
(`Invoke-WebRequest`). The first request loads the model and can take a few
minutes. You can also use the browser: in llama-swap's page
(`http://localhost:8080/ui`) the model link opens the chat page of
`l2e_server` (`http://localhost:8080/upstream/qwen3.5-397b/`).

**5. In opencode** you need a provider pointing at llama-swap: use the
`opencode.json` above with provider name `llama-swap`, `baseURL`
`http://localhost:8080/v1` and `model` / `small_model` prefixed with
`llama-swap/`. If the provider already exists, add the two models under
`"models"` and raise the three timeouts as above: with the defaults opencode
aborts the 397B's long prompts.

Watch out for session titles: opencode requests them from `small_model`. If
that is another llama-swap model, every title unloads the 397B to load the
other one, and back. That is why the example uses the 397B itself with
reasoning off as `small_model`.

**Memory** (Qwen3.5-397B, `--cache 24 -c 131072 --gpu`, measured on 64 GB with a
GTX 1660 Super):

| Part | RAM | Notes |
|---|---|---|
| Base GGUF (non-expert weights) | 9.8 GB | read via mmap, stays in Windows' file cache |
| Expert cache | 24 GB | `--cache`, reserved at startup, fills with use |
| Context (K/V) | 60 KB per token per slot | 7.5 GB per slot at 131,072 tokens, used as the conversation grows |
| GPU buffers and state copies | ~1.5 GB | |
| **Total** | **~35 GB at the start of a conversation, ~45 GB at full context** | |
| VRAM | 1.5 GB | 0.6 GB activations + 0.9 GB weights in transit |

To leave more RAM to other programs: lower `--cache` (generation slows: with
16 GB it drops from 2.6 to 2.1 tokens/s), lower `-c`, or use `--slots 1`.

**Startup:** the server is ready in about a second. Weights are read from the
SSD on the first request, which with an empty cache takes a few minutes.

### Attention on long contexts

The attention kernel works in blocks (flash-attention style): the 8 Q heads
that share a K/V head and several tokens together, against blocks of 64
positions, with an "online" softmax and vectorized `exp`. In generation the
positions are split across threads. With 10,000 tokens of context: prompt from
50 to 95.6 tokens/s, generation from 13.9 to 18.5 tokens/s. `L2E_ATT_REF=1`
uses the simple kernel (same log-probabilities to 4 decimals).

## Building from source

You need Visual Studio Build Tools 2022 with the "Desktop development with C++"
workload (`cl` compiler). `build.bat` looks for it in the default Build Tools
folder; with another Visual Studio edition, run it from the "Developer
PowerShell for VS 2022". The Vulkan SDK (https://vulkan.lunarg.com) is
optional: if present, `build.bat` finds it in `C:\VulkanSDK` or through
`VULKAN_SDK` and compiles the shaders. It is only needed to build, not to run
the programs. Without the SDK you get a CPU-only engine.

```powershell
.\build.bat
```

The executables end up in `build\`. To build the release package (GPU build,
`vcomp140.dll`, license and README in `dist\LLM2EXE-<version>-win-x64.zip`,
plus the `.sha256` file):

```powershell
.\scripts\release.bat 0.8.1
```

Console messages and source comments are in Italian.

## Tools

```powershell
.\build\l2e_inspect.exe model.gguf        # metadata and byte breakdown
.\build\test_kernels.exe model.gguf       # kernel tests
.\build\l2e_bench.exe model.gguf 4 8 16   # RAM bandwidth and simulated token
.\.venv\Scripts\python.exe scripts\verify_dequant.py model.gguf   # comparison with the gguf library
.\build\l2e_run.exe model.gguf -f prompt.txt --chat -n 200   # generate text
.\build\l2e_run.exe model.gguf -f text.txt --ppl 256 --chunks 6   # perplexity
.\.venv\Scripts\python.exe scripts\compare_llama.py model.gguf <llama.cpp bin>   # step-by-step comparison
.\build\l2e_tokenize.exe model.gguf -f text.txt [--decode] [--roundtrip] [--bench N]
.\.venv\Scripts\python.exe scripts\verify_tokenizer.py model.gguf <path>\llama-tokenize.exe
```

Pass text to tokenize with `-f` (UTF-8 file): with `-p` from PowerShell,
non-ASCII characters arrive in the Windows code page, not UTF-8.

Environment variables:
- `L2E_EXACT=1`: every product uses float dequantized weights and unquantized
  activations (slow; measures quantization noise).
- `L2E_PROF=1`: time per sub-phase (projections, recurrence, experts...).
- `L2E_AVX512=1`: uses the AVX-512 VNNI kernels (`src/quant_avx512.c`).
  Correct, but slower than AVX2 on the 8700G (prompt 66 against 78 tokens/s),
  so off by default.

## Layout

- `src/gguf.*`: GGUF reading via mmap (also split files)
- `src/quant.*`: (de)quantization and dot products, reference and AVX2 versions
- `src/model.*`: qwen35moe forward pass (gated attention, Gated DeltaNet, MoE)
- `src/expert_store.*`: expert file, LRU cache, asynchronous SSD reads, prefetch
- `src/gpu_vk.c`, `shaders/`: optional Vulkan path
- `src/json.*`: JSON parser and writer
- `src/chat.*`: Qwen3.5/3.6 chat template, parsing of reasoning and tool calls
- `src/tokenizer.*`: byte-level BPE tokenizer with the qwen35 pre-tokenizer
- `src/unicode_tables.h`: Unicode categories, generated by `scripts/gen_unicode.py`
- `src/util.*`: fp16, timer, allocation, PRNG, CPU check
- `tools/`: inspect, dump, bench, run, tokenize, split (creates the expert file), server
- `tests/`: kernel, GPU and chat template tests
- `scripts/`: Python verification, release packaging

## License

MIT, see [LICENSE](LICENSE). Models have their own licenses (Qwen3.5 and
Qwen3.6: Apache-2.0); `vcomp140.dll` is a redistributable component of
Microsoft Visual C++.

## Acknowledgements

The GGUF format, the quantization types and the `qwen35moe` forward pass are
those of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), used as the
reference for every verification. The models are by Qwen (Alibaba Cloud); the
397B quantization is by [Unsloth](https://huggingface.co/unsloth).
