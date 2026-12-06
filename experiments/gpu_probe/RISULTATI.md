# Prova GPU: GTX 1660 Super (6 GB) sul 397B

Prova separata dal motore (`gpu_probe.cu`, `gemm_peak.cu`, CUDA 12.9), 2026-12-06.
La GPU e' sullo slot dell'8700G: PCIe **Gen3 x8**. Il limite e' fisico (l'8700G
da' 8 linee alla scheda video, la 1660 e' Gen3), non un'impostazione del BIOS.
Durante la prova il monitor era collegato alla 1660: VRAM libera 4,07 GB su 6.

## Trasferimenti

| | GB/s |
|---|---|
| RAM -> GPU, memoria bloccata, blocchi da 7,25 MB (un esperto) | 6,64 |
| RAM -> GPU, memoria bloccata, blocchi da 64 MB | 6,67 |
| RAM -> GPU, memoria normale | 6,58 |
| SSD da solo (file .l2ex, letture dirette) | 6,87 |
| SSD -> RAM -> GPU insieme | 6,11 |

## Calcolo

Picco di cuBLAS su 4096x4096x4096:

| | TFLOPS |
|---|---|
| fp32 | 5,22 |
| fp16 (accumulo fp32 o fp16) | ~0,6, perche' la serie GTX 16 non ha tensor core |
| int8 (accumulo int32) | 19,7 |

La dequantizzazione Q4_K / Q8_0 sulla GPU, in fp32, da' valori identici a
quelli di `src/quant.c` (differenza 0).

Un layer MoE intero del 397B (512 esperti, gate + up + down) per un blocco di
prompt, con dequantizzazione e prodotto fp32 sulla GPU:

| Blocco | Token per esperto | ms per layer |
|---|---|---|
| 512 | 10 | 371 |
| 2048 | 40 | 504 |
| 4096 | 80 | 682 |
| 8192 | 160 | 1020 |

Trasferire gli esperti di un layer (3,7 GB) costa ~0,6 s.

## Stima per il prompt del 397B

Oggi, con la sola CPU, il prompt va a ~17 token/s. Con gli esperti che passano
SSD -> GPU e il calcolo in fp32 sulla GPU:

| Blocco | Per layer | Prompt stimato |
|---|---|---|
| 2048 | ~0,66 s (calcolo) | ~50 token/s (3x) |
| 4096 | ~1,0 s (calcolo) | ~70 token/s (4x) |
| 8192 | ~1,6 s (calcolo) | ~85 token/s (5x) |

Con kernel int8 propri (dp4a, come fa llama.cpp) il calcolo scenderebbe di 2–3
volte. Il limite diventerebbe allora il trasferimento (~0,6 s per layer), cioe'
~110 token/s con blocchi da 4096 e ~220 con blocchi da 8192.
