"""
Confronta la dequantizzazione del nostro codice C (build/l2e_dump.exe) con
quella della libreria Python `gguf` di llama.cpp, su righe casuali di vari tensori.

uso: .venv\\Scripts\\python scripts\\verify_dequant.py <file.gguf>
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP = os.path.join(ROOT, "build", "l2e_dump.exe")

TENSORS = [
    "token_embd.weight",           # Q4_K
    "output.weight",               # Q6_K
    "blk.0.attn_qkv.weight",       # Q6_K
    "blk.0.ssm_out.weight",        # Q4_K
    "blk.0.ffn_gate_exps.weight",  # Q4_K, 3D
    "blk.0.ffn_down_exps.weight",  # Q6_K, 3D
    "blk.3.attn_q.weight",
    "blk.39.ffn_up_exps.weight",
    "blk.0.ssm_conv1d.weight",     # F32
]


def main(path: str) -> int:
    reader = GGUFReader(path)
    by_name = {t.name: t for t in reader.tensors}
    rng = np.random.default_rng(0)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rows.bin")
        for name in TENSORS:
            t = by_name[name]
            ne0 = int(t.shape[0])
            raw = t.data.reshape(-1, t.data.shape[-1])   # una riga per elemento
            n_rows = raw.shape[0]
            for _ in range(3):
                r0 = int(rng.integers(0, n_rows - 4))
                n = 4
                subprocess.run([DUMP, path, name, str(r0), str(n), out], check=True, capture_output=True)
                ours = np.fromfile(out, dtype=np.float32).reshape(n, ne0)
                ref = dequantize(raw[r0:r0 + n], t.tensor_type).reshape(n, ne0).astype(np.float32)
                err = float(np.max(np.abs(ours - ref)))
                ok = err <= 1e-6 * max(1.0, float(np.max(np.abs(ref))))
                failures += not ok
                print(f"  [{' OK ' if ok else 'FAIL'}] {name:30} {t.tensor_type.name:5} righe {r0:>7}..{r0 + n - 1:<7} "
                      f"max |diff| = {err:.2e}")
    print("\nTUTTO CONFORME" if failures == 0 else f"\n{failures} CONFRONTI FALLITI")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
