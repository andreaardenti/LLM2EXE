"""
Confronta la generazione greedy di LLM2EXE (build/l2e_run.exe) con llama-server
di llama.cpp: stessi token di prompt, stessi passi; confronta il token scelto e
le log-probabilita' dei top-K a ogni passo.

uso: .venv\\Scripts\\python scripts\\compare_llama.py <file.gguf> <cartella bin di llama.cpp> [-n 32]
         [--extra "--experts experts\\x.l2ex --cache 32"]   (opzioni in piu' per l2e_run)
"""
import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "build", "l2e_run.exe")
TOK = os.path.join(ROOT, "build", "l2e_tokenize.exe")
PORT = 8097

PROMPTS = {
    "un_token": "Hello",
    "francia": "The capital of France is",
    "italiano": "Scrivi una breve poesia sull'autunno a Milano.\n\n",
    "codice": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "chat": "<|im_start|>user\nSpiega in due frasi cos'è un modello Mixture of Experts.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
}


def http(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def start_server(bin_dir, model):
    exe = os.path.join(bin_dir, "llama-server.exe")
    proc = subprocess.Popen([exe, "-m", model, "--port", str(PORT), "-c", "4096", "-t", "8",
                             "-np", "1", "--no-webui", "--no-warmup"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(1800):   # i modelli piu' grandi della RAM ci mettono parecchio
        try:
            if http("/health").get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(1)
    proc.kill()
    raise RuntimeError("llama-server non e' partito")


def llama_steps(ids, n, k):
    r = http("/completion", {"prompt": ids, "n_predict": n, "n_probs": k, "temperature": 0,
                             "cache_prompt": False, "return_tokens": True})
    steps = []
    for p in r["completion_probabilities"]:
        top = [(t["id"], t["logprob"]) for t in p["top_logprobs"]]
        steps.append({"chosen": p["id"], "top": top})
    return steps


def ours_steps(model, prompt_file, n, k, tmp, extra):
    dump = os.path.join(tmp, "dump.jsonl")
    r = subprocess.run([RUN, model, "-f", prompt_file, "-n", str(n), "--dump", dump, "--top", str(k)] + extra,
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    speed = [l for l in r.stderr.decode("utf-8", "replace").splitlines() if "generazione" in l]
    with open(dump) as f:
        steps = [json.loads(l) for l in f]
    return [{"chosen": s["chosen"], "top": [tuple(t) for t in s["top"]]} for s in steps], speed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("bin_dir")
    ap.add_argument("-n", type=int, default=32)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for name, text in PROMPTS.items():
            p = os.path.join(tmp, name + ".txt")
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            files[name] = p
            ids = ast.literal_eval(subprocess.run([TOK, a.model, "-f", p], capture_output=True,
                                                  text=True).stdout.strip())
            steps, speed = ours_steps(a.model, p, a.n, a.k, tmp, a.extra.split())
            results[name] = {"ids": ids, "ours": steps, "speed": speed}
            print(f"[LLM2EXE] {name}: {len(steps)} passi  {speed[0] if speed else ''}")

        # i risultati di llama.cpp sono deterministici: li salviamo e li riusiamo
        stem = os.path.basename(a.model).split(".gguf")[0]
        cache_path = os.path.join(ROOT, "build", f"ref_llama_{stem}_n{a.n}_k{a.k}.json")
        cache = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                cache = json.load(f)
        missing = [n for n, r in results.items() if cache.get(n, {}).get("ids") != r["ids"]]
        if missing:
            print("Avvio llama-server...")
            proc = start_server(a.bin_dir, a.model)
            try:
                for name in missing:
                    cache[name] = {"ids": results[name]["ids"],
                                   "steps": llama_steps(results[name]["ids"], a.n, a.k)}
            finally:
                proc.kill()
            with open(cache_path, "w") as f:
                json.dump(cache, f)
        for name, r in results.items():
            r["ref"] = [{"chosen": s["chosen"], "top": [tuple(t) for t in s["top"]]} for s in cache[name]["steps"]]

    print()
    worst = 0.0
    for name, r in results.items():
        ours, ref = r["ours"], r["ref"]
        n = min(len(ours), len(ref))
        diverge = next((i for i in range(n) if ours[i]["chosen"] != ref[i]["chosen"]), None)
        # differenza di log-probabilita' sui token del top-K comuni, fino alla divergenza
        diffs, overlap = [], []
        for i in range(diverge if diverge is not None else n):
            o, l = dict(ours[i]["top"]), dict(ref[i]["top"])
            common = set(o) & set(l)
            overlap.append(len(common) / a.k)
            diffs += [abs(o[t] - l[t]) for t in common]
        o0, l0 = dict(ours[0]["top"]), dict(ref[0]["top"])
        d0 = [abs(o0[t] - l0[t]) for t in set(o0) & set(l0)]
        print(f"  {name:10} passo 0 (subito dopo il prompt): |diff logprob| media {sum(d0) / len(d0):.4f}, max {max(d0):.4f}")
        mx = max(diffs) if diffs else 0.0
        mean = sum(diffs) / len(diffs) if diffs else 0.0
        worst = max(worst, mx)
        state = "identica" if diverge is None else f"diverge al passo {diverge}"
        print(f"  {name:10} sequenza {state:22} ({n} passi) | top-{a.k} in comune: "
              f"{100 * sum(overlap) / max(len(overlap), 1):.0f}% | |diff logprob| media {mean:.4f}, max {mx:.4f}")
        if diverge is not None:
            i = diverge
            print(f"             al passo {i}: nostro top {ours[i]['top'][:3]}  llama top {ref[i]['top'][:3]}")
    print(f"\nmassima differenza di log-probabilita': {worst:.4f}")


if __name__ == "__main__":
    sys.exit(main())
