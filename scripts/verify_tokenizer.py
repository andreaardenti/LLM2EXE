"""
Confronta il nostro tokenizer (build/l2e_tokenize.exe) con llama-tokenize di
llama.cpp su una batteria di testi, piu' un file di testo casuale.

uso: .venv\\Scripts\\python scripts\\verify_tokenizer.py <file.gguf> <llama-tokenize.exe>
"""
import ast
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OURS = os.path.join(ROOT, "build", "l2e_tokenize.exe")

CASES = {
    "italiano": "Ciao! Com'è andata? Perché l'università è così lontana... Più o meno, però sì.",
    "inglese_contrazioni": "I'm fine, they've gone, we'RE here, I'D say, it's John's. 'll 'Ve 'M 'x",
    "spazi": "a  b   c\t\td\r\n\r\n  \n x   \n\n\n   fine    ",
    "spazi_iniziali": "   tre spazi davanti",
    "solo_spazi": "     ",
    "numeri": "3.14159 1,000,000 2026-12-03 0x1F 1e-9 42% 007",
    "codice_c": "int main(int argc, char **argv) {\n    for (int i = 0; i < argc; i++) {\n\t\tprintf(\"%s\\n\", argv[i]);\n    }\n    return 0;\n}\n",
    "codice_py": "def f(x: int) -> int:\n    '''doc'''\n    return x ** 2  # quadrato\n\nprint([f(i) for i in range(10)])\n",
    "cinese": "你好，世界！今天天气很好。我们来测试分词器。",
    "giapponese": "こんにちは世界。カタカナとひらがな、漢字。",
    "coreano": "안녕하세요 세계",
    "arabo": "مرحبا بالعالم، كيف حالك؟",
    "hindi_segni": "नमस्ते दुनिया, यह परीक्षण है।",
    "vietnamita": "Tiếng Việt có dấu rất nhiều.",
    "combinanti": "é à ö ñ ́inizio x̶̶̶",
    "thai": "สวัสดีชาวโลก",
    "emoji": "Bravo 👍🏽! Famiglia 👨‍👩‍👧 e bandiera 🇮🇹 🚀🚀🚀",
    "punteggiatura": "!!!??? ... --- === ***\n\n ?! (parentesi) [quadre] {graffe} <angoli> «virgolette» — – …",
    "misto": "hello世界123abc ABCdef_ghi-jkl.mno/pqr\\stu",
    "chat": "<|im_start|>system\nSei un assistente.<|im_end|>\n<|im_start|>user\nCiao<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nCiao!",
    "speciali_parziali": "<|im_sta <|im_end <think <tool_call></tool_call> <|endoftext|>",
    "url_email": "https://example.com/path?query=1&b=2 utente@example.org",
    "markdown": "# Titolo\n\n- punto **grassetto** e `codice`\n\n| a | b |\n|---|---|\n| 1 | 2 |\n",
}

FUZZ_POOL = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") * 3
             + list("0123456789") * 2
             + [" "] * 15 + ["\n"] * 4 + ["\t", "\r\n", "\r", "  ", " ", "　"]
             + list("'\"'.,;:!?-_()[]{}<>/\\|@#$%^&*+=~`")
             + list("àèéìòùçñßøåæœ") + ["́", "̈", "̶", "ि", "्"]
             + list("你好世界日本語한국어مرحباनमस्ते") + ["👍", "🏽", "‍", "🇮", "🇹", "€", "²", "½", "Ⅻ"])


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} fallito: {r.stderr.decode('utf-8', 'replace')[-500:]}")
    out = r.stdout.decode("utf-8", "replace").strip().splitlines()
    line = [l for l in out if l.startswith("[")][-1]
    return ast.literal_eval(line)


def compare(model, llama, path, special):
    extra = [] if special else ["--no-parse-special"]
    ours = run([OURS, model, "-f", path] + extra)
    ref = run([llama, "-m", model, "-f", path, "--ids", "--no-escape", "--no-bos", "--log-disable"] + extra)
    if ours == ref:
        return True, len(ref), ""
    i = next((k for k in range(min(len(ours), len(ref))) if ours[k] != ref[k]), min(len(ours), len(ref)))
    return False, len(ref), f"primo token diverso in posizione {i}: nostro {ours[i:i+5]} vs llama {ref[i:i+5]}"


def main(model, llama):
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, text):
            p = os.path.join(tmp, name + ".txt")
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            return p

        cases = dict(CASES)
        for rel in ("README.md", "src/tokenizer.c", "src/quant.c"):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                cases["file_" + os.path.basename(rel)] = f.read()
        rnd = random.Random(1234)
        cases["casuale_200k"] = "".join(rnd.choice(FUZZ_POOL) for _ in range(200_000))

        for name, text in cases.items():
            p = write(name, text)
            for special in (True, False):
                if not special and "<" not in text:
                    continue
                ok, n, msg = compare(model, llama, p, special)
                rt = subprocess.run([OURS, model, "-f", p, "--roundtrip"], capture_output=True)
                rt_ok = rt.returncode == 0
                failures += (not ok) + (not rt_ok)
                tag = "" if special else " [no-special]"
                print(f"  [{' OK ' if ok and rt_ok else 'FAIL'}] {name + tag:32} {n:7} token"
                      f"{'' if rt_ok else '  ROUNDTRIP FALLITO'} {msg}")
    print("\nTOKENIZER IDENTICO A LLAMA.CPP" if failures == 0 else f"\n{failures} DIFFERENZE")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
