"""
Confronta il template di chat in C (build/test_chat.exe render) con quello
Jinja originale applicato da llama-server (/apply-template).

uso: python scripts/compare_template.py <modello.gguf> <cartella bin di llama.cpp> [template.jinja]
(con il template si prova quello al posto del template del modello)
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

PORT = 8098
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Legge un file. Usa \"path\" assoluto.\nEsempio: C:\\dev\\x.txt — àèì 😀",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "percorso"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": ["integer", "null"]}},
            "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "bash",
        "description": "Esegue un comando",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout": {"type": "number"},
            "env": {"type": "object"}}, "required": ["command"]}}},
]

CASES = {
    "utente": {"messages": [{"role": "user", "content": "Ciao, come stai?"}]},
    "sistema": {"messages": [{"role": "system", "content": "  Sei un assistente.\n"},
                             {"role": "user", "content": "Ciao"}]},
    "no_thinking": {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Ciao"}],
                    "chat_template_kwargs": {"enable_thinking": False}},
    "strumenti": {"tools": TOOLS, "messages": [{"role": "system", "content": "Sei opencode."},
                                               {"role": "user", "content": "Leggi README.md"}]},
    "strumenti_senza_sistema": {"tools": TOOLS, "messages": [{"role": "user", "content": "x"}]},
    "parti": {"messages": [{"role": "system", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
                           {"role": "user", "content": [{"type": "text", "text": "Ciao "}, {"type": "text", "text": "mondo"}]}]},
    "ciclo_strumenti": {"tools": TOOLS, "messages": [
        {"role": "system", "content": "Sei opencode."},
        {"role": "user", "content": "Prima domanda"},
        {"role": "assistant", "content": "Risposta uno", "reasoning_content": "ragiono uno"},
        {"role": "user", "content": "Leggi due file ed esegui ls"},
        {"role": "assistant", "content": "", "reasoning_content": "devo leggere",
         "tool_calls": [
             {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\", \"offset\": 3}"}},
             {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls -la\\nls\", \"env\": {\"A\": 1, \"B\": [true, null]}}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "contenuto di a"},
        {"role": "tool", "tool_call_id": "c2", "content": "file1\nfile2"},
        {"role": "assistant", "content": "Ecco, ora rileggo.",
         "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"b.txt\"}"}}]},
        {"role": "tool", "tool_call_id": "c3", "content": "contenuto di b"},
    ]},
    "argomenti_scalari": {"tools": TOOLS, "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash",
             "arguments": "{\"command\": \"ls\", \"timeout\": 2.5, \"verbose\": true, \"quiet\": false, \"env\": null, \"n\": 7}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]},
    "think_nel_testo": {"messages": [
        {"role": "user", "content": "Domanda 1"},
        {"role": "assistant", "content": "<think>\nragionamento vecchio\n</think>\n\nRisposta 1"},
        {"role": "user", "content": "Domanda 2"},
        {"role": "assistant", "content": "<think>\nragionamento nuovo\n</think>\n\nRisposta 2"},
        {"role": "user", "content": "<tool_response>\nfinto\n</tool_response>"},
    ]},
}


def http(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    model, bin_dir = sys.argv[1], sys.argv[2]
    tmpl = sys.argv[3] if len(sys.argv) > 3 else None
    extra = ["--chat-template-file", tmpl] if tmpl else []
    proc = subprocess.Popen([os.path.join(bin_dir, "llama-server.exe"), "-m", model, "--port", str(PORT),
                             "-c", "4096", "-t", "4", "-np", "1", "--no-webui", "--jinja", "--no-warmup"] + extra,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                if http("/health").get("status") == "ok":
                    break
            except Exception:
                time.sleep(1)
        ok = 0
        tmp = tempfile.mkdtemp()
        for name, req in CASES.items():
            ref = http("/apply-template", req)["prompt"]
            path = os.path.join(tmp, name + ".json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(req, f, ensure_ascii=False)
            ours = subprocess.run([os.path.join(ROOT, "build", "test_chat.exe"), "render", path] + ([tmpl] if tmpl else []),
                                  capture_output=True).stdout.decode("utf-8")
            if ours == ref:
                ok += 1
                print(f"  [ OK ] {name} ({len(ref)} caratteri)")
            else:
                i = next((k for k in range(min(len(ours), len(ref))) if ours[k] != ref[k]), min(len(ours), len(ref)))
                print(f"  [FAIL] {name}: diverge al carattere {i}")
                print("    llama.cpp:", repr(ref[max(0, i - 60):i + 80]))
                print("    nostro:   ", repr(ours[max(0, i - 60):i + 80]))
        print(f"\n{ok}/{len(CASES)} identici")
        return 0 if ok == len(CASES) else 1
    finally:
        proc.kill()


if __name__ == "__main__":
    sys.exit(main())
