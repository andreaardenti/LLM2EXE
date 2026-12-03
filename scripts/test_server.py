"""
Prova del server compatibile OpenAI (l2e_server o llama-server).

uso: python scripts/test_server.py [http://127.0.0.1:8091/v1]
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091/v1"

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from disk and return its content.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "Absolute path of the file"},
        "limit": {"type": "integer", "description": "Max lines to read"}},
        "required": ["path"]}}}]


def post(payload, stream=False):
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=3600)
    if not stream:
        return json.loads(r.read())
    out = {"reasoning": "", "content": "", "tool_calls": [], "finish": None, "usage": None, "chunks": 0, "first": None}
    t0 = time.time()
    for line in r:
        line = line.decode("utf-8").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        ch = json.loads(data)
        out["chunks"] += 1
        if ch.get("usage"):
            out["usage"] = ch["usage"]
        for c in ch.get("choices", []):
            d = c.get("delta", {})
            if (d.get("content") or d.get("reasoning_content")) and out["first"] is None:
                out["first"] = time.time() - t0
            out["reasoning"] += d.get("reasoning_content") or ""
            out["content"] += d.get("content") or ""
            out["tool_calls"] += d.get("tool_calls") or []
            if c.get("finish_reason"):
                out["finish"] = c["finish_reason"]
    return out


def main():
    with urllib.request.urlopen(BASE + "/models") as r:
        print("modelli:", json.loads(r.read()))

    print("\n1) senza streaming, senza ragionamento")
    t = time.time()
    r = post({"model": "x", "messages": [{"role": "user", "content": "Rispondi solo con il nome della capitale d'Italia."}],
              "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 20})
    print(f"   {time.time() - t:.1f} s:", json.dumps(r["choices"][0], ensure_ascii=False), r["usage"])

    print("\n2) streaming con ragionamento")
    t = time.time()
    s = post({"model": "x", "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 400,
              "messages": [{"role": "user", "content": "Quanto fa 17 * 23? Rispondi brevemente."}]}, stream=True)
    print(f"   {time.time() - t:.1f} s, {s['chunks']} pezzi, primo dopo {s['first']:.1f} s, fine={s['finish']}, uso={s['usage']}")
    print("   ragionamento:", repr(s["reasoning"][:200]))
    print("   risposta:", repr(s["content"]))

    print("\n3) chiamata a strumento")
    msgs = [{"role": "system", "content": "You are a coding agent. Use tools when needed."},
            {"role": "user", "content": "Read the file C:\\dev\\notes.txt and tell me what it says."}]
    t = time.time()
    s = post({"model": "x", "stream": True, "tools": TOOLS, "messages": msgs, "max_tokens": 600}, stream=True)
    print(f"   {time.time() - t:.1f} s, fine={s['finish']}")
    print("   testo:", repr(s["content"]))
    print("   chiamate:", json.dumps(s["tool_calls"], ensure_ascii=False))
    if not s["tool_calls"]:
        return 1

    print("\n4) risposta dello strumento (deve riusare il prompt)")
    tc = s["tool_calls"][0]
    msgs.append({"role": "assistant", "content": s["content"], "tool_calls": [
        {"id": tc["id"], "type": "function", "function": tc["function"]}]})
    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": "Buy milk. Call Marco at 5pm."})
    t = time.time()
    s = post({"model": "x", "stream": True, "tools": TOOLS, "messages": msgs, "max_tokens": 600}, stream=True)
    print(f"   {time.time() - t:.1f} s, primo dopo {s['first']:.1f} s, fine={s['finish']}")
    print("   risposta:", repr(s["content"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
