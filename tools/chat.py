#!/usr/bin/env python3
"""Chat with Qwen4 in the terminal.

  python3 tools/chat.py MODEL.gguf                 start a chat (empty line or Ctrl-D ends it, /new starts over)
  python3 tools/chat.py MODEL.gguf "one question"  ask one thing
  --think   let it think first: slower, better on hard questions
  --ctx N   context in tokens (default 8192)

The model is loaded again for every answer, which takes a fraction of a second once the file is in memory.
The conversation is kept in memory only; the prompt file is temporary and removed after each answer."""
import argparse, codecs, os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("model"); a.add_argument("question", nargs="*")
a.add_argument("--think", action="store_true"); a.add_argument("--ctx", type=int, default=8192); a.add_argument("--n", type=int, default=3000)
o = a.parse_intermixed_args()
DIM, END = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")
SYSTEM = f"<|im_start|>system\nReasoning effort is set to {'low' if o.think else 'off'}.<|im_end|>\n"

def clean(s): return s.replace("<|", "< |")  # typed text can't pose as chat markers

def ask(history, q):
    user = f"<|im_start|>user\n{clean(q)}<|im_end|>\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8") as f, tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err:
        f.write(SYSTEM + history + user + "<|im_start|>assistant\n<think>" + ("" if o.think else "</think>")); f.flush()
        p = subprocess.Popen([ROOT + "/blood_cpp", "q4-run", "--model", o.model, "--raw", "--file", f.name, "--n", str(o.n), "--ctx", str(o.ctx)],
                             stdout=subprocess.PIPE, stderr=err)
        dec = codecs.getincrementaldecoder("utf-8")("replace"); out = ""; shown = 0; thinking = o.think
        if thinking: print(DIM, end="")
        while True:
            b = p.stdout.read1(4096); out += dec.decode(b, final=not b)
            if thinking and "</think>" in out:
                i = out.index("</think>"); print(out[shown:i] + END + "\n", flush=True); shown = i + 8; thinking = False
            safe = max(shown, len(out) - 8) if b and thinking else len(out)  # hold back a half-written </think>
            print(out[shown:safe], end="", flush=True); shown = safe
            if not b: break
        print(END if thinking else ""); code = p.wait(); err.seek(0); log = err.read()
    if code: print(log[-500:], file=sys.stderr); return history
    s = re.search(r"answer \d+ tok \([\d.]+ tok/s\)", log)
    if s: print(DIM + s[0] + END, file=sys.stderr)
    return history + user + f"<|im_start|>assistant\n<think></think>{clean(out.split('</think>', 1)[-1].strip())}<|im_end|>\n"

try:
    if o.question: ask("", " ".join(o.question)); sys.exit()
    print("Empty line ends the chat, /new starts over."); h = ""
    while True:
        q = input("\nyou: ").strip()
        if not q: break
        if q == "/new": h = ""; print("Started over."); continue
        print(); h = ask(h, q)
except (EOFError, KeyboardInterrupt): print()
