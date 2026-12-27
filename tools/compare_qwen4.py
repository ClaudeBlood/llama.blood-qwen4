"""Writing speed of Qwen4 35B on eight ordinary texts: llama.cpp and this engine, each with and without drafting (MTP).

  python3 tools/compare_qwen4.py MODEL.gguf cpp   --llama-server PATH    (then the same with cpp-plain)
  python3 tools/compare_qwen4.py MODEL.gguf blood-plain                  (then the same with blood)

Greedy, 128 tokens, every text twice. Run one mode at a time: the model needs about 9.6 GB of GPU memory.
llama.cpp drafts by default when a model has an MTP block; cpp-plain turns that off with --spec-auto off, a flag of the
actual-cpp fork. Answers and speeds are kept in bench/results/qwen4/. "blood" also checks that drafting did not change the answer."""
import argparse, json, os, re, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = ROOT + "/bench/results/qwen4"
N = 128
TEXTS = {
    "story": "Once upon a time in a small village by the sea,",
    "typescript": "// A TypeScript function that parses a CSV line with quoted fields\nfunction parseCsvLine(line: string): string[] {\n",
    "facts": "The three main causes of the First World War were",
    "french": "Voici la recette de la soupe à l'oignon, étape par étape :",
    "email": "Dear Mrs. Alvarez,\n\nThank you for your message about the broken heater in your apartment.",
    "python": "import sqlite3\n\nclass NoteStore:\n    \"\"\"Stores notes in SQLite.\"\"\"\n    def __init__(self, path):\n",
    "german": "Der Unterschied zwischen Wetter und Klima ist",
    "list": "Ten unusual facts about octopuses:\n1.",
}
MODES = ["cpp", "cpp-plain", "blood", "blood-plain"]
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("model"); a.add_argument("mode", choices=MODES)
a.add_argument("--llama-server", default="llama-server"); a.add_argument("--port", type=int, default=18097)
o = a.parse_args(); os.makedirs(OUT, exist_ok=True)
path = lambda mode: f"{OUT}/{mode}.json"
load = lambda mode: json.load(open(path(mode))) if os.path.exists(path(mode)) else {}
result = {}

if o.mode.startswith("cpp"):
    base = f"http://127.0.0.1:{o.port}"
    cmd = [o.llama_server, "-m", o.model, "-ngl", "99", "-c", "8192", "-np", "1", "--port", str(o.port), "--host", "127.0.0.1",
           "-cram", "0", "--spec-auto", "on" if o.mode == "cpp" else "off"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def post(body):
        r = urllib.request.Request(base + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=120))
    try:
        t = time.time()
        while True:
            if p.poll() is not None or time.time() - t > 90: sys.exit("llama-server did not start: " + " ".join(cmd))
            try: urllib.request.urlopen(base + "/health", timeout=2); break
            except OSError: time.sleep(.3)
        post({"prompt": "warm up", "n_predict": 16, "temperature": 0})
        for name, text in TEXTS.items():
            rs = [post({"prompt": text, "n_predict": N, "temperature": 0, "cache_prompt": False, "ignore_eos": True}) for _ in range(2)]
            result[name] = {"tok_s": [round(r["timings"]["predicted_per_second"], 1) for r in rs], "text": rs[0]["content"]}
            print(f"{o.mode:12}{name:12}{result[name]['tok_s']}", flush=True)
    finally: p.terminate(); p.wait(20)
else:
    plain = load("blood-plain")
    for name, text in TEXTS.items():
        speeds = []
        for _ in range(2):
            r = subprocess.run([ROOT + "/blood_cpp", "q4-run", "--model", o.model, "--raw", "--prompt", text, "--n", str(N), "--temp", "0",
                                "--ignore-eos", "--draft", "0" if o.mode == "blood-plain" else "4"], capture_output=True, text=True, timeout=120)
            s = re.search(r"answer \d+ tok \(([\d.]+) tok/s\)", r.stderr)
            if not s: sys.exit(r.stderr[-500:])
            speeds.append(float(s[1]))
        result[name] = {"tok_s": speeds, "text": r.stdout}
        same = "" if o.mode == "blood-plain" or name not in plain else "same answer" if plain[name]["text"] == r.stdout else "DIFFERENT ANSWER"
        print(f"{o.mode:12}{name:12}{speeds} {same}", flush=True)
json.dump(result, open(path(o.mode), "w"), ensure_ascii=False, indent=1)

best = {m: {k: sum(v["tok_s"]) / 2 for k, v in load(m).items()} for m in MODES}
print("\ntok/s       " + "".join(f"{m:>13}" for m in MODES))
for name in TEXTS: print(f"{name:12}" + "".join(f"{best[m][name]:13.1f}" if name in best[m] else f"{'-':>13}" for m in MODES))
