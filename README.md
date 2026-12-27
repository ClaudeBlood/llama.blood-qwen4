# llama.blood-qwen4

**Qwen4 35B on a 16 GB Mac, in [Blood](https://github.com/anomalyco/blood) and Metal.**

A fork of [llama.blood](https://github.com/Heman10x-NGU/llama.blood) by Hemant (MIT) that adds the Qwen4 architecture (`qwen4exp`): linear attention, sparse attention, hyper-connections, 256 experts, the n-gram embedding table read from the SSD, 1- and 2-bit weights, and drafting with the model's own MTP block. Everything about the original engine is in [its README](README-llama.blood.md).

The Qwen4 code was written by AI agents: Gemini wrote it, Claude planned, reviewed and measured it.

## How fast

Tokens per second while writing. MacBook Pro with a plain M4 and 16 GB, macOS 15.8.5, `Qwen4-35B-A3B-UD-IQ1_S`, greedy, 128 tokens, mean of two runs, one engine at a time. Same file and same texts for both.

| Text | this engine | llama.cpp | this engine, no drafting | llama.cpp, no drafting |
|---|---:|---:|---:|---:|
| Story | **43.6** | 29.0 | 37.5 | 33.6 |
| Facts | **49.0** | 37.8 | 37.5 | 34.0 |
| French | **39.0** | 32.6 | 38.2 | 33.6 |
| Email | **47.6** | 34.8 | 37.4 | 33.8 |
| German | **43.2** | 29.5 | 38.0 | 33.6 |
| List | **45.4** | 29.4 | 37.5 | 33.7 |
| Python | **63.0** | 51.0 | 38.0 | 33.6 |
| TypeScript | **69.3** | 59.2 | 36.9 | 33.7 |

- macOS was analysing photos in the background during these runs, and single runs of the same text can differ by several tok/s from one session to the next.
- "Drafting" means guessing up to 4 tokens ahead and checking them in one pass. Both engines do it by default. It pays off on predictable text and can cost a little on the rest.
- llama.cpp here is Actual Computer's fork (`80766f59`), because it runs this architecture. Other builds may do better.
- **Reading a prompt** of 512 tokens: about 317 tok/s here, 337 to 360 for llama.cpp without drafting.
- The gain comes from Metal kernels written for this model's shapes and from fewer barriers between them. It is not a comparison of Blood with C++.
- Since the first version, checking 2 to 5 tokens at once got cheaper, the guesses run on the GPU without waiting for the CPU, and the number of guesses follows their measured cost. TypeScript went from 53 to 69 tok/s.
- The table is from one Mac, one model file and short answers.
- It also runs on an M4 Mac mini with 16 GB: 43 to 61 tok/s on four short texts in chat format, not compared with llama.cpp there. That was with [huihui-ai's abliterated version](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF) of the same file, which loads without changes.

Drafting never changed an answer on these texts. Answers and speeds are in `bench/results/qwen4/`. To measure it yourself:

```sh
python3 tools/compare_qwen4.py MODEL.gguf cpp --llama-server PATH   # then cpp-plain, blood-plain, blood
```

## Run it

You need an Apple Silicon Mac with 16 GB, macOS 15 or later, [Blood `0.0.23`](https://github.com/anomalyco/blood) and 22 GB of disk. The engine takes about 9.6 GB of GPU memory, so close other big apps.

```sh
git clone https://github.com/ClaudeBlood/llama.blood-qwen4 && cd llama.blood-qwen4
mkdir -p models
for i in 1 2; do curl -L -o models/Qwen4-35B-A3B-UD-IQ1_S-0000$i-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-0000$i-of-00002.gguf; done
blood pkg fetch
blood build bcpp.main --release -o blood_cpp
./blood_cpp q4-run --model models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --prompt "Why is the sky blue?" --n 400
```

To chat, with follow-up questions:

```sh
python3 tools/chat.py models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
```

`--draft 0` turns drafting off, `--raw` skips the chat format, `--effort off|low|high|xhigh` sets how long it thinks, `--temp` turns on sampling (and drafting off).

## What it does not do

- The HTTP server and the shared-prompt agents of llama.blood have not been tried with Qwen4.
- Only Metal. The CUDA side is unchanged from llama.blood and does not know Qwen4.
- Only `UD-IQ1_S` files have been run from start to end. Weight formats that it does not contain may be missing.
- No drafting while sampling. The context is 8,192 tokens by default, and longer ones have not been measured.
- `UD-IQ1_S` is a very small version of the model: expect worse answers than from bigger ones.

## Checks

72 tests: every kernel against answer sheets computed separately in float64 (`tests/qwen4/`), and the real model with and without drafting. For llama.cpp's step-by-step mode (`-ub 1`) the log-probabilities agree to about 0.001 on five prompts, and so do the answers. When llama.cpp reads a whole prompt at once its numbers move by 0.01 to 0.14, and two of the five answers then differ from ours.

```sh
head -c 32000000 models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf > tests/qwen4/ref/header.bin
blood test src -k q4
```

[docs/qwen4/speed.md](docs/qwen4/speed.md) lists the Metal changes that helped, with their timings, and the ones that did not.

## Credits and license

MIT, like llama.blood. The architecture and parts of the kernels are ported from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), the n-gram hash and chat format also from [qwen4-blood-spark](https://github.com/jayleaton/qwen4-blood-spark) (Apache 2.0). See [THIRD_PARTY.md](THIRD_PARTY.md). The model is by the Qwen team, the GGUF file by Unsloth.
