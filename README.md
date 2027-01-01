# llama.blood-qwen4

**Qwen4 35B and Inkling 2 Mini on a 16 GB Mac, in [Blood](https://github.com/anomalyco/blood) and Metal.**

A fork of [llama.blood](https://github.com/Heman10x-NGU/llama.blood) by Hemant (MIT) that adds [Inkling 2 Mini](#inkling-2-mini) and the Qwen4 architecture (`qwen4exp`): linear attention, sparse attention, hyper-connections, 256 experts, the n-gram embedding table read from the SSD, 1- and 2-bit weights, and drafting with the model's own MTP block. Everything about the original engine is in [its README](README-llama.blood.md).

The Qwen4 and Inkling code was written by AI agents: Gemini wrote it, Claude planned, reviewed and measured it.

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

You need an Apple Silicon Mac with 16 GB, macOS 15 or later, [Blood `0.0.30`](https://github.com/anomalyco/blood) and 22 GB of disk. The engine takes about 9.6 GB of GPU memory, so close other big apps.

```sh
git clone https://github.com/ClaudeBlood/llama.blood-qwen4 && cd llama.blood-qwen4
mkdir -p models
for i in 1 2; do curl -L -o models/Qwen4-35B-A3B-UD-IQ1_S-0000$i-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-0000$i-of-00002.gguf; done
blood pkg fetch
blood build blood_cpp.main --release -o blood_cpp
./blood_cpp q4-run --model models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --prompt "Why is the sky blue?" --n 400
./blood_cpp q4-run --model models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --mmproj models/mmproj-BF16.gguf --image photo.png --prompt "Describe this image." --effort off --n 128
# With DFlash2 speculative drafting (text or vision):
./blood_cpp q4-run --model models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --dflash models/Qwen4-35B-A3B-Dflash2 --prompt "Why is the sky blue?" --effort off --n 128
```

To chat, with follow-up questions:

```sh
python3 tools/chat.py models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
```

The HTTP server runs both models (OpenAI and Anthropic style, on this Mac only, one request at a time for these two):

```sh
blood build llama_blood_server.main --release -o llama-blood-server
./llama-blood-server models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --ctx 16384 --agents 1     # http://127.0.0.1:8080/v1
# With vision (OpenAI image_url data URLs & Anthropic base64 image blocks):
./llama-blood-server models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --mmproj models/mmproj-BF16.gguf --ctx 16384 --agents 1
# With DFlash2 speculative drafting:
./llama-blood-server models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --dflash models/Qwen4-35B-A3B-Dflash2 --ctx 16384 --agents 1
```

`--draft 0` turns MTP drafting off, `--dflash DIR` switches greedy decoding to DFlash2 (cannot be combined with `--draft > 0`), `--raw` skips the chat format, `--effort off|low|high|xhigh` sets how long it thinks, `--temp` turns on sampling (and drafting off).

## Inkling 2 Mini

The same engine also runs [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop`, 26B mixture of experts) on a 16 GB Mac, and serves it over an OpenAI-style API for coding tools.

Tokens per second while writing. Mac mini with a plain M4 and 16 GB, `Q2_K_XL` from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), greedy, 128 tokens, mean of two runs, same file and texts for both. llama.cpp is Actual Computer's fork (`80766f59`), measured a few hours earlier the same day.

| Text | this engine | llama.cpp |
|---|---:|---:|
| Story | **32.7** | 19.9 |
| TypeScript | **32.4** | 20.1 |
| Facts | **32.1** | 20.0 |
| French | **33.0** | 20.0 |
| Email | **32.2** | 19.9 |
| Python | **32.0** | 19.8 |
| German | **33.0** | 20.0 |
| List | **32.1** | 19.9 |

- No guessing ahead on either side. This engine can guess ahead by copying, see below.
- Reading a prompt of 1,100 tokens: about 205 tok/s here, 137 for llama.cpp.
- Four of the eight answers are the same over all 128 tokens. The other four split where two words were nearly tied; llama.cpp also changes its answer at such places when it reads the prompt in smaller pieces.
- On texts of about 1,000 tokens the inner numbers move away from a float64 reference by 11 to 23 %. Adding tiny noise to the reference moves it just as far, so this is rounding in the model's loops, not a wrong formula. The top six next words were the same, in the same order.
- It takes about 9.1 GB of GPU memory at 8,192 tokens of context.

```sh
curl -L -o models/inkling2-mini.gguf https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
./blood_cpp ink-run --model models/inkling2-mini.gguf --prompt "Why is the sky blue?" --n 800 --effort low
blood build llama_blood_server.main --release -o llama-blood-server
./llama-blood-server models/inkling2-mini.gguf --ctx 16384 --agents 1     # http://127.0.0.1:8080/v1
```

**`--copy-ahead`** (off by default, also in `ink-run`) guesses words by copying what followed the same six tokens earlier in the prompt or the answer, and checks up to 7 of them in one pass. It helps when an answer repeats text, and does little for new text or while the model thinks. Same Mac mini, one run each, tok/s without and with it:

| Task | off | on |
|---|---:|---:|
| Repeat a file | 31.2 | **44.9** |
| Rewrite a JSON list (server) | 32.1 | **36.8** |
| Edit a Python file, greedy | 31.0 | **36.0** |
| The same edit, sampled | 30.9 | 30.8 |
| Write new code | 32.4 | 33.5 |
| Essay (server) | 32.0 | 32.3 |

A pass over several tokens rounds a little differently from single ones, so where two words are nearly tied the text can differ from a run without it.

The server handles tool calls, streaming, `reasoning_effort`, and remembers the conversation, so a follow-up only reads the new part. It serves one request at a time, others wait in line. It listens on this Mac only.

Small coding-agent test (five jobs: write or fix code with tools, then hidden tests), on the Mac mini M4 16 GB, same model file and sampling settings:

| | This server | llama.cpp (`actual-cpp` fork) |
|---|---|---|
| Full runs | 4/5, 5/5, 5/5 | 5/5, 4/5 |
| Rust, C++, QML, writing tests | 12 of 12 | 8 of 8 |
| JavaScript, with extra tries of that job alone | 2 of 6 | 2 of 5 |
| Time for the five jobs, on 2026-12-27 | 284, 341 and 230 s | 720 s |

Every JavaScript miss is the same kind of slip in the model's code: it formats very small amounts wrongly. Both programs get it, and the samples are too small to rank them on quality. The times also depend on how much the model chose to write; llama.cpp ran with a 32,768-token context, this server with 16,384.

The model thinks before every answer, also at `none`: allow about 1,500 extra tokens.

Inkling's tests: `blood test bcpp -k ink`. They need the first 32 MB of the model file as `tests/inkling/ref/header.bin`; the sheets for the expert layers (180 MB) are not in the repo, `tests/inkling/gen.py` makes them.

## What it does not do

- The shared-prompt agents and the KV files on disk of llama.blood work with neither model: the server takes one request at a time for both.
- Only Metal. The CUDA side is unchanged from llama.blood and does not know Qwen4.
- Only `UD-IQ1_S` files have been run from start to end. Weight formats that it does not contain may be missing.
- No drafting while sampling. The context is 8,192 tokens by default, and longer ones have not been measured.
- `UD-IQ1_S` is a very small version of the model: expect worse answers than from bigger ones.

## Checks

74 Qwen4 tests: every kernel against answer sheets computed separately in float64 (`tests/qwen4/`), and the real model with and without drafting. For llama.cpp's step-by-step mode (`-ub 1`) the log-probabilities agree to about 0.001 on five prompts, and so do the answers. When llama.cpp reads a whole prompt at once its numbers move by 0.01 to 0.14, and two of the five answers then differ from ours.

```sh
head -c 32000000 models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf > tests/qwen4/ref/header.bin
blood test src -k q4
```

[docs/qwen4/speed.md](docs/qwen4/speed.md) lists the Metal changes that helped, with their timings, and the ones that did not.

## Credits and license

MIT, like llama.blood. The architecture and parts of the kernels are ported from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), the n-gram hash and chat format also from [qwen4-blood-spark](https://github.com/jayleaton/qwen4-blood-spark) (Apache 2.0). See [THIRD_PARTY.md](THIRD_PARTY.md). The model is by the Qwen team, the GGUF file by Unsloth.
