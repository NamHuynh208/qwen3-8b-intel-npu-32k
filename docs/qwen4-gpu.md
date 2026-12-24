# Qwen4-35B-A3B on an Intel integrated GPU: measurements

All numbers come from one laptop, measured between 4 and 7 December 2026: ASUS Zenbook S14, Core Ultra 9 386H, Arc
integrated GPU, 32 GB RAM shared by CPU and GPU, Windows 11, GPU driver 32.0.101.8724, "Shared GPU Memory" raised to
27 GB. Most rows are a single run, so read a difference of 1–2 tok/s as noise. Files with raw numbers are in
[`results/`](../results); figures without a raw file come from the notes I kept while testing.

Qwen4-35B-A3B is a mixture-of-experts model: 40 layers with 256 experts each, 8 used per token, plus a 20.8 GB n-gram
embedding table and a small multi-token-prediction (MTP) layer that can draft the next tokens.

## Speed by runtime

Three short coding prompts, 400 generated tokens each, greedy, thinking off.

| Runtime | Drafted tokens | Generation | Lowest free RAM |
|---|---|---|---|
| llama.cpp Vulkan, IQ4_XS | none | 20.9–21.4 tok/s | 3.6 GB |
| llama.cpp Vulkan, IQ4_XS | 1 | 26.2–27.1 tok/s | – |
| llama.cpp Vulkan, IQ4_XS | 2 | 26.3–30.4 tok/s | 2.9 GB |
| llama.cpp Vulkan, IQ4_XS | 3 | 23.6–26.0 tok/s | – |
| OpenVINO nightly, INT4 | none | 25.5–29.2 tok/s | 2.8 GB |
| **OpenVINO nightly, INT4** | **2** | **31.4–36.5 tok/s** | 1.6 GB |

OpenVINO figures include the wait for the first token; llama.cpp figures are generation only, which makes the gap
slightly larger than it looks. OpenVINO with 1 drafted token was stopped by the memory watchdog at 1.5 GB free.

`llama-bench` without drafting (KV cache q8_0): 354.4 ± 9.9 tok/s for a 512-token prompt, 19.7 ± 0.25 tok/s for
128 generated tokens.

### Draft acceptance (llama.cpp)

Every run generates 400 tokens. Run 4 repeats the prompt of run 1. "Newer build" is llama.cpp b13033, the rest are
b12977.

| Drafted tokens | Context, KV type | Run 1 | Run 2 | Run 3 | Run 4 | Drafts accepted |
|---|---|---|---|---|---|---|
| none | 32K, f16 | 20.86 | 21.03 | 20.99 | 21.43 | – |
| 1, newer build | 64K, not logged | 26.52 | 27.14 | 26.15 | 26.53 | 764 / 831 (92%) |
| 2 | 32K, f16 | 27.42 | 28.94 | 26.54 | 27.94 | 927 / 1331 (70%) |
| 2 | 64K, q8_0 | 28.57 | 30.37 | 28.01 | 29.77 | 935 / 1317 (71%) |
| 2, newer build | 64K, not logged | 26.47 | 29.22 | 26.80 | 26.29 | 944 / 1297 (73%) |
| 3 | 32K, f16 | 24.65 | 25.96 | 23.62 | 25.06 | 975 / 1852 (53%) |

Two drafted tokens is the best setting. A third one is rejected too often to pay for itself. Doubling the context to
64K with an 8-bit KV cache costs neither speed nor RAM. Raw rows:
[`qwen4_llamacpp_mtp.csv`](../results/qwen4_llamacpp_mtp.csv).

## Through the server, with a coding agent

`server.py` on OpenVINO, 2 drafted tokens:

| Measurement | Result |
|---|---|
| Generation in agent use | 28–41 tok/s |
| Generation after long sessions, RAM nearly full | 17–24 tok/s |
| Prompt processing | about 430 tok/s |
| First token, 2.3K-token prompt | 4–5 s |
| First token, 4.3K-token prompt | about 10 s |
| Same 1,263-token prompt sent twice | 3.5 s, then 2.3 s (prefix cache helps little) |

### Trimming the agent's prompt

opencode adds global rules, skills and many tool definitions to each request. `prompt_filter.py` keeps the agent's own
prompt, the environment block and the basic file tools. Measured with llama.cpp:

| | Without filter | With filter |
|---|---|---|
| Prompt size, same request | 2,728 tokens | 183 tokens |
| opencode fixing 3 bugs in one file | 120 s | 47 s |

## Context length and memory

| Prompt | Prompt processing | Lowest free RAM | Result |
|---|---|---|---|
| 32K | – | near 0 without `ramtrim.py` | works |
| 40K | 101 s | – | works |
| 49K | 119 s | 0.42 GB with `ramtrim.py` as admin | works |
| 56K | – | – | rejected, 1 GB KV pool is full |

The server therefore allows 40,960 prompt tokens plus 8,192 generated tokens.

- After loading, the GPU holds 20.85 GB, of which the MTP layer takes 0.94 GB. The n-gram table is memory-mapped and
  keeps about 3.6 GB resident.
- The draft model reserves its own 1 GB KV pool by default. Limiting it to 4,096 blocks brought GPU memory from 23.2 to
  22.1 GB, and a 32K prompt still ran at the same speed.
- Do not set `CACHE_DIR` for this model. Writing the compiled blob keeps a second copy in RAM and free memory fell to
  1.2 GB.
- In llama.cpp, use `-lm dio --lazy-mode on`. The lowest free RAM during loading went from 0.3 GB to 5.1–7.1 GB, and
  generation from 18.5 to 20.4 tok/s. With `-lm none` the whole n-gram table is read into RAM.

### Keeping experts outside the GPU

OpenVINO's `OFFLOAD_RATIO` saves memory at a high cost in speed (2 drafted tokens):

| Experts outside the GPU | Generation | Lowest free RAM |
|---|---|---|
| 0% | 31–36 tok/s | 1.6 GB |
| 15% | 13 tok/s | 1.5 GB, stopped by the watchdog |
| 30% | 14.6–21 tok/s | 3.0 GB |
| 50% | 12.6–14.5 tok/s | about 7 GB |

## Expert pruning: not worth it

The idea was to count how often each expert is used, then cut the least used ones out of the OpenVINO model
([`prune_ir.py`](../work/prune_ir.py)). I kept K of 256 experts per layer, ranked by total router weight over 879K
tokens: my own coding sessions, Vietnamese chat, and Vietnamese and English Wikipedia. That text is private and is not
in this repo.

As a check, "pruning" to K=256 gives the same perplexity as the original and the same top token every time, so the
graph surgery itself does no damage.

| Experts kept | Memory saved | PPL vi | PPL en | Same top token vi / en | Coding tasks passed |
|---|---|---|---|---|---|
| 256 (original) | – | 14.06 | 14.69 | – | 5 / 5 |
| 240 | 1 GB | 14.92 | 14.68 | 83% / 88% | 3 / 5 |
| 224 | 2 GB | 16.03 | 15.08 | 80% / 84% | 3 / 5 |
| 192 | 4 GB | 17.50 | 15.76 | 74% / 77% | not run |

Perplexity uses 40 held-out Wikipedia passages per language, up to 512 tokens each.

What text you count on matters. Counting only on code and chat at K=192 gave PPL 18.93 / 19.50, because experts for
general knowledge were cut. Picking experts at random gave 22.86 / 23.79. Pruning does not make generation faster.

### The five coding tasks

One attempt per task, graded by hidden tests ([`bench_code.py`](../work/bench_code.py)). Times are total seconds,
including thinking.

| Task | Original | K=240 | K=224 |
|---|---|---|---|
| Vietnamese slugify | pass, 33.6 | pass, 63.9 | pass, 17.8 |
| Settle group debts | pass, 26.5 | **fail**, 50.6 (endless loop) | **fail**, 133.9 (no code written) |
| LRU cache with expiry | pass, 28.5 | **fail**, 35.6 (NameError) | **fail**, 79.4 (wrong result) |
| SQL balances | pass, 23.2 | pass, 15.7 | pass, 19.9 |
| Fix two buggy functions | pass, 11.4 | pass, 13.5 | pass, 16.6 |

Five tasks are too few to rank models finely. An earlier run of the same tasks on the llama.cpp IQ4_XS build with
sampling at temperature 1.0 passed only 2 of 5, so quantization and sampling settings matter too. Raw files:
[original](../results/qwen4_code_tasks_original.json), [K=240](../results/qwen4_code_tasks_k240.json),
[K=224](../results/qwen4_code_tasks_k224.json).

## Compared with the other models I tried as a coding agent

| Model | Device | Generation | Small agent tasks | Real backend task |
|---|---|---|---|---|
| Qwen3-8B | NPU | 9–12 tok/s | 0 / 3 | not tried |
| Qwen3.8-27B, MTP | GPU | 10–14 tok/s | 3 / 3 | failed, 30 min limit |
| Qwen3.8-27B, prefix cache | GPU | 5.8–6.7 tok/s | not run | failed, 30 min limit |
| Qwen4-35B-A3B | GPU | 28–41 tok/s | fixed 3 of 3 bugs in one file | not tried |

The backend task was adding one endpoint with tests to a 500-line Python app. The first 27B attempt returned a SQL
error, the second got the numbers right but broke an existing page. The Qwen4 row used a different, smaller task, so it
does not show that Qwen4 would pass the others.

## Run it

```powershell
python -m venv .venv-ovnightly
.venv-ovnightly\Scripts\pip install --pre openvino openvino-genai openvino-tokenizers psutil --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
.venv-ovnightly\Scripts\python work\hf_get.py OpenVINO/Qwen4-35B-A3B-int4-ov models\qwen4-35b-a3b-ov
$env:QWEN_DEVICE = "GPU"
.venv-ovnightly\Scripts\python server.py 8766
```

The download is 40.4 GB. Tested with OpenVINO 2027.0.0 nightly (build 24217); the model needs
2027.0.0.dev20261202 or newer. In a second terminal, opened as administrator, `python ramtrim.py 1.5 15` frees memory
whenever less than 1.5 GB is left. It pushes other programs' memory out to disk, so they feel slower for a moment.

| Variable | Default | Meaning |
|---|---|---|
| `QWEN_DEVICE` | `NPU` | `GPU` switches to Qwen4 |
| `QWEN_MODEL` | – | another model folder |
| `QWEN_MTP` | `1` | `0` turns drafting off |
| `QWEN_THINK` | `low` | `off`, `low`, `high` or `xhigh` |
| `QWEN_KV_GB` | `1` | size of the KV pool |

## Scripts

| File | What it does |
|---|---|
| [`ov_qwen4_bench.py`](../work/ov_qwen4_bench.py) | Speed and lowest free RAM; stops itself before the machine freezes |
| [`bench_code.py`](../work/bench_code.py) | The five coding tasks and their tests. It runs the code the model writes, so use a machine where that is acceptable |
| [`api_test.py`](../work/api_test.py) | Checks answers, tool calls and streaming on a running server |
| [`ov_expert_count.py`](../work/ov_expert_count.py), [`merge_stats.py`](../work/merge_stats.py) | Count expert use with OpenVINO on the GPU |
| [`expert_count.py`](../work/expert_count.py), [`kaggle_expert_count.py`](../work/kaggle_expert_count.py) | Same count on the original weights, one layer at a time, on a Kaggle T4 |
| [`calib_prep.py`](../work/calib_prep.py), [`calib_wiki.py`](../work/calib_wiki.py), [`ngram_from_ids.py`](../work/ngram_from_ids.py), [`ngram_verify.py`](../work/ngram_verify.py) | Prepare the text and n-gram embeddings for counting |
| [`prune_ir.py`](../work/prune_ir.py), [`ppl_ov4.py`](../work/ppl_ov4.py) | Cut experts, then measure perplexity against the original |
| [`proxy.py`](../proxy.py), [`foreign_tokens.py`](../work/foreign_tokens.py), [`foreign_bench.py`](../work/foreign_bench.py) | Prompt filter in front of llama.cpp, with an optional ban on Cyrillic and CJK tokens |
| [`hf_get.py`](../work/hf_get.py) | Resumable parallel download with SHA-256 check |
