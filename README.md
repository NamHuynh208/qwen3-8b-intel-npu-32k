# Local LLMs on an Intel laptop: Qwen3-8B on the NPU, Qwen4-35B on the GPU

[![CI](https://github.com/NamHuynh208/qwen3-8b-intel-npu-32k/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NamHuynh208/qwen3-8b-intel-npu-32k/actions/workflows/ci.yml)

Run Qwen3-8B fully on the **Intel Core Ultra NPU** ("Intel AI Boost") with OpenVINO GenAI. The repo includes an
OpenAI-compatible server that coding agents such as [opencode](https://opencode.ai) can use. It was built and
measured on a Core Ultra 9 386H (Panther Lake) laptop with 32 GB RAM, and focuses on low power use.

The same server also runs **Qwen4-35B-A3B on the integrated GPU** at 31–36 tok/s: see
[Qwen4 on the GPU](#qwen4-35b-a3b-on-the-integrated-gpu).

What is different from just downloading `OpenVINO/Qwen3-8B-int4-cw-ov`:

- **32K context on the NPU**, the largest that fits 32 GB RAM (40K compiles but runs out of host memory).
- **NPU prefix caching + 512-token prefill chunks.** An agent re-sends the whole conversation every step; with the
  cache, waiting for the first token on later steps dropped from ~110 s to 7–13 s at 22K tokens, and from ~12 s to
  1.5–2.8 s at 6K tokens.
- **A fix for wrong tokens after position 2048.** Models exported with transformers 5.x let the NPU compute
  `position * inv_freq` in FP16, so positions above 2048 get rounded and the model misreads neighbouring tokens
  (`9,9 and 9,11` became `9,9,9,1`). [`work/fix_rope.py`](work/fix_rope.py) replaces the RoPE Sin/Cos subgraph with a
  precomputed cos/sin table gathered by `position_ids`. Every agent prompt is above 2K tokens, so this matters.
- **Abliterated** (refusal direction removed) at layer 19, with biprojection and norm preservation:
  refusals 92–96% → ~0%, first-token KL 0.033 on harmless prompts.
- **Data-aware quantization that the NPU can still run**: symmetric INT4, group 128, AWQ + scale estimation,
  calibrated on Vietnamese + English wiki and tool-calling chat prompts, with the 20% most sensitive layers kept in
  INT8 *symmetric* (asymmetric INT8 drops the NPU to 3.6 tok/s).
- **A Vietnamese text-quality benchmark** that scores generations with the bf16 model (tokens with p < 1% count as
  suspected typos).

## Results (Qwen3-8B, NPU)

| Model | Typos / 1000 tok (VI) | PPL vi / en | Speed |
|---|---|---|---|
| `OpenVINO/Qwen3-8B-int4-cw-ov` (data-free) | 26.2 | 10.48 / 16.90 | 18.2 tok/s |
| abliterated, channel-wise, AWQ+SE | 7.9 | 9.18 / 14.07 | 18.5 tok/s |
| abliterated, group 128, AWQ+SE | 2.9 | 8.20 / 13.53 | 16.7 tok/s |
| **abliterated, group 128, AWQ+SE, 80% INT4 / 20% INT8 (default)** | **0.3** | – | 13.8 tok/s |

bf16 reference (abliterated): PPL 8.02 / 12.66. Speeds are for short prompts; at 3–4K-token prompts the default
model generates ~10–12 tok/s. The 32K server uses ~13–16 GB RAM.

## Qwen4-35B-A3B on the integrated GPU

A 35B mixture-of-experts model (40 GB on disk) on the same laptop, with GPU and CPU sharing 32 GB of RAM.

| Setup | Generation | Lowest free RAM |
|---|---|---|
| llama.cpp Vulkan, IQ4_XS | 20.9–21.4 tok/s | 3.6 GB |
| llama.cpp Vulkan, 2 drafted tokens | 26.3–30.4 tok/s | 2.9 GB |
| OpenVINO nightly, INT4 | 25.5–29.2 tok/s | 2.8 GB |
| **OpenVINO nightly, 2 drafted tokens (used by `server.py`)** | **31.4–36.5 tok/s** | 1.6 GB |

- **49K context** (40,960 prompt + 8,192 generated tokens), the most that fits in RAM.
- **Shorter agent prompts.** Filtering what opencode sends cut one request from 2,728 to 183 tokens, and a three-bug
  fix from 120 s to 47 s.
- **Expert pruning, a negative result.** Removing the least used 16 of 256 experts per layer saved 1 GB, but the model
  went from 5/5 to 3/5 on my coding tasks. I kept the original.

Every run, the memory limits, the pruning tables and the setup steps are in
[docs/qwen4-gpu.md](docs/qwen4-gpu.md).

## Things that did not work (so you don't have to try)

- Asymmetric INT4 / group-128 asym models: the NPU compiler practically never finishes (>15 min).
- Speculative decoding with a Qwen3-0.6B draft on the NPU: faster only for short prompts, forces greedy decoding,
  and ignores `repetition_penalty` and stop strings, so it loops and invents "Human:" turns.
- `presence_penalty 1.5` (recommended for quantized Qwen3): stops loops but doubles Vietnamese typos.
- Two NPU pipelines in parallel: total throughput does not increase, RAM doubles.
- `NPUW_LLM_CACHE_ROPE`, PYRAMID / HFA attention, continuous prefill, prefill chunks of 2048+: no gain or errors.
- Qwen3-8B as a coding agent: 0 of 3 small tasks solved through opencode. It is fine for questions and short snippets.
- MoE models (gpt-oss-20b) and hybrid linear-attention models do not run on the NPU.

## Files

| File | What it does |
|---|---|
| [`server.py`](server.py) | OpenAI-compatible server (`/v1/chat/completions`, SSE streaming, Qwen `<tool_call>` → `tool_calls`). Trims the agent's system prompt and tool list to fit Qwen. `python server.py [port] [workers]`, default port 8765. `QWEN_DEVICE=GPU` runs Qwen4. |
| [`prompt_filter.py`](prompt_filter.py), [`proxy.py`](proxy.py) | The prompt and tool filter, and a proxy that applies it in front of llama.cpp. |
| [`ramtrim.py`](ramtrim.py) | Frees Windows RAM when a large model leaves too little. |
| [`chat.py`](chat.py) | Terminal chat with the same 32K NPU config; `/think ...` enables thinking for one message. |
| [`bench.py`](bench.py) | Speed comparison of device configs. |
| [`test_server.py`](test_server.py) | Tests for prompt trimming and tool-call parsing. |
| [`work/abliterate.py`](work/abliterate.py) | Finds and removes the refusal direction (CPU, torch). |
| [`work/export_ov.py`](work/export_ov.py) | HF → OpenVINO INT4 export with AWQ / SE / GPTQ / mixed INT8, then applies the RoPE fix. |
| [`work/fix_rope.py`](work/fix_rope.py) | Patches an exported OpenVINO model's RoPE for correct positions > 2048 on the NPU. |
| [`work/gen_eval.py`](work/gen_eval.py), [`work/score_gen.py`](work/score_gen.py) | Generate answers to Vietnamese questions on the NPU and score typos / repetition with the bf16 model. |
| [`work/ppl.py`](work/ppl.py), [`work/compare.py`](work/compare.py) | Perplexity and side-by-side answers. |

The Qwen4 scripts are listed in [docs/qwen4-gpu.md](docs/qwen4-gpu.md#scripts). Code comments and prompts are in Vietnamese.

## Reproduce

Tested with Windows 11, Python 3.12, `openvino==2026.4.1`, `openvino-genai==2026.4.1.0`, `optimum-intel==2.2.0`,
`nncf==3.4.0`, `transformers==5.5.4`, `torch==2.15.0`, NPU driver 32.0.100.4841.

```powershell
python -m venv .venv
.venv\Scripts\pip install openvino-genai optimum-intel nncf torch transformers datasets
# reference model (used for its OpenVINO tokenizer files):
.venv\Scripts\huggingface-cli download OpenVINO/Qwen3-8B-int4-cw-ov --local-dir models\qwen3-8b-npu
.venv\Scripts\python work\abliterate.py Qwen/Qwen3-8B work\qwen3-8b-abl19 --pick 19
.venv\Scripts\python work\export_ov.py work\qwen3-8b-abl19 models\qwen3-8b-npu-abl-g128-r80 --group 128 --awq --se --ratio 0.8
.venv\Scripts\python server.py
```

`export_ov.py`, `ppl.py` and `gen_eval.py` read calibration text from `work/texts.json`, which is not included:
a JSON object `{"vi": [...], "en_train": [...], "en_test": [...]}` of plain-text paragraphs (Vietnamese Wikipedia
and WikiText were used). The first NPU compile of the 32K model takes ~15–20 minutes and is cached in `.npucache/`.
Set `QWEN_MODEL` to use another model directory.

For opencode, add a provider with `baseURL: http://127.0.0.1:8765/v1` and model id `qwen3-8b`.

## Limits

Qwen3-8B is still an 8B model: it invents quotes and facts (e.g. Vietnamese literature), and makes reasoning
mistakes such as "9.11 > 9.9" regardless of quantization or device.

## License

MIT (code only). Model weights keep their own licenses (Qwen3: Apache-2.0; check the model card for Qwen4).
