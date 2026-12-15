# Static FP8 W8A8 Quantization of EXAONE 4.0 1.2B

**LG Aimers 8th Cohort · Model Compression Hackathon**

| Public leaderboard rank | Public score | Total evaluation runtime |
| --- | ---: | ---: |
| **39 / 628 teams (Top 7%)** | **0.63171** | **9m 26s** |

[Official DACON leaderboard](https://dacon.io/en/competitions/official/236673/leaderboard)

## Final pipeline

The submission applies static FP8 W8A8 post-training quantization (PTQ) to `LGAI-EXAONE/EXAONE-4.0-1.2B` using 256 calibration examples.

- **Recipe.** LLM Compressor `QuantizationModifier` with `scheme="FP8"`.
- **Layer scope.** Target `Linear` layers and exclude `embed_tokens` and `lm_head`.
- **Precision and export.** Use static per-tensor FP8 for weights and input activations (`dynamic: false`) and export a `compressed-tensors` checkpoint in `float-quantized` format. [Quantization script](model/baseline_lm_w8a8_spanish.py)

## Design rationale

- **Weight-only AutoRound.** Several exports completed evaluation. Others failed vLLM configuration validation or engine initialization, making export compatibility a deciding factor. [Historical implementation](https://github.com/pancake-ho/Aimers/blob/4d1327cea6fbb6580318b13d42098aed9a0d95cd/model4/build_submission_from_adapter.py)
- **LoRA / QLoRA.** Adapter tuning was tested to preserve quality. Several submissions reached the 20-minute evaluation limit, and fine-tuning added iteration time.
- **Static FP8 W8A8.** The team selected direct calibration of the base checkpoint after reviewing the hackathon guidance and the evaluator’s native FP8 support. [vLLM FP8 documentation](https://docs.vllm.ai/en/v0.14.1/features/quantization/fp8/)

### Selected DACON submissions

| ID | Configuration | Public score | Server runtime or outcome |
| --- | --- | ---: | --- |
| `21582` | Final static FP8 W8A8 with seven Spanish examples | **0.63171** | **9m 26s** |
| `21783` | W8A8 with 14 Spanish examples | 0.51329 | 12m 32s |
| `21284` | W8A8 with general, math, and code calibration | 0.60164 | 10m 20s |
| `19404` | QLoRA + AutoRound | — | 20-minute timeout |
| `20189` | SFT with LoRA + AutoRound | 0.26777 | 10m 27s |
| `18504` | Weight-only AutoRound | 0.58321 | 10m 43s |
| `14200` | AutoRound export | — | vLLM configuration validation error |

Public score combines model quality and per-token inference time relative to the base model. Total runtime also includes model loading and result processing. Each row reflects a complete submission, and isolating an individual change would require a matched ablation. [DACON evaluation protocol](https://dacon.io/en/competitions/official/236673/overview/evaluation)

### Calibration mixture

The EXAONE 4.0 technical report describes Spanish instruction data used in post-training. This motivated a small Spanish allocation. The team compared candidate Hugging Face datasets through DACON submissions. [EXAONE 4.0 technical report, §2.4](https://arxiv.org/html/2507.11407v1#S2.SS4)

| Domain | Training dataset | Examples |
| --- | --- | ---: |
| General | `LGAI-EXAONE/MANTA-1M` | 95 |
| Math | `gsm8k` (`main`) | 77 |
| Code | `sahil2801/CodeAlpaca-20k` | 77 |
| Spanish | `FreedomIntelligence/sharegpt-spanish` | 7 |
| **Total** | | **256** |

- **Formatting.** Apply the EXAONE chat template and filter examples above 1,536 tokens by default.
- **Sampling.** Deduplicate normalized text within each domain and use fixed seeds for sampling and shuffling. General sampling favors examples containing Hangul and longer sequences.
- **Prompt policy.** Set `TEACHER_FORCING_RATIO=0.0` so math, code, and Spanish examples are prompt-only. Dataset revisions resolve at load time.

## Verification & Hardware Scope

### Official DACON evaluation

DACON evaluated the submitted checkpoint end to end on **NVIDIA L4 (22.4 GiB VRAM, Ada Lovelace, SM 8.9, native FP8 Tensor Cores)** using **vLLM 0.14.1** and **CUDA 12.8**. [DACON evaluation protocol](https://dacon.io/en/competitions/official/236673/overview/evaluation) · [Organizer FAQ](https://dacon.io/competitions/official/236673/talkboard/416308)

<details>
<summary>Evaluation server and fixed serving settings</summary>

| Server component | Specification |
| --- | --- |
| OS | Ubuntu 22.04.5 LTS |
| CPU and RAM | 6 vCPUs and 28 GB RAM |
| Python | 3.11.14 |
| Model interface | Hugging Face `AutoModelForCausalLM`, with the tokenizer packaged alongside the model |

| Serving setting | Fixed value |
| --- | --- |
| `tensor_parallel_size` | `1` |
| `gpu_memory_utilization` | `0.85` |
| `batch_size` | `auto` |
| `max_gen_toks` | `16384` |
| `apply_chat_template` | `true` |

</details>

### Local verification

The RTX 3090 (SM 8.6) lacks native FP8 Tensor Cores. Local checks covered Python source compilation, CUDA and package discovery for the vLLM/`lm-eval` harness, and inspection of the archived checkpoint. The record confirms the FP8 settings in `config.json` and the presence of `model.safetensors`.

Native FP8 accuracy and throughput reproduction on supported hardware and a clean dependency install remain open. [Verification record](docs/W8A8_FINAL.md)

## Build and Evaluate

### Quantize and package

From the repository root, submit the build with the existing Seraph `aimers` Conda environment. Supply `HF_TOKEN` as an environment variable or via `model/.env`.

```bash
mkdir -p logs
sbatch scripts/seraph_w8a8_spanish.sbatch
```

The build writes `model/model/` and `model/submit_lm_w8a8_spanish_newdata.zip`. The model archive is stored separately from Git.

### Run the evaluation harness

The harness compares the base and quantized checkpoints using vLLM generation throughput and `lm-eval` task accuracy. The default quality task is GSM8K. [Evaluation script](model/test_speed.py)

```bash
python model/test_speed.py --mode both \
  --target_model ./model/submit_lm_w8a8_spanish_newdata.zip
```
