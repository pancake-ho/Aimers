# Static FP8 W8A8 Quantization of EXAONE 4.0 1.2B

**LG Aimers 8th Cohort — 39 / 628 teams (Top 7%) on the official public leaderboard.** [DACON leaderboard](https://dacon.io/en/competitions/official/236673/leaderboard)

The final pipeline applies static FP8 W8A8 post-training quantization (PTQ) to `LGAI-EXAONE/EXAONE-4.0-1.2B`. LLM Compressor runs `QuantizationModifier` with `scheme="FP8"`, `targets=["Linear"]`, and `ignore=["embed_tokens", "lm_head"]`. The checkpoint uses the `compressed-tensors` `float-quantized` format and static per-tensor FP8 for both weights and input activations (`dynamic: false`). [Quantization script](model/baseline_lm_w8a8_spanish.py)

## Design Rationale & Ablation Summary

- **AutoRound.** Several weight-only exports completed evaluation. Other AutoRound-based exports failed during vLLM configuration validation or engine initialization. Export compatibility with the competition evaluator was a deciding factor. [Historical AutoRound and adapter pipeline](https://github.com/pancake-ho/Aimers/blob/4d1327cea6fbb6580318b13d42098aed9a0d95cd/model4/build_submission_from_adapter.py)
- **LoRA/QLoRA.** We tested adapter tuning to preserve quality in the quantized submission. Several adapter-tuned submissions hit the 20-minute evaluation limit, and fine-tuning added iteration time. The final pipeline calibrates the base model directly.
- **Static FP8 W8A8.** We selected calibration-only W8A8 after reviewing the hackathon’s quantization guidance and vLLM hardware support. DACON used vLLM 0.14.1 on an NVIDIA L4, an Ada GPU with native FP8 support. [Evaluation environment](https://dacon.io/en/competitions/official/236673/overview/evaluation) · [DACON organizer FAQ](https://dacon.io/competitions/official/236673/talkboard/416308) · [vLLM FP8 documentation](https://docs.vllm.ai/en/v0.14.1/features/quantization/fp8/)

### Selected DACON submissions

| Submission | Configuration | Public score | Server runtime or outcome |
| --- | --- | ---: | --- |
| `14200` | AutoRound export | — | vLLM configuration validation error |
| `18504` | Weight-only AutoRound | 0.58321 | 10m 43s |
| `20189` | SFT with LoRA + AutoRound | 0.26777 | 10m 27s |
| `19404` | QLoRA + AutoRound | — | 20-minute timeout |
| `21284` | W8A8 with general, math, and code calibration | 0.60164 | 10m 20s |
| `21783` | W8A8 with 14 Spanish examples | 0.51329 | 12m 32s |
| `21582` | Final static FP8 W8A8 with seven Spanish examples | **0.63171** | **9m 26s** |

Public scores are composite competition metrics. Server runtime includes loading, inference, and result processing. These submissions compare full configurations, so attributing a gain to one change would require a matched ablation. [DACON evaluation protocol](https://dacon.io/en/competitions/official/236673/overview/evaluation)

### Calibration mixture

The EXAONE 4.0 technical report describes Spanish instruction data used in post-training. We used it to guide a small Spanish allocation and evaluated candidate Hugging Face datasets through competition submissions. The final 256-example mix reserves seven slots for Spanish. [EXAONE 4.0 technical report, §2.4](https://arxiv.org/html/2507.11407v1#S2.SS4)

| Domain | Training dataset | Calibration examples |
| --- | --- | ---: |
| General | `LGAI-EXAONE/MANTA-1M` | 95 |
| Math | `gsm8k` (`main`) | 77 |
| Code | `sahil2801/CodeAlpaca-20k` | 77 |
| Spanish | `FreedomIntelligence/sharegpt-spanish` | 7 |
| **Total** | | **256** |

The pipeline applies the EXAONE chat template, filters sequences above the default limit of 1,536 tokens, deduplicates normalized text within each domain, and uses fixed seeds for sampling and shuffling. General sampling favors examples containing Hangul and longer sequences. `TEACHER_FORCING_RATIO=0.0` keeps math, code, and Spanish examples prompt-only. Dataset revisions are resolved at load time.

## Verification & Hardware Scope

The local NVIDIA RTX 3090 (SM 8.6) lacks native FP8 Tensor Cores. Native FP8 W8A8 execution requires a supported GPU, such as Ada Lovelace (SM 8.9) or Hopper (SM 9.0). Local checks covered Python source compilation, CUDA and package discovery for the vLLM/`lm-eval` harness, and inspection of the archived checkpoint. The verification record confirms the FP8 settings in `config.json` and the presence of `model.safetensors`. DACON evaluated the submission end to end, using model quality and inference time per token relative to the base model. Local reproduction of accuracy and throughput on native FP8 hardware and a clean dependency install remain open. [Verification record](docs/W8A8_FINAL.md) · [vLLM hardware support](https://docs.vllm.ai/en/v0.14.1/features/quantization/fp8/#fp8-w8a8) · [DACON evaluation protocol](https://dacon.io/en/competitions/official/236673/overview/evaluation)

## Build and Evaluate

From the repository root, submit the build with the existing Seraph `aimers` Conda environment. Supply `HF_TOKEN` as an environment variable or via `model/.env`.

```bash
mkdir -p logs
sbatch scripts/seraph_w8a8_spanish.sbatch
```

The build writes `model/model/` and `model/submit_lm_w8a8_spanish_newdata.zip`. The model archive is stored separately from Git.

The evaluation harness compares the base and quantized checkpoints using vLLM generation throughput and `lm-eval` task accuracy. Its default quality task is GSM8K. [Evaluation script](model/test_speed.py)

```bash
python model/test_speed.py --mode both \
  --target_model ./model/submit_lm_w8a8_spanish_newdata.zip
```
