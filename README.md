# Static FP8 W8A8 Quantization of EXAONE 4.0 1.2B

**LG Aimers 8th Cohort — 39 / 628 teams (Top 7%) on the official public leaderboard.** [DACON leaderboard](https://dacon.io/en/competitions/official/236673/leaderboard)

The final pipeline applies static FP8 W8A8 post-training quantization (PTQ) to `LGAI-EXAONE/EXAONE-4.0-1.2B`. LLM Compressor runs `QuantizationModifier` with `scheme="FP8"`, `targets=["Linear"]`, and `ignore=["embed_tokens", "lm_head"]`. The checkpoint uses the `compressed-tensors` `float-quantized` format and static per-tensor FP8 for both weights and input activations (`dynamic: false`). [Quantization script](model/baseline_lm_w8a8_spanish.py)

## Design Rationale & Ablation Summary

Earlier experiments explored weight-only AutoRound quantization and LoRA/QLoRA adapter tuning followed by a merge and quantization step. The final design uses calibration as its only adaptation step and quantizes both weights and input activations in one PTQ pass. [Historical AutoRound and adapter pipeline](https://github.com/pancake-ho/Aimers/blob/4d1327cea6fbb6580318b13d42098aed9a0d95cd/model4/build_submission_from_adapter.py)

**Selection evidence and matched AutoRound/LoRA/QLoRA results** [TODO: fill in from competition log/notes]

Calibration includes general dialogue, math, code, and Spanish prompts so that activation scales are estimated across multiple input domains.

| Domain | Training dataset | Target examples |
| --- | --- | ---: |
| General | `LGAI-EXAONE/MANTA-1M` | 95 |
| Math | `gsm8k` (`main`) | 77 |
| Code | `sahil2801/CodeAlpaca-20k` | 77 |
| Spanish | `FreedomIntelligence/sharegpt-spanish` | 7 |
| **Total** | | **256** |

The pipeline applies the EXAONE chat template, filters sequences above the default limit of 1,536 tokens, deduplicates normalized text within each domain, and uses fixed seeds for sampling and shuffling. General sampling favors examples containing Hangul and longer sequences. `TEACHER_FORCING_RATIO=0.0` keeps math, code, and Spanish examples prompt-only.

- **Rationale for allocating seven Spanish examples** [TODO: fill in from competition log/notes]
- **Post-filter sample counts and dataset revisions for the submitted run** [TODO: fill in from competition log/notes]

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
