# Diffusion LCM Intro Experiment

An entry-level experiment for comparing Stable Diffusion 1.5 baseline inference with SD1.5 + LCM-LoRA few-step inference.

## What This Project Does

- Runs SD1.5 baseline inference with 50, 20, 8, and 4 denoising steps.
- Runs SD1.5 + LCM-LoRA inference with 2, 4, and 8 denoising steps.
- Records latency, peak VRAM, prompt, seed, scheduler, and output paths.
- Runs a small reproducible prompt/seed benchmark.
- Saves summary CSV files for basic analysis.

## Current Main Result

On the stage 4 comparison benchmark, LCM-LoRA 4-step inference achieved about 9.47x speedup over SD1.5 50-step inference, while keeping much better image usability than directly reducing vanilla SD1.5 to 4 steps.

## Directory Layout

```text
scripts/
  check_env.py
  sd15_infer.py
  lcm_lora_infer.py
  batch_compare.py
prompts/
  stage4_prompts.json
results/csv/
  stage4_smoke.csv
  stage4_compare.csv
```

Local model weights, Hugging Face cache files, generated images, and private notes are intentionally ignored by Git.

## Example Commands

Run SD1.5 baseline:

```bash
CUDA_VISIBLE_DEVICES=3 python scripts/sd15_infer.py \
  --prompt "a cinematic portrait photo of a young scientist in a modern laboratory, highly detailed, realistic lighting" \
  --negative-prompt "low quality, blurry, distorted, bad anatomy, watermark, text" \
  --seed 1234 \
  --steps 50 \
  --gpu 0
```

Run LCM-LoRA:

```bash
CUDA_VISIBLE_DEVICES=3 python scripts/lcm_lora_infer.py \
  --prompt "a cinematic portrait photo of a young scientist in a modern laboratory, highly detailed, realistic lighting" \
  --negative-prompt "low quality, blurry, distorted, bad anatomy, watermark, text" \
  --seed 1234 \
  --steps 4 \
  --gpu 0
```

Run batch comparison:

```bash
CUDA_VISIBLE_DEVICES=3 python scripts/batch_compare.py \
  --experiment-name stage4_compare \
  --seeds 1234,2024,3407 \
  --baseline-steps 50,20,8,4 \
  --lcm-steps 2,4,8 \
  --gpu 0
```
