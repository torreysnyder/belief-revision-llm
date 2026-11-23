# Torrey’s Qwen2.5-7B Base CAA workflow

This directory contains Torrey’s Qwen2.5-7B Base update from commit
`e7bea955a72e0bbe4650d31ee936fd15da86e7b4`. The scripts use a plain
role-labeled transcript and Qwen Base activation space.

Run the commands for this workflow from this directory after installing the
repository’s Python dependencies. The Stage 1 input is the existing Qwen Base
behavioral transcript JSONL. Pass its path to
`generate_contrastive_pairs_updated.py` and keep the split manifest, extracted
activations and vectors from the same corpus together. Each script lists its
inputs and stages with `--help`. The behavioral collection script loads its
NDIF and OpenRouter credentials at startup.

The workflow covers behavioral collection, contrastive pairs, residual
extraction, vector construction and steering. Its legacy evaluator is a
separate stage. Jason’s long-horizon observation path uses direct target logits
and its own saved activation records.

The [SAE scripts](../../sae_pipeline/) use the corresponding Base corpus and
vignette split. Use the top-level CAA scripts for staging’s target-profile
workflow.
