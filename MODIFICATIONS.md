# Modifications to LTX-2

This repository is a fork of [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) at commit
`7809842` (June 2026), distributed under the LTX-2 Community License (see `LICENSE`). The files
below were changed or added by the SEGUE authors; each changed upstream file also carries a
notice at its top. The full history is in `git log 7809842..HEAD`.

## Changed upstream files

| file | change |
|---|---|
| `packages/ltx-core/src/ltx_core/model/transformer/attention.py` | one-way reference attention as a two-call split (reference tokens attend only to themselves) |
| `packages/ltx-core/src/ltx_core/model/transformer/modality.py` | carries `oneway_ref_tokens` / `oneway_ref_first` through the modality |
| `packages/ltx-core/src/ltx_core/model/transformer/transformer.py` | passes the one-way arguments to attention |
| `packages/ltx-core/src/ltx_core/model/transformer/transformer_args.py` | one-way fields in the transformer args |
| `packages/ltx-trainer/src/ltx_trainer/config.py` | `attention: one_way` on reference conditions; `data.sample_list` / `stratum_weights_pct`; `cond_clean_latents_dir`; null-reference guidance fields (`dcg_scale`, `dcg_null_kind`, …); WSD scheduler option; (dormant) bottleneck options |
| `packages/ltx-trainer/src/ltx_trainer/datasets.py` | `SampleListDataset` + `StratifiedEpochSampler` |
| `packages/ltx-trainer/src/ltx_trainer/trainer.py` | sample-list wiring, WSD learning-rate schedule, (dormant) bottleneck parameter group |
| `packages/ltx-trainer/src/ltx_trainer/training_strategies/flexible.py` | `cond_clean_latents` for endpoint anchors; one-way reference mask in training; (dormant) bottleneck path |
| `packages/ltx-trainer/src/ltx_trainer/validation_runner.py` | one-way reference at inference; null-reference guidance (`endpoint_only` and the ablation nulls); (dormant) bottleneck path |

## Added files

| file | what |
|---|---|
| `packages/ltx-trainer/src/ltx_trainer/reference_attention.py` | the one-way reference attention mask |
| `packages/ltx-trainer/src/ltx_trainer/operator_encoder.py` | an experimental reference bottleneck, **not used by SEGUE** (off by default; kept because the trainer lineage that produced the released adapter contains it) |
| `packages/ltx-trainer/tests/test_oneway_reference_mask.py`, `test_oneway_split_equivalence.py`, `test_reference_dropout.py`, `test_cond_clean_latents.py` | tests for the above |
| `segue/` | SEGUE inference CLI, endpoint window rule, training configs, data format (Apache-2.0, see `segue/LICENSE`) |

## Commits over upstream

```
feat(scheduler): add num_processes-correct WSD LR schedule
NRG: additional null kinds used in the paper's ablations (vae_lerp, target_x0, hold_swap, hold_start)
DCG: add endpoint_only null (uncond-negative arm)            <- the paper's null-reference guidance
DCG: reference-axis contrastive guidance (opt-in, default OFF)
fix: skip preprocessed_data_root dir check in sample-list mode
trainer: SampleListDataset + StratifiedEpochSampler
feat(bneck): one-way reference attention as a TWO-CALL SPLIT
test(bneck): pin reference dropout == ReferenceConditionConfig.probability
feat(bneck): one-way reference attention mask
feat(bneck): b1r retry — pooled-demo skip + separate encoder lr group   (bottleneck; dormant)
feat(bneck): route inference reference conditioning through the operator-token encoder   (dormant)
feat(bneck): operator-token bottleneck for the IC reference channel   (dormant)
feat(flexible): cond_clean_latents_dir for causal-VAE endpoint-bleed fix
```

In the code, null-reference guidance is called "DCG" (its working name); `dcg_scale` is the
paper's *w* and `dcg_null_kind: endpoint_only` is the paper's null reference.
