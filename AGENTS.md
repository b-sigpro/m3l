# Repository instructions

## Model configuration and review

- In `recipes/*/models/**/config.yaml` and inherited configurations, keep the global training and validation batch sizes independent of `n_gpus` for distributed data-parallel jobs.
- Express per-GPU batch sizes using `${eval:"<global_batch_size> // ${n_gpus}"}` (including each entry of `train_batch_size_list` and `val_batch_size_list`). Preserve the existing global batch sizes when changing configurations unless a change is explicitly requested.
- When reviewing changes, check inherited `_base_` configurations, the effective GPU count, and any gradient accumulation settings. Flag fixed per-GPU batch sizes, missing base configurations, or GPU counts that do not divide the intended global batch size exactly or yield a zero local batch size. Do not silently change the intended global batch size.
