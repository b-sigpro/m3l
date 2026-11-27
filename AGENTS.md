# Repository instructions

## Model configuration and review

- In `recipes/*/models/**/config.yaml` and inherited configurations, keep the global training and validation batch sizes independent of `n_gpus` for distributed data-parallel jobs.
- Express per-GPU batch sizes using `${eval:"<global_batch_size> // ${n_gpus}"}` (including each entry of `train_batch_size_list` and `val_batch_size_list`). Preserve the existing global batch sizes when changing configurations unless a change is explicitly requested.
- When reviewing changes, check inherited `_base_` configurations, the effective GPU count, and any gradient accumulation settings. Flag fixed per-GPU batch sizes, missing base configurations, or GPU counts that do not divide the intended global batch size exactly or yield a zero local batch size. Do not silently change the intended global batch size.

## Multimodal tensor axis conventions

- Use batch-first, time/sequence-first, and feature-last layouts for shared multimodal interfaces. The canonical axis order is `B, T/L, F/H/W, M/C, D/K`, omitting axes that do not apply.
- Keep microphone (`M`), image color channel (`C`), feature dimension (`D`), and class (`K`) axes semantically distinct. `T` denotes time, `L` sequence length, `F` frequency, and `H/W` spatial height/width.

| Data | Batched shape |
| --- | --- |
| Single-microphone waveform | `(B, T)` |
| Multi-microphone waveform | `(B, T, M)` |
| Single-microphone spectrogram | `(B, T, F)` |
| Multi-microphone spectrogram | `(B, T, F, M)` |
| Per-microphone spectrogram features | `(B, T, F, M, D)` |
| Image | `(B, H, W, C)` |
| Video | `(B, T, H, W, C)` |
| Text token IDs | `(B, L)` |
| Text embeddings | `(B, L, D)` |
| Temporal features | `(B, T, D)` |
| Classification targets (class IDs) | `(B,)` |
| Temporal classification targets (class IDs) | `(B, T)` |
| Temporal multi-label targets | `(B, T, K)` |

- For unbatched data, omit `B`.
- Keep target coordinate axes aligned with their inputs; append a class or feature axis only when required by the target representation.
- Convert to library-specific layouts at processing or model boundaries (e.g., channel-first CNN inputs or microphone-first signal processing), and convert back at shared interfaces. Use `(B, N, D)` for tokenized features at multimodal fusion boundaries, where `N` is the token count.

## Dataset entry naming

- Prefer `wav` for audio waveforms and `label` for class annotations in HDF5 entries, consistent with existing audio datasets.
- Prefer dictionaries for new Dataset outputs, using `wav` for waveforms, `y` for class targets, and `filename` for the sample identifier (HDF5 group name when applicable), following the convention in `feature/av-ssl`.
- Use descriptive keys for additional task-specific targets (e.g., `accdoa` for activity-coupled direction vectors). Avoid requiring unused fields.
- Existing tuple-based datasets may retain their interfaces for compatibility; migrate them separately when needed.

## Documentation

- When adding or changing public APIs, classes, functions, or user-facing behavior, update the corresponding documentation under `docs/source/` in the same change.
- Register new public APIs in the appropriate API reference and update examples, input/output shapes, configuration options, and limitations as applicable.
- When reviewing changes, check that the documentation is consistent with the implementation and that new pages are reachable from the documentation navigation.
