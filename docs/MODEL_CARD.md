# Model card: Jevora 9B V1.6

A decision model. It reads a request and 2 to 255 ordered options and returns the zero-based index of one choice plus one softmax probability per option, in a single forward pass. It does not generate a free-text answer, rationale or tool call: your application supplies the candidate answers or actions.

This card is the fixed description embedded in the model package. Download instructions, pinned revisions and the manifest hash are in the [README](https://github.com/doxanocap/jevora-9b-v1#readme) and on the [Hugging Face page](https://huggingface.co/kadirbekovvv/jevora-9b-v1). Code and derivative weights are Apache-2.0; upstream terms are in `LICENSES.md`.

## Architecture

| Property | Value |
| --- | --- |
| Base model | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/ef3d031a90d340a92d71f83ec17d054e100ce713), revision `ef3d031a90d340a92d71f83ec17d054e100ce713` (post-trained variant) |
| Readout | Hidden state at the last non-padding prompt token, then a bias-free 4096 x 255 decision head, the first K logits for K options, then `softmax(logits / T)`. The head is initialized from the pretrained LM-head rows of the answer tokens. |
| Adaptation | LoRA rank 64, alpha 128, dropout 0, on attention, Gated DeltaNet and MLP projections. Base weights are frozen. |
| Precision | BF16 for the backbone, adapters and head |
| Parameters | 9,127,961,088 total; 174,157,824 trainable, of which 173,113,344 are adapters |
| Prompt | `jevora-v0.2-lm-head-codes`: state plus ordered letter-coded options ending in `Answer:`. All task text, including the question, goes in `context`. All K options share one prompt; there is no autoregressive answer decoding. |
| Limits | 2 to 255 non-empty options; at most 8192 rendered tokens. Oversized input is rejected, never truncated. |
| Probabilities | Temperature 1, **uncalibrated**. No temperature fit and no calibrated-confidence claim. |

## Training

| Property | Value |
| --- | --- |
| Training records | 380,411 |
| Presentations / scheduled model tokens | 570,616 / 220,636,058 |
| Updates | 71,327 |
| Global batch | 8 (microbatch 1 x accumulation 8), one GPU |
| Optimizer, learning rate, weight decay | AdamW, 2e-5, 0.01 |
| Schedule | 3,566 warmup updates, cosine to 0.1 x peak LR; gradient clipping 1.0 |
| Hardware | One H100 PCIe, peak allocated memory 22.3 GiB |

K-way supervised decision loss; no generated chain-of-thought. Option order is permuted during training with the target adjusted accordingly (seed 17). The fixed schedule is about 1.5 presentations per record on average, so records need not have equal exposure. Training data and tooling are not part of this release.

## Evaluation

**Decision Index public 0.3**, official runner revision `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.

| Measurement | Result |
| --- | ---: |
| Public balanced skill (chance-corrected, coverage-adjusted, 0 to 100) | **49.83** |
| Balanced raw (weighted native scores; not accuracy) | 62.28 |
| Breadth skill | 48.47 |
| Requests | 140,620 submitted; 140,299 answered; 321 unsupported; 0 failed |
| Median request latency | 46.06 ms (this H100 run; not hosted API latency) |

The index is a fixed weighted aggregate over 37 benchmarks in five areas, with chance correction and coverage adjustment. It is not accuracy.

| Area | Skill (points, 0 to 100) |
| --- | ---: |
| Knowledge & Reasoning | 34.38 |
| Language Understanding | 53.85 |
| Retrieval & Classification | 54.53 |
| Tools & Automation | 69.23 |
| Arts & Human Taste | 34.54 |

The 140,620 figure counts all submitted requests. The official scorer separately reports 140,178 completed scoreable requests (140,172 OK, 6 unsupported); the other 442 are excluded by the suite's scoring contract. Do not substitute one denominator for the other. Aggregate values are in `assets/v16-evidence.json` of the public repository; raw predictions are not published. No private Full score, JevBench result or leaderboard rank is claimed.

**Development set, not an independent test.** 352 cases. Saved-weight accuracy: 235/352 (66.76%) before training and 254/352 (72.16%) after reload, +5.40 points. Paired outcomes: 42 corrected, 23 regressed, 75 wrong both times, 212 correct both times. The in-memory result at the last update implied 256 correct against 254 after reload; the difference is confined to one slice (67/98 in memory, 65/98 after reload) and its cause is not established.

Probability quality on the same set did not improve with accuracy:

| Dev352, T=1 | Before training | After reload |
| --- | ---: | ---: |
| Mean NLL (nats, lower is better) | 0.8650 | 1.0076 |
| Multiclass Brier (lower is better) | 0.4297 | 0.4481 |
| ECE, 10 equal-width bins | 6.60% | 19.35% |

These are descriptive measurements on the development set, not independent estimates. V1.6 has no independent final-set result and no controlled comparison against the historical Full SFT model, whose evaluation sets and fitted temperature do not carry over to this LoRA model.

## Limitations

- Measured weaknesses: full-state execution and multi-condition instructions on the development set; uneven sentiment, retrieval and arts performance on the public benchmark. A strong Tools score does not establish reliable execution of action sequences.
- Accuracy depends on option count, order, wording and domain.
- Probabilities are not calibrated. A high probability can be wrong and is not a safety or correctness certificate.
- Text only: no free-text generation, vision or hosted endpoint, and no standard Transformers pipeline. The loader is custom.
- Validate on your own domain and option construction before consequential use.

## Package identity

Weights and scores recorded for this checkpoint:

- Checkpoint integrity SHA256: `2d9d995f47529c710169ecf102fe5db4adbbc89e823655029e077a63db930002`
- Weights SHA256: `3b101210ec32f8b6a212843c8fb55ed004b8a70fb8ec4c205e899361a4f3c7f9`
- Official scores SHA256: `49cb4b9819946348723780deb6377ffb9de6cacc0a93263f6339136f1c1af6aa`

The release exporter verifies weight identity, strips machine-specific metadata and creates new package hashes. These source hashes do not replace the package `manifest.json` or an immutable Hugging Face revision.

## Local inference

The public repository supplies the custom loader and a locked environment. With a verified local package, `make example PACKAGE=... DEVICE=cpu` runs one decision and `make serve PACKAGE=... DEVICE=cuda` exposes a local `POST /decision`. `options` is an ordered list of non-empty strings; the response has `choice` and `probabilities` in the same order. The 8192-token limit covers all rendered text and options. The local service has no authentication.
