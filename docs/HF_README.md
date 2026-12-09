---
license: apache-2.0
language:
- en
base_model: Qwen/Qwen3.5-9B
base_model_relation: finetune
pipeline_tag: zero-shot-classification
thumbnail: https://huggingface.co/kadirbekovvv/jevora-9b-v1/resolve/main/assets/brand/social-preview.png
tags:
- decision-model
- multiple-choice
- choice-probabilities
- custom-loader
- lora
- bf16
model-index:
- name: jevora-9b-v1
  results:
  - task:
      type: zero-shot-classification
      name: Decision among supplied options
    dataset:
      name: Decision Index public 0.3
      type: decision-index-public-0.3
    metrics:
    - type: decision-index-public-skill
      name: Public balanced skill (chance-corrected, coverage-adjusted, 0-100)
      value: 49.83
    source:
      name: Own run with the official runner, revision 25c6ec7
      url: https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d
---

<p align="center"><img alt="jevora. N options in. One choice and a probability for every option. One forward pass." src="assets/brand/banner-dark.svg" width="100%"></p>

# Jevora 9B · V1.6

A decision model. It reads a request and 2 to 255 ordered options and returns the index of one choice plus a probability for every option, in a single forward pass and without generating text.

| | |
| --- | --- |
| Decision Index public 0.3 | **49.83** skill points (0 to 100; not accuracy) |
| Base model | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/ef3d031a90d340a92d71f83ec17d054e100ce713), revision `ef3d031a` |
| Adaptation | LoRA rank 64 plus a trainable decision head, BF16 |
| Parameters | 9,127,961,088 total, 174,157,824 trainable |
| Probabilities | temperature 1, **uncalibrated** |
| License | Apache-2.0 (third-party terms: [LICENSES.md](https://github.com/doxanocap/jevora-9b-v1/blob/main/LICENSES.md)) |

[Hugging Face](https://huggingface.co/kadirbekovvv/jevora-9b-v1) · [GitHub](https://github.com/doxanocap/jevora-9b-v1) · [Model card](https://github.com/doxanocap/jevora-9b-v1/blob/main/docs/MODEL_CARD.md) · [Benchmarks](https://github.com/doxanocap/jevora-9b-v1/blob/main/docs/BENCHMARKS.md) · [Licenses](https://github.com/doxanocap/jevora-9b-v1/blob/main/LICENSES.md) · [Jevora 27B](https://huggingface.co/kadirbekovvv/jevora-27b-v1)

## Model details

- **Readout.** Hidden state at the last non-padding prompt token, then a bias-free 4096 x 255 decision
  head, the first K logits for K options, then `softmax(logits / T)`. The head is initialized from the
  pretrained LM-head rows of the answer tokens.
- **LoRA.** Rank 64, alpha 128, dropout 0, on attention, Gated DeltaNet and MLP projections. Base weights
  are frozen. 173,113,344 of the trainable parameters are adapters.
- **Prompt.** `jevora-v0.2-lm-head-codes`: state plus ordered letter-coded options ending in `Answer:`.
  All task text, including the question, belongs in `context`. All K options share one prompt; there is no
  autoregressive answer decoding.
- **Limits.** 2 to 255 non-empty options; at most 8192 rendered tokens. Oversized input is rejected, never truncated.
- **Not provided.** No free-text answer, rationale or tool call, no vision, no hosted endpoint, no standard
  Transformers pipeline. It is a custom loader; its source is in [`src/jevora`](https://github.com/doxanocap/jevora-9b-v1/tree/main/src/jevora).

## Quick start

Code is in the [GitHub repository](https://github.com/doxanocap/jevora-9b-v1) (Python 3.13, [uv](https://docs.astral.sh/uv/)); ready-made requests for common tasks (ticket routing, tool choice, classification, ranking, LLM judge) are in its [use cases](https://github.com/doxanocap/jevora-9b-v1#use-cases) and [`examples/`](https://github.com/doxanocap/jevora-9b-v1/tree/main/examples).
The model package is the `jevora-9b-v1/` folder of this repository, downloaded at a pinned revision and verified before loading.

```bash
git clone https://github.com/doxanocap/jevora-9b-v1.git && cd jevora-9b-v1 && uv sync --locked

REVISION=537cacb279edf09577bf2586a667493d988acf8e
uv run --no-sync hf download kadirbekovvv/jevora-9b-v1 --revision "$REVISION" --local-dir ./models/jevora-v16
PACKAGE=./models/jevora-v16/jevora-9b-v1

make verify-package PACKAGE="$PACKAGE"
make serve PACKAGE="$PACKAGE" DEVICE=cuda      # POST http://127.0.0.1:8080/decision
```

```bash
curl -sS http://127.0.0.1:8080/decision -H 'content-type: application/json' \
  -d '{"context":"Milo signed invoice 19.","options":["Milo signed invoice 19.","Milo signed invoice 18."]}'
# {"choice": <zero-based index>, "probabilities": [<one value per option, same order>]}
```

Use a fresh `--local-dir` for each revision and keep earlier downloads for rollback. The BF16 weights of the
historical V1 package are about 18 GB; leave disk space for the package and RAM or VRAM beyond the raw weight size.
This project does not claim a universal minimum. The [Makefile](https://github.com/doxanocap/jevora-9b-v1/blob/main/Makefile) targets: `make example` runs one decision on the package, `make cases` runs the five use-case requests, `make api-check`
exercises the HTTP contract on a real loaded package. The local server has no authentication.

## Results

Decision Index **public 0.3**, official runner
[`25c6ec7`](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), saved research
checkpoint (update 71,327), temperature 1.

| Measurement | Result | Scope |
| --- | ---: | --- |
| Public balanced skill | **49.83** | Chance-corrected, coverage-adjusted index, 0 to 100 |
| Balanced raw | 62.28 | Weighted native scores; not ordinary case accuracy |
| Breadth skill | 48.47 | Index points, 0 to 100 |
| Request coverage | 99.77% | 140,299 answered of 140,620; 321 unsupported, 0 errors |
| Scoreable outcomes | 140,172 OK, 6 unsupported | 140,178 completed scoreable requests; 442 requests are excluded by the suite's scoring contract |

The headline comes from the official scorer: 37 benchmarks in five areas with fixed weights, chance correction and
coverage adjustment. Summary coverage and scoreable coverage use different denominators; do not substitute one for the other.

<p align="center"><img alt="Decision Index public 0.3, skill points: GLiDE 9B 68.77, Bespoke Nimble 9B v3 57.19, Sieve 9B v2 53.35, Jevora 9B V1.6 49.83, JPT-9B 46.96, vLLM-SR Decision 2.0 Lux 9B 46.76" src="assets/charts/di-comparison.svg" width="760"></p>

The other rows come from the organizers' board snapshot of 2026-11-06 (public 0.3 column, same 37-benchmark panel) and
list parameter counts as reported there. Jevora is our own saved run, not an official board row. This is a descriptive
comparison of separate runs with different training data and runtime conditions: not a controlled experiment, a speed
ranking or a claim of leaderboard acceptance. Sources and SHA256 of the snapshot files:
[BENCHMARKS](https://github.com/doxanocap/jevora-9b-v1/blob/main/docs/BENCHMARKS.md#model-comparison-sources),
[`assets/di-public-0.3-peers.json`](assets/di-public-0.3-peers.json).

<p align="center"><img alt="Jevora 9B V1.6 by area, skill points: Tools and automation 69.2, Retrieval and classification 54.5, Language understanding 53.8, Arts and human taste 34.5, Knowledge and reasoning 34.4" src="assets/charts/di-areas.svg" width="760"></p>

| Area | Skill (points, 0 to 100) |
| --- | ---: |
| Knowledge & Reasoning | 34.38 |
| Language Understanding | 53.85 |
| Retrieval & Classification | 54.53 |
| Tools & Automation | 69.23 |
| Arts & Human Taste | 34.54 |

No private Full score, JevBench result or leaderboard rank is claimed. Aggregate values and their sources:
[`assets/v16-evidence.json`](assets/v16-evidence.json). Per-request answers and probabilities are in the [public results dataset](https://huggingface.co/datasets/kadirbekovvv/jevora-decision-index/tree/main/runs/jevora-v16); task texts are not included.

## Training

| Property | Value |
| --- | --- |
| Training records | 380,411 |
| Presentations / scheduled model tokens | 570,616 / 220,636,058 |
| Updates / selected update | 71,327 / 71,327 |
| Global batch | 8 (microbatch 1 x accumulation 8), one GPU |
| Optimizer, LR, weight decay | AdamW, 2e-5, 0.01 |
| Schedule | 3,566 warmup updates, cosine to 0.1 x peak LR; gradient clipping 1.0 |
| Hardware | One H100 PCIe, peak allocated memory 22.3 GiB |

K-way supervised decision loss; no generated chain-of-thought. Option order is permuted during training with the target
adjusted accordingly (seed 17). The fixed schedule is about 1.5 presentations per record on average, so records need not have equal exposure.
Training data and tooling are not part of this release.

<p align="center"><img alt="Training loss: window mean cross-entropy in nats versus optimizer updates" src="assets/charts/training-loss.svg" width="760"></p>

Mean training cross-entropy over 36 windows covering all 71,327 updates (the first and last means are 0.5458 and 0.2584
nats). This is a training measurement, not an independent evaluation.

### Development set (used for checkpoint selection)

The 352-case development set was used to select the checkpoint, so it is not an independent test.

<p align="center"><img alt="Dev352 group macro trajectory and raw accuracy before training and after saved-weight reload" src="assets/charts/dev-accuracy.svg" width="760"></p>

- Saved-weight raw accuracy: 235/352 (66.76%) before training and 254/352 (72.16%) after reload, +5.40 points.
  Paired outcomes: 42 corrected, 23 regressed, 75 wrong both times, 212 correct both times.
- The in-training selection score at the last update was 65.4599% group macro accuracy, which weights groups differently
  from raw accuracy. The in-memory result implied 256 correct against 254 after reload; the difference is confined to one
  development slice (67/98 in memory, 65/98 after reload). The cause is not established.

## Calibration and limitations

<p align="center"><img alt="Dev352 NLL trajectory with the before-training reference" src="assets/charts/dev-nll.svg" width="760"></p>

V1.6 uses **temperature 1 with no fitted calibration**. Higher development accuracy did not improve probability quality
on the selection set:

| Dev352 probability metric, T=1 | Before training | Saved-weight reload |
| --- | ---: | ---: |
| Mean NLL (nats, lower is better) | 0.8650 | 1.0076 |
| Multiclass Brier (lower is better) | 0.4297 | 0.4481 |
| ECE, 10 equal-width bins | 6.60% | 19.35% |

These are descriptive selection-set measurements, not independent estimates. Do not treat the probabilities as
calibrated confidence: a high probability can be wrong and is not a safety or correctness certificate.

Measured weaknesses: full-state execution and multi-condition instructions on development, and uneven sentiment, retrieval
and arts performance on the public benchmark. A strong Tools score does not establish reliable execution of action
sequences. Accuracy depends on option count, order, wording and domain. There is no independent final-set result for V1.6
and no controlled comparison against the historical Full SFT model. Validate on your own domain and option construction
before consequential use. Full model card: [`docs/MODEL_CARD.md`](https://github.com/doxanocap/jevora-9b-v1/blob/main/docs/MODEL_CARD.md). Benchmark contract and reproduction: [`docs/BENCHMARKS.md`](https://github.com/doxanocap/jevora-9b-v1/blob/main/docs/BENCHMARKS.md).

## Inference scope

Text only. At most 8192 tokens after rendering the request and all options. The public interface is `POST /decision` with
`context` and ordered `options`; the response has a zero-based `choice` and `probabilities` in the same order. Option order
is semantic. The loader rejects missing, modified or incomplete packages before any weights are loaded.

## Repository layout

```text
README.md                 # this card
LICENSE  NOTICE  LICENSES.md
assets/                   # aggregate figures, brand images and evidence JSON only
jevora-9b-v1/             # verified package root (manifest-covered)
  checkpoint/
  calibration.json
  inference-config.json
  manifest.json
  MODEL_CARD.md
```

Do not edit manifest-covered files inside an assembled package: that invalidates its `manifest.json`. Release maintainers
build and publish with private tooling that is not part of the inference repository.

## Versions and evidence

| Version | Development | Independent final | Availability |
| --- | --- | --- | --- |
| V1.6 (LoRA), update 71,327 | 254/352 after reload | Not measured | HF revision [`537cacb2`](https://huggingface.co/kadirbekovvv/jevora-9b-v1/tree/537cacb279edf09577bf2586a667493d988acf8e) |
| Historical V1 (Full SFT), step 4000 | 515/600 | 517/600 | HF revision `c644b9c7a3b67b7acc3279523e3bee69a4be473d` |

V1.6 package `manifest.json` SHA256: `388383e9aa24a1dc63f82f4123733bb81b152d31d0993eb1a8a2fa7dba02bd90`. Revision `537cacb2` replaced
only `MODEL_CARD.md` and its manifest line in the original `545549b8` package; every weight file is unchanged. The publication
receipt records 27 verified files; the release operator reported exact tensor parity and three cold CUDA
research-versus-public loader checks with maximum probability difference 0.0. Matching inference code:
[GitHub commit `84864f9`](https://github.com/doxanocap/jevora-9b-v1/commit/84864f9a8e8a6642a7b7bc1ab57ee0d5f5297cd2).
The historical V1 used different evaluation sets and a different recipe; its numbers are not a before/after comparison with V1.6.

## License

[LICENSE](LICENSE) covers project code and derivative weights under Apache-2.0. [LICENSES.md](https://github.com/doxanocap/jevora-9b-v1/blob/main/LICENSES.md) and
[NOTICE](https://github.com/doxanocap/jevora-9b-v1/blob/main/NOTICE) preserve upstream attribution. The release includes no training data, private machine paths or full research reports.
