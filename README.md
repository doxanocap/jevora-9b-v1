<p align="center">
  <a href="https://huggingface.co/kadirbekovvv/jevora-9b-v1">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
      <img alt="jevora. N options in. One choice and a probability for every option. One forward pass." src="assets/brand/banner-light.svg" width="100%">
    </picture>
  </a>
</p>

<h1 align="center">Jevora 9B · V1.6</h1>

<p align="center">
  A decision model: give it a request and 2 to 255 options, get one choice and a probability for every option.
</p>

<p align="center">
  <a href="https://huggingface.co/kadirbekovvv/jevora-9b-v1"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-model-0B1220"></a>
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-3D5AFE"></a>
  <a href="docs/BENCHMARKS.md"><img alt="Decision Index public 0.3: 49.83" src="https://img.shields.io/badge/DI%20public%200.3-49.83-FFB020"></a>
  <img alt="9.13B parameters" src="https://img.shields.io/badge/params-9.13B-344054">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#use-cases">Use cases</a> ·
  <a href="#results">Results</a> ·
  <a href="#the-jevora-family">Jevora family</a> ·
  <a href="https://huggingface.co/kadirbekovvv/jevora-9b-v1">Details on Hugging Face</a>
</p>

## What it does

One forward pass, no generated text. The context carries the whole task, the options are the
answers you accept, and the response is the zero-based index of the chosen option plus one
probability per option, in the order you sent them.

```text
POST /decision
{"context": "Route this ticket: I was charged twice for order 8841.",
 "options": ["billing", "shipping", "technical support", "account security"]}

-> {"choice": <index of the chosen option>, "probabilities": [<p0>, <p1>, <p2>, <p3>]}
```

The response shape is the real contract. Values are not shown here until they are measured on
the published package; see [Use cases](#use-cases).

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/di-comparison-dark.svg">
    <img alt="Decision Index public 0.3, skill points: GLiDE 9B 68.77, Bespoke Nimble 9B v3 57.19, Sieve 9B v2 53.35, Jevora 9B V1.6 49.83, JPT-9B 46.96, vLLM-SR Decision 2.0 Lux 9B 46.76" src="assets/charts/di-comparison-light.svg" width="760">
  </picture>
</p>

Skill points are chance-corrected and coverage-adjusted, 0 to 100; they are not accuracy.
Jevora is our own saved run on the public 0.3 panel; the other rows come from the organizers'
board snapshot of 2026-11-06. This is a descriptive comparison of separate runs, not an official
rank. Sources and hashes: [BENCHMARKS](docs/BENCHMARKS.md#model-comparison-sources),
[`assets/di-public-0.3-peers.json`](assets/di-public-0.3-peers.json).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/di-areas-dark.svg">
    <img alt="Jevora 9B V1.6 by area, skill points: Tools and automation 69.2, Retrieval and classification 54.5, Language understanding 53.8, Arts and human taste 34.5, Knowledge and reasoning 34.4" src="assets/charts/di-areas-light.svg" width="760">
  </picture>
</p>

Tools and automation is the strongest area; knowledge and reasoning is the weakest. Probabilities
are not calibrated (temperature 1). Training, loss, NLL, calibration and every caveat are on the
[model card on Hugging Face](https://huggingface.co/kadirbekovvv/jevora-9b-v1).

## Use cases

Each case is a short `context` plus the `options` you accept. Replace the text with your own.
The five requests below are also in [`examples/use-cases.jsonl`](examples/use-cases.jsonl).

| Use case | Context (short) | Options | You get |
| --- | --- | --- | --- |
| Ticket routing | "I was charged twice for order 8841..." | billing, shipping, technical support, account security | index of the team + probability per team |
| Agent tool choice | "What will the weather be in Almaty tomorrow morning?" | `get_weather(city, date)`, `web_search(query)`, `send_email(to, body)`, `calculator(expression)` | index of the next tool + probability per tool |
| Classification | "The battery lasts two days, but the screen scratches very easily." | positive, mixed, negative | index of the label + probability per label |
| Answer ranking | "How do I restart my home router?" | three candidate replies | index of the best reply + probability per reply |
| LLM judge | a source sentence and two summaries | A, B | index of the faithful summary + probability per summary |

Real outputs for these five requests have not been published yet; they will be added after a run
on the released package.

## Quick start

Python 3.13 and [uv](https://docs.astral.sh/uv/). The model package is downloaded from Hugging Face
at a pinned revision and verified before it is loaded.

```bash
git clone https://github.com/doxanocap/jevora-9b-v1.git && cd jevora-9b-v1 && uv sync --locked

REVISION=545549b8e8104f1780966ef1c13136abb32712b4
uv run --no-sync hf download kadirbekovvv/jevora-9b-v1 --revision "$REVISION" --local-dir ./models/jevora-v16
PACKAGE=./models/jevora-v16/jevora-9b-v1

make verify-package PACKAGE="$PACKAGE"
make serve PACKAGE="$PACKAGE" DEVICE=cuda      # http://127.0.0.1:8080/decision
```

```bash
curl -sS http://127.0.0.1:8080/decision -H 'content-type: application/json' \
  -d '{"context":"Milo signed invoice 19.","options":["Milo signed invoice 19.","Milo signed invoice 18."]}'
```

Input is limited to 8192 rendered tokens and oversized requests are rejected, not truncated.
There is no hosted endpoint and no authentication in the local server. Full installation notes,
download sizes and the historical V1 package are on [Hugging Face](https://huggingface.co/kadirbekovvv/jevora-9b-v1).

## The Jevora family

| Model | Base | Parameters | Decision Index public 0.3 | Status |
| --- | --- | ---: | ---: | --- |
| **Jevora 9B · V1.6** | Qwen3.5-9B | 9.13B | **49.83** | Published, this repository |
| Jevora 27B · V1.7 | Qwen3.5-27B | 27.36B | 59.52 | In preparation, not yet public |

Separate repositories and separate runs; the rows differ in base model, training run and
checkpoint, so the difference is not a controlled scaling result. The 27B score is a research
run on the same public 0.3 panel and is not yet backed by a published package.

## Links

[Model on Hugging Face](https://huggingface.co/kadirbekovvv/jevora-9b-v1) ·
[Model card](docs/MODEL_CARD.md) ·
[Benchmark contract](docs/BENCHMARKS.md) ·
[Licenses](LICENSES.md) ·
[Aggregate evidence](assets/v16-evidence.json)

Code and weights are Apache-2.0 ([LICENSE](LICENSE)); source datasets keep their own terms
([LICENSES.md](LICENSES.md), [NOTICE](NOTICE)). Training data, raw predictions and private research
tooling are not in this repository.
