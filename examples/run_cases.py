"""Run the use-case requests from a JSONL file against one verified package.

Each line of the input has `id`, `context` and `options`. The output is one JSON
document with the `choice` (zero-based index) and `probabilities` per request.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from jevora.model import decision, load_release_package


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"output already exists: {args.output}")
    device = torch.device(args.device)
    model, tokenizer, metadata, temperature = load_release_package(args.package, device)
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for case in cases:
        choice, probabilities, tokens = decision(
            model, tokenizer, case["context"], case["options"], metadata["max_length"],
            device, metadata.get("prompt_version", "jevora-v0.1-choice"), temperature,
        )
        results.append({"id": case["id"], "options": case["options"], "choice": choice,
                        "probabilities": probabilities, "rendered_tokens": tokens})
    document = {"temperature": temperature, "cases": results}
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"USE_CASES_DONE n={len(results)} output={args.output}")


if __name__ == "__main__":
    main()
