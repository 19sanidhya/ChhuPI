"""Command-line entry point for the local redaction experiment."""

import argparse
import json
from pathlib import Path

from .core import redact
from .experiment import run_experiment
from .models import load_qwen


def main() -> int:
    argument_parser = argparse.ArgumentParser(prog="python -m redaction")
    subcommands = argument_parser.add_subparsers(dest="command", required=True)
    redact_command = subcommands.add_parser("redact", help="Redact one message.")
    redact_command.add_argument("--model", choices=["qwen"], default="qwen")
    redact_command.add_argument("--model-path")
    redact_command.add_argument("--max-tokens", type=int, default=512)
    redact_command.add_argument("--text", required=True)
    redact_command.add_argument("--adapter-path")
    evaluate_command = subcommands.add_parser(
        "evaluate", help="Evaluate a local model on held-out data."
    )
    evaluate_command.add_argument("--config", required=True)
    train_command = subcommands.add_parser(
        "train", help="Train Qwen LoRA on local training data."
    )
    train_command.add_argument("--config", required=True)
    arguments = argument_parser.parse_args()
    if arguments.command in {"train", "evaluate"}:
        experiment_result = run_experiment(arguments.config, arguments.command)
        print(json.dumps(experiment_result, ensure_ascii=False))
        return 1 if experiment_result["status"] == "failed" else 0
    try:
        model_path = arguments.model_path or str(
            Path.home() / "personal_m3" / "llm_models" / "Qwen3-1.7B"
        )
        detector = load_qwen(
            model_path,
            max_tokens=arguments.max_tokens,
            adapter_path=arguments.adapter_path,
        )
    except Exception as exc:  # noqa: BLE001 -- structured CLI failure for external model loading
        print(
            json.dumps(
                {
                    "status": "error",
                    "failure": {"category": "model_load_failure", "reason": str(exc)},
                }
            )
        )
        return 1
    redaction_result = redact(arguments.text, detector)
    print(json.dumps(redaction_result, ensure_ascii=False))
    return 0 if redaction_result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
