import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers import models as token_models
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from redaction import models
from redaction.experiment import run_experiment


def test_continued_training_loads_parent_weights_and_preserves_parent(
    tiny_training, monkeypatch
):
    import copy

    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    from redaction import train
    from redaction.experiment import _file_hashes

    config, model, tokenizer, _ = tiny_training
    fresh_base = copy.deepcopy(model)
    first = run_experiment(config, "train")
    parent = Path(first["artifacts"]["adapter"])
    hashes = _file_hashes(parent)
    weights = load_file(str(parent / "adapter_model.safetensors"))
    original_load = PeftModel.from_pretrained

    def load_existing(*args, **kwargs):
        assert kwargs["is_trainable"] is True
        loaded = original_load(*args, **kwargs)
        state = get_peft_model_state_dict(loaded)
        assert all(torch.equal(state[key], value) for key, value in weights.items())
        return loaded

    monkeypatch.setattr(PeftModel, "from_pretrained", load_existing)
    monkeypatch.setattr(
        models, "load_qwen_weights", lambda *args, **kwargs: (fresh_base, tokenizer)
    )

    def no_new_adapter(*args, **kwargs):
        raise AssertionError("Continuation must not attach a new adapter")

    monkeypatch.setattr(train, "get_peft_model", no_new_adapter)
    config["adapter_path"] = str(parent)
    config["output_dir"] = str(Path(config["output_dir"]).parent / "continued-output")
    continued = run_experiment(config, "train")
    assert continued["status"] == "completed", continued
    child = load_file(
        str(Path(continued["artifacts"]["adapter"]) / "adapter_model.safetensors")
    )
    assert any(not torch.equal(child[key], value) for key, value in weights.items())
    assert _file_hashes(parent) == hashes
    metadata = json.loads(Path(continued["artifacts"]["metadata"]).read_text())
    assert metadata["parent_adapter_hashes"] == hashes
    assert metadata["optimizer_state"] == "fresh"


def test_continuation_rejects_output_inside_parent(tiny_training):
    config, *_ = tiny_training
    first = run_experiment(config, "train")
    config["adapter_path"] = first["artifacts"]["adapter"]
    config["output_dir"] = str(Path(config["adapter_path"]) / "child")
    result = run_experiment(config, "train")
    assert result["status"] == "failed"
    assert "separate" in result["failure_summary"]["invalid_config"]


@pytest.fixture
def tiny_training(tmp_path, monkeypatch):
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2}
    vocabulary.update(
        {
            character: index + 3
            for index, character in enumerate(chr(code) for code in range(32, 127))
        }
    )
    vocabulary["\n"] = len(vocabulary)
    raw_tokenizer = Tokenizer(token_models.WordLevel(vocabulary, unk_token="[UNK]"))
    raw_tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    raw_tokenizer.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer, pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=2048,
            pad_token_id=0,
            eos_token_id=2,
        )
    )
    original_parameters = [
        (parameter, parameter.detach().clone()) for parameter in model.parameters()
    ]
    monkeypatch.setattr(
        models, "load_qwen_weights", lambda *args, **kwargs: (model, tokenizer)
    )
    corpus_dir = tmp_path / "data"
    corpus_dir.mkdir()
    rows = [
        {
            "id": f"train-{index}",
            "text": f"Call Rahul {index}",
            "language": "en",
            "source": "fixture",
            "suite": "support",
            "split": "train",
            "spans": [{"start": 5, "end": 10, "text": "Rahul", "label": "PERSON"}],
        }
        for index in range(5)
    ]
    for split, contents in [("train", rows), ("dev", []), ("test", [])]:
        (corpus_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in contents)
        )
    config = {
        "model": "qwen",
        "data_dir": str(corpus_dir),
        "output_dir": str(tmp_path / "outputs"),
        "model_path": str(tmp_path / "base-model"),
        "model_revision": "fixture",
        "seed": 42,
        "split": "dev",
        "limit": 12,
        "max_tokens": 64,
        "training": {"sample_size": 5, "max_seq_length": 2048},
    }
    return config, model, tokenizer, original_parameters


def test_training_saves_completion_only_example_and_adapter(tiny_training):
    config, _model, tokenizer, original_parameters = tiny_training
    result = run_experiment(config, "train")
    assert result["status"] == "completed", result
    example = json.loads(Path(result["artifacts"]["example"]).read_text())
    prefix_length = example["prompt_tokens"]
    assert example["labels"][:prefix_length] == [-100] * prefix_length
    assert example["labels"][prefix_length:] == example["input_ids"][prefix_length:]
    assert (
        tokenizer.decode(example["labels"][prefix_length:])
        == example["target"] + "[EOS]"
    )
    assert all(
        torch.equal(parameter, before) for parameter, before in original_parameters
    )
    from safetensors.torch import load_file

    adapter = load_file(
        str(Path(result["artifacts"]["adapter"]) / "adapter_model.safetensors")
    )
    assert any(
        torch.count_nonzero(value) > 0
        for name, value in adapter.items()
        if "lora_B" in name
    )


def test_training_counts_and_normalizes_the_last_partial_accumulation_group(
    tiny_training,
):
    config, *_ = tiny_training
    result = run_experiment(config, "train")
    summary = json.loads(Path(result["artifacts"]["training_summary"]).read_text())
    assert summary["microbatches"] == 5
    assert summary["optimizer_updates"] == 2
    history = [
        json.loads(line)
        for line in Path(result["artifacts"]["history"]).read_text().splitlines()
    ]
    assert [step["examples"] for step in history] == [4, 1]
    assert [step["microbatches"] for step in history] == [4, 1]
    assert all(step["status"] == "updated" for step in history)
    assert summary["measured_updates"] == 0  # Tiny test is entirely in timing warm-up.
    assert summary["optimizer_updates_per_second"] is None


def test_training_rejects_overlength_examples_without_truncating_targets(tiny_training):
    config, *_ = tiny_training
    config["training"]["max_seq_length"] = 10
    result = run_experiment(config, "train")
    assert result["status"] == "failed"
    assert "exceeds max_seq_length" in result["failure_summary"]["training_failure"]
    assert "adapter" not in result["artifacts"]


def test_padding_is_ignored_by_attention_and_training_loss(tiny_training):
    config, *_ = tiny_training
    corpus_path = Path(config["data_dir"]) / "train.jsonl"
    rows = [json.loads(line) for line in corpus_path.read_text().splitlines()]
    rows[1]["text"] += " extra context"
    corpus_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config["training"]["micro_batch_size"] = 5
    result = run_experiment(config, "train")
    preview = json.loads(Path(result["artifacts"]["example"]).read_text())
    batch = preview["first_batch"]
    assert any(0 in mask for mask in batch["attention_mask"])
    for labels, mask in zip(batch["labels"], batch["attention_mask"], strict=True):
        assert all(
            label == -100
            for label, active in zip(labels, mask, strict=True)
            if not active
        )

    for input_ids, mask in zip(
        batch["input_ids"], batch["attention_mask"], strict=True
    ):
        assert all(
            token == 0
            for token, active in zip(input_ids, mask, strict=True)
            if not active
        )


def test_accumulated_gradients_match_an_equivalent_full_batch(
    tiny_training, monkeypatch
):
    import copy

    config, model, tokenizer, _ = tiny_training
    fresh_model = copy.deepcopy(model)
    first = run_experiment(config, "train")
    monkeypatch.setattr(
        models, "load_qwen_weights", lambda *args, **kwargs: (fresh_model, tokenizer)
    )
    config["training"]["micro_batch_size"] = 4
    config["training"]["gradient_accumulation_steps"] = 1
    second = run_experiment(config, "train")
    from safetensors.torch import load_file

    accumulated = load_file(
        str(Path(first["artifacts"]["adapter"]) / "adapter_model.safetensors")
    )
    full_batch = load_file(
        str(Path(second["artifacts"]["adapter"]) / "adapter_model.safetensors")
    )
    assert accumulated.keys() == full_batch.keys()
    assert all(
        torch.allclose(accumulated[name], full_batch[name], atol=1e-6, rtol=1e-4)
        for name in accumulated
    )


def test_saved_adapter_reloads_to_the_same_predictions(tiny_training):
    import copy

    from peft import PeftModel

    config, model, _tokenizer, _ = tiny_training
    fresh_model = copy.deepcopy(model)
    result = run_experiment(config, "train")
    reloaded = PeftModel.from_pretrained(fresh_model, result["artifacts"]["adapter"])
    model.eval()
    reloaded.eval()
    inputs = torch.tensor([[5, 6, 7]])
    with torch.inference_mode():
        expected = model(inputs).logits
        actual = reloaded(inputs).logits
    assert torch.allclose(expected, actual, atol=1e-6)
    assert (Path(result["artifacts"]["adapter"]) / "tokenizer.json").is_file()


def test_nonfinite_loss_stops_training_without_saving_an_adapter(
    tiny_training, monkeypatch
):
    from types import SimpleNamespace

    config, model, *_ = tiny_training
    monkeypatch.setattr(
        model,
        "forward",
        lambda **kwargs: SimpleNamespace(
            loss=torch.tensor(float("nan"), requires_grad=True)
        ),
    )
    result = run_experiment(config, "train")
    assert result["status"] == "failed"
    assert "Non-finite training loss" in result["failure_summary"]["training_failure"]
    assert not list(
        Path(config["output_dir"]).glob("*/adapter/adapter_model.safetensors")
    )
    history_paths = list(Path(config["output_dir"]).glob("*/training-history.jsonl"))
    assert json.loads(history_paths[0].read_text())["status"] == "nonfinite_loss"


@pytest.mark.parametrize(
    "settings",
    [
        {"gradient_accumulation_steps": 0},
        {"micro_batch_size": True},
        {"learning_rate": float("nan")},
        {"epochs": -1},
        {"unknown": 3},
    ],
)
def test_invalid_training_settings_fail_before_loading_weights(
    tiny_training, settings, monkeypatch
):
    config, *_ = tiny_training
    config["training"].update(settings)

    def unavailable(*args, **kwargs):
        raise AssertionError("Invalid configuration reached model loading")

    monkeypatch.setattr(models, "load_qwen_weights", unavailable)
    result = run_experiment(config, "train")
    assert result["status"] == "failed"
    assert "invalid_config" in result["failure_summary"]


def test_repeated_training_mentions_use_one_text_label_pair(tiny_training):
    config, *_ = tiny_training
    repeated = {
        "id": "repeated",
        "text": "Rahul Rahul",
        "language": "en",
        "source": "fixture",
        "suite": "support",
        "split": "train",
        "spans": [
            {"text": "Rahul", "label": "PERSON", "start": 0, "end": 5},
            {"text": "Rahul", "label": "PERSON", "start": 6, "end": 11},
        ],
    }
    (Path(config["data_dir"]) / "train.jsonl").write_text(json.dumps(repeated) + "\n")
    config["training"]["sample_size"] = 1
    result = run_experiment(config, "train")
    preview = json.loads(Path(result["artifacts"]["example"]).read_text())
    assert json.loads(preview["target"]) == [{"text": "Rahul", "label": "PERSON"}]


def test_adapter_revision_mismatch_is_rejected_before_loading_weights(
    tiny_training, monkeypatch
):
    config, *_ = tiny_training
    trained = run_experiment(config, "train")
    config["adapter_path"] = trained["artifacts"]["adapter"]
    config["model_revision"] = "different-base-revision"

    def unavailable(*args, **kwargs):
        raise AssertionError("Revision mismatch reached model loading")

    monkeypatch.setattr(models, "load_qwen_weights", unavailable)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "revisions differ" in result["failure_summary"]["invalid_config"]


@pytest.mark.parametrize("metadata", [{}, []])
def test_malformed_adapter_metadata_is_a_visible_configuration_failure(
    tiny_training, metadata
):
    config, *_ = tiny_training
    trained = run_experiment(config, "train")
    adapter_path = Path(trained["artifacts"]["adapter"])
    (adapter_path / "training_metadata.json").write_text(json.dumps(metadata))
    config["adapter_path"] = str(adapter_path)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "invalid_config" in result["failure_summary"]
