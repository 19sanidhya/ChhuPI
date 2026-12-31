import sys
from types import SimpleNamespace

import pytest

from redaction import models
from redaction.core import redact


@pytest.fixture
def qwen_runtime(monkeypatch):
    response = SimpleNamespace(
        text='[{"text":"राहुल","label":"PERSON"}]', finish_reason="stop", peak_memory=0.1
    )
    tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2])
    import torch

    class Inputs(dict):
        def to(self, device):
            return self

    tokenizer.apply_chat_template = lambda *args, **kwargs: (
        Inputs(input_ids=torch.tensor([[4, 5]]), attention_mask=torch.tensor([[1, 1]]))
        if kwargs.get("return_tensors")
        else [4, 5]
    )
    tokenizer.decode = lambda tokens, **kwargs: "".join(chr(token) for token in tokens)

    class TorchModel:
        device = torch.device("cpu")
        generation_config = SimpleNamespace(eos_token_id=[1])

        def eval(self):
            return self

        def generate(self, input_ids, streamer, **kwargs):
            streamer.put(input_ids)
            token_ids = [ord(character) for character in response.text]
            if response.finish_reason == "stop":
                token_ids.append(1)
            streamer.put(torch.tensor(token_ids))
            streamer.end()
            return torch.tensor([[4, 5, *token_ids]])

    response.loaded_adapters = []

    def load_weights(path, *, adapter_path=None, device="mps"):
        response.loaded_adapters.append(adapter_path)
        return TorchModel(), tokenizer

    monkeypatch.setattr(models, "load_qwen_weights", load_weights, raising=False)
    return response


def test_qwen_predictions_use_shared_original_offset_masking(qwen_runtime):
    detector = models.load_qwen("unused-local-path")
    result = redact("Hi राहुल!", detector)
    assert result == {
        "status": "ok",
        "model_message": qwen_runtime.text,
        "masked_text": "Hi [PERSON]!",
        "spans": [{"text": "राहुल", "label": "PERSON", "start": 3, "end": 8}],
    }


def test_qwen_masks_all_repeated_mentions_from_one_text_label_pair(qwen_runtime):
    detector = models.load_qwen("unused-local-path")
    result = redact("🙂 राहुल, राहुल!", detector)
    assert result == {
        "status": "ok",
        "model_message": qwen_runtime.text,
        "masked_text": "🙂 [PERSON], [PERSON]!",
        "spans": [
            {"text": "राहुल", "label": "PERSON", "start": 2, "end": 7},
            {"text": "राहुल", "label": "PERSON", "start": 9, "end": 14},
        ],
    }


def test_qwen_ignores_offsets_in_older_model_output(qwen_runtime):
    qwen_runtime.text = '[{"text":"राहुल","label":"PERSON","start":0,"end":5}]'
    result = redact("राहुल, राहुल!", models.load_qwen("unused-local-path"))
    assert result["status"] == "ok"
    assert result["masked_text"] == "[PERSON], [PERSON]!"
    assert result["model_message"] == qwen_runtime.text


def test_invalid_json_is_a_malformed_output_failure(qwen_runtime):
    qwen_runtime.text = "Here is the JSON: []"
    result = redact("Hi राहुल!", models.load_qwen("unused"))
    assert result["status"] == "error"
    assert result["model_message"] == qwen_runtime.text
    assert result["failure"]["category"] == "malformed_output"


def test_token_limit_never_succeeds_even_if_prefix_is_valid_json(qwen_runtime):
    qwen_runtime.text = "[]"
    qwen_runtime.finish_reason = "length"
    result = redact("Hi राहुल!", models.load_qwen("unused"))
    assert result["status"] == "error"
    assert result["model_message"] == qwen_runtime.text
    assert result["failure"]["category"] == "truncation"


def test_input_budget_is_rejected_without_silent_truncation(qwen_runtime):
    result = redact("Hi राहुल!", models.load_qwen("unused", max_input_tokens=1))
    assert result["status"] == "error"
    assert result["model_message"] == ""
    assert result["failure"]["category"] == "truncation"


def test_elapsed_generation_budget_returns_timeout(qwen_runtime, monkeypatch):
    times = iter([0, 61])
    monkeypatch.setattr(models, "monotonic", lambda: next(times), raising=False)
    result = redact("Hi राहुल!", models.load_qwen("unused"))
    assert result["status"] == "error"
    assert result["model_message"] == qwen_runtime.text
    assert result["failure"]["category"] == "timeout"


def test_cli_emits_json_using_the_qwen_model(qwen_runtime, monkeypatch, capsys):
    from redaction.__main__ import main

    monkeypatch.setattr(
        sys, "argv", ["redaction", "redact", "--model", "qwen", "--text", "Hi राहुल!"]
    )
    assert main() == 0
    import json

    assert json.loads(capsys.readouterr().out)["masked_text"] == "Hi [PERSON]!"


def test_cli_no_longer_accepts_the_rules_baseline(monkeypatch):
    from redaction.__main__ import main

    monkeypatch.setattr(
        sys, "argv", ["redaction", "redact", "--model", "rules", "--text", "Hello"]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_qwen_can_reload_a_pytorch_adapter_without_losing_raw_output(qwen_runtime):
    result = redact(
        "Hi राहुल!", models.load_qwen("unused", adapter_path="saved-adapter")
    )
    assert result["status"] == "ok"
    assert result["model_message"] == qwen_runtime.text
    assert qwen_runtime.loaded_adapters == ["saved-adapter"]


def test_pytorch_failure_preserves_received_unicode_and_whitespace(
    qwen_runtime, monkeypatch
):
    import torch

    def fail_after_output(self, input_ids, streamer, **kwargs):
        streamer.put(input_ids)
        streamer.put(torch.tensor([ord(character) for character in "  अधूरा\n"]))
        raise MemoryError("native allocation failed")

    # Exercise the native-generation boundary, without large model weights.
    original_loader = models.load_qwen_weights

    def load_failing_model(*args, **kwargs):
        model, tokenizer = original_loader(*args, **kwargs)
        monkeypatch.setattr(type(model), "generate", fail_after_output)
        return model, tokenizer

    monkeypatch.setattr(models, "load_qwen_weights", load_failing_model)
    result = redact("Hi राहुल!", models.load_qwen("unused"))
    assert result["status"] == "error"
    assert result["failure"]["category"] == "memory_failure"
    assert result["model_message"] == "  अधूरा\n"


def test_real_qwen_loader_requires_mps_instead_of_falling_back_to_cpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS is required"):
        models.load_qwen_weights("unused")


def test_explicit_cuda_does_not_silently_fall_back(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        models.load_qwen_weights("unused", device="cuda")


def test_unsupported_device_fails_before_loading_weights():
    with pytest.raises(ValueError, match="Unsupported inference device"):
        models.load_qwen_weights("unused", device="tpu")
