"""Container entry point. Credentials and model paths come from the environment."""

import os
from pathlib import Path
from typing import cast

import torch
import uvicorn

from app import create_app
from redaction.models import InferenceDevice


def main() -> None:
    password = os.environ.get("CHHUPI_ACCESS_PASSWORD", "")
    if len(password) < 24:
        raise RuntimeError("Set CHHUPI_ACCESS_PASSWORD to at least 24 characters.")
    device = os.environ.get("CHHUPI_DEVICE", "cpu")
    if device not in ("cpu", "cuda"):
        raise RuntimeError("CHHUPI_DEVICE must be cpu or cuda on Linux.")
    torch.set_num_threads(int(os.environ.get("CHHUPI_CPU_THREADS", "4")))
    app = create_app(
        Path(os.environ.get("CHHUPI_MODEL_PATH", "/opt/model")),
        Path(os.environ.get("CHHUPI_ADAPTER_PATH", "/opt/adapter")),
        max_tokens=512,
        device=cast(InferenceDevice, device),
        access_password=password,
    )
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)


if __name__ == "__main__":
    main()
