"""Publish the verified image privately and validate the Azure pull credential."""

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

CREDENTIALS = Path(__file__).resolve().parent / ".private" / "ghcr.json"
LOCAL_INDEX = "sha256:f2f569569439b03200e93c6f880a621f2165a535c6ebeb5c4aa12102fc436987"
DIGEST = "sha256:0eb2c60a112c782cdcfa53e797dbe2b0dd79167e3d5bd9fee991152f6bac998b"
PACKAGE = "chhupi-redaction-f2f569569439"


def github(path, token):
    req = Request(
        "https://api.github.com" + path, headers={"Authorization": "Bearer " + token}
    )
    with urlopen(req, timeout=30) as response:
        scopes = {
            s.strip() for s in response.headers.get("X-OAuth-Scopes", "").split(",")
        }
        return json.load(response), scopes


def check_pull(token):
    user, scopes = github("/user", token)
    if scopes != {"read:packages"}:
        raise ValueError("Use a classic Azure pull token scoped only to read:packages.")
    return user["login"].lower()


def check_private(token, owner, *, allow_missing=False):
    try:
        info, _ = github("/user/packages/container/" + PACKAGE, token)
    except HTTPError as error:
        if allow_missing and error.code == 404:
            return
        raise
    if info["visibility"] != "private" or info["owner"]["login"].lower() != owner:
        raise ValueError(
            "The package must be private and owned by the current account."
        )


def publish():
    tokens = json.loads(CREDENTIALS.read_text())
    owner = check_pull(tokens["pull"])
    user, scopes = github("/user", tokens["upload"])
    if user["login"].lower() != owner or "write:packages" not in scopes:
        raise ValueError(
            "Both tokens must belong to one account with package upload access."
        )
    check_private(tokens["upload"], owner, allow_missing=True)
    target = f"ghcr.io/{owner}/{PACKAGE}"
    with tempfile.TemporaryDirectory() as folder:
        env = os.environ.copy()
        env.pop("DOCKER_CONTEXT", None)
        env["DOCKER_HOST"] = "unix://" + str(
            Path.home() / ".colima/default/docker.sock"
        )
        env["DOCKER_CONFIG"] = folder

        def docker(*args):
            return subprocess.run(
                ["docker", *args],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            ).stdout.strip()

        if (
            docker("image", "inspect", "chhupi:v1", "--format", "{{.Id}}")
            != LOCAL_INDEX
        ):
            raise ValueError("Local image digest mismatch.")
        docker("tag", "chhupi:v1", target + ":v1")
        for role in ("upload", "pull"):
            encoded = base64.b64encode(f"{owner}:{tokens[role]}".encode()).decode()
            config = Path(folder) / "config.json"
            config.write_text(json.dumps({"auths": {"ghcr.io": {"auth": encoded}}}))
            if role == "upload":
                print("Pushing", target, flush=True)
                docker("push", "--platform", "linux/amd64", target + ":v1")
            else:
                check_private(tokens["pull"], owner)
                docker("pull", "--platform", "linux/amd64", target + "@" + DIGEST)
            config.unlink()
    print("Verified private package and read-only pull:", target + "@" + DIGEST)


if __name__ == "__main__":
    publish()
