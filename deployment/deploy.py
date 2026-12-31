"""Deploy the private CPU image with student-credit and scale-to-zero guards."""

import json
import subprocess
import tempfile
from pathlib import Path

from ghcr import CREDENTIALS, DIGEST, PACKAGE, check_private, check_pull

ROOT = Path(__file__).resolve().parents[1]
SUBSCRIPTION = "4d49c5d7-e3cf-44b8-8c80-628ce0413583"
GROUP = f"/subscriptions/{SUBSCRIPTION}/resourceGroups/chhupi-group"
ENVIRONMENT = (
    f"{GROUP}/providers/Microsoft.App/managedEnvironments/chhupi-serverless-env"
)
APP = f"{GROUP}/providers/Microsoft.App/containerApps/chhupi-redaction"
API_VERSION = "2026-07-01"


def az(*args: str):
    result = subprocess.run(
        ["az", *args, "--output", "json"], capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout) if result.stdout.strip() else None


def main() -> None:
    subscription = az(
        "rest",
        "--method",
        "get",
        "--url",
        f"https://management.azure.com/subscriptions/{SUBSCRIPTION}?api-version=2022-12-01",
    )
    policies = subscription["subscriptionPolicies"]
    if policies.get("spendingLimit") != "On" or not policies.get(
        "quotaId", ""
    ).startswith("AzureForStudents"):
        raise RuntimeError(
            "Deployment requires Azure for Students with spending limit On."
        )
    environment = az(
        "rest",
        "--method",
        "get",
        "--url",
        f"https://management.azure.com{ENVIRONMENT}?api-version={API_VERSION}",
    )
    if environment["properties"]["provisioningState"] != "Succeeded":
        raise RuntimeError("Container Apps environment is not ready.")
    credentials = json.loads((ROOT / ".deployment-secrets.json").read_text())
    if len(credentials["password"]) < 24:
        raise RuntimeError("Deployment password must contain at least 24 characters.")
    pull = json.loads(CREDENTIALS.read_text())["pull"]
    owner = check_pull(pull)
    check_private(pull, owner)
    image = f"ghcr.io/{owner}/{PACKAGE}@{DIGEST}"
    body = {
        "location": "centralindia",
        "properties": {
            "managedEnvironmentId": ENVIRONMENT,
            "workloadProfileName": "Consumption",
            "configuration": {
                "activeRevisionsMode": "Single",
                "secrets": [
                    {"name": "access-password", "value": credentials["password"]},
                    {"name": "ghcr-pull", "value": pull},
                ],
                "registries": [
                    {
                        "server": "ghcr.io",
                        "username": owner,
                        "passwordSecretRef": "ghcr-pull",
                    }
                ],
                "ingress": {
                    "external": True,
                    "targetPort": 8000,
                    "transport": "http",
                    "allowInsecure": False,
                },
            },
            "template": {
                "containers": [
                    {
                        "name": "redaction",
                        "image": image,
                        "resources": {"cpu": 4, "memory": "8Gi"},
                        "env": [
                            {"name": "CHHUPI_DEVICE", "value": "cpu"},
                            {
                                "name": "CHHUPI_ACCESS_PASSWORD",
                                "secretRef": "access-password",
                            },
                        ],
                        "probes": [
                            {
                                "type": "Startup",
                                "tcpSocket": {"port": 8000},
                                "periodSeconds": 1,
                                "failureThreshold": 240,
                            },
                            {
                                "type": "Readiness",
                                "httpGet": {"path": "/health/ready", "port": 8000},
                                "periodSeconds": 10,
                                "failureThreshold": 3,
                            },
                            {
                                "type": "Liveness",
                                "tcpSocket": {"port": 8000},
                                "periodSeconds": 30,
                                "failureThreshold": 3,
                            },
                        ],
                    }
                ],
                "scale": {
                    "minReplicas": 0,
                    "maxReplicas": 1,
                    "rules": [
                        {
                            "name": "http",
                            "http": {"metadata": {"concurrentRequests": "1"}},
                        }
                    ],
                },
            },
        },
    }
    # The ARM request contains a secret. Keep it in a private temporary file.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as request:
        json.dump(body, request)
        request.flush()
        deployed = az(
            "rest",
            "--method",
            "put",
            "--url",
            f"https://management.azure.com{APP}?api-version={API_VERSION}",
            "--body",
            "@" + request.name,
        )
    state = {
        "subscription": SUBSCRIPTION,
        "app_id": APP,
        "environment_id": ENVIRONMENT,
        "registry": "ghcr.io",
        "image": image,
        "url": "https://" + deployed["properties"]["configuration"]["ingress"]["fqdn"],
        "provisioning_state": deployed["properties"]["provisioningState"],
    }
    (ROOT / "deployment/state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
