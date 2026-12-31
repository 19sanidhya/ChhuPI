"""Observe automatic scale-to-zero without sending traffic to the application."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

from deploy import API_VERSION, APP, az


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observations = []
    started = monotonic()
    while monotonic() - started < 900:
        revisions = az(
            "rest",
            "--method",
            "get",
            "--url",
            f"https://management.azure.com{APP}/revisions?api-version={API_VERSION}",
        )["value"]
        count = sum(revision["properties"]["replicas"] for revision in revisions)
        observation = {
            "utc": datetime.now(UTC).isoformat(),
            "elapsed_seconds": round(monotonic() - started, 2),
            "replicas": count,
        }
        if count == 0:
            for revision in revisions:
                replicas = az(
                    "rest",
                    "--method",
                    "get",
                    "--url",
                    f"https://management.azure.com{APP}/revisions/{revision['name']}/replicas?api-version={API_VERSION}",
                )["value"]
                if replicas:
                    raise RuntimeError("Revision count and replica list disagree.")
            observation["empty_replica_lists_verified"] = True
        observations.append(observation)
        args.output.write_text(json.dumps(observations, indent=2) + "\n")
        print(json.dumps(observation), flush=True)
        if count == 0:
            return
        sleep(30)
    raise RuntimeError("The application has not scaled to zero after 15 minutes.")


if __name__ == "__main__":
    main()
