"""Check authentication, browser UI, and multilingual real-model redaction."""

import argparse
import base64
import json
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    credentials = json.loads((ROOT / ".deployment-secrets.json").read_text())
    authorization = (
        "Basic "
        + base64.b64encode(
            f"{credentials['username']}:{credentials['password']}".encode()
        ).decode()
    )
    started = monotonic()
    try:
        with urlopen(args.url + "/", timeout=240):
            raise AssertionError("Unauthenticated UI access was permitted.")
    except HTTPError as exc:
        assert exc.code == 401, exc.code
    results = {
        "url": args.url,
        "unauthenticated_seconds": monotonic() - started,
        "messages": [],
    }
    print("Authentication protection verified.", flush=True)
    with urlopen(
        Request(args.url + "/", headers={"Authorization": authorization}), timeout=240
    ) as response:
        assert "<title>Chhupi" in response.read().decode()
    print("Authenticated browser HTML verified.", flush=True)
    for text, expected in [
        ("My email is anil@example.com.", "My email is [EMAIL]."),
        ("मेरा नाम राहुल है।", "मेरा नाम [PERSON] है।"),
        ("Mera phone 9876543210 hai.", "Mera phone [PHONE] hai."),
    ]:
        started = monotonic()
        request = Request(
            args.url + "/redact",
            data=json.dumps({"text": text}).encode(),
            headers={
                "Authorization": authorization,
                "Content-Type": "application/json",
            },
        )
        with urlopen(request, timeout=240) as response:
            result = json.load(response)
        assert result == {"masked_text": expected}, result
        results["messages"].append(
            {"input": text, **result, "seconds": monotonic() - started}
        )
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print(f"Redaction verified in {monotonic() - started:.2f}s.", flush=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
