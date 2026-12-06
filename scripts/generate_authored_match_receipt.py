"""Generate or check the canonical authored-match authority receipt."""

from __future__ import annotations

import argparse
import json

from conformance.authored_match_receipt import (
    AUTHORITY_RECEIPT_PATH,
    generate_authored_match_receipt,
    write_receipt_bytes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if receipt is stale")
    args = parser.parse_args()
    path = AUTHORITY_RECEIPT_PATH
    receipt = generate_authored_match_receipt()
    data = (
        json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode()
    if args.check:
        if not path.is_file() or path.read_bytes() != data:
            raise RuntimeError(
                f"Authored match receipt is missing or stale at {path}. "
                "Inspect the drift and run `./scripts/record-conformance`."
            )
    else:
        write_receipt_bytes(path, data)


if __name__ == "__main__":
    main()
