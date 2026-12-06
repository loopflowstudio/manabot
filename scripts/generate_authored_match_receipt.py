"""Generate or check the canonical authored-match authority receipt."""

from __future__ import annotations

import argparse

from conformance.authored_match_receipt import write_or_check_authored_match_receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if receipt is stale")
    args = parser.parse_args()
    write_or_check_authored_match_receipt(check=args.check)


if __name__ == "__main__":
    main()
