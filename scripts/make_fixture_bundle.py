"""Build the synthetic fixture bundles test-fixture-{lr,xgb,mlp}."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from churn.synthetic import build_fixture_bundles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--types", nargs="+", default=["lr", "xgb", "mlp"])
    args = parser.parse_args(argv)
    for path in build_fixture_bundles(args.out, types=tuple(args.types)):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
