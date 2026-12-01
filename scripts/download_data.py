"""Download the commit-pinned IBM Telco CSV and pin its SHA-256 in data/manifest.json.

First run: records the hash. Later runs: the hash must match (exit 2 otherwise, nothing replaced,
unless --accept-new-hash). Validation failure exits 3 and prints every failed check.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from churn.config import REPO_ROOT, load_schema
from churn.data import DataValidationError, load_raw, sha256_file, validate, write_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="copy this file instead of downloading")
    parser.add_argument("--accept-new-hash", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="default: schema data.path")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifest.json")
    args = parser.parse_args(argv)

    schema = load_schema()
    url = schema["data"]["url"]
    out = args.out or REPO_ROOT / schema["data"]["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".telco-", suffix=".csv", dir=out.parent)
    tmp = Path(tmp_name)
    try:
        with open(fd, "wb") as dst:
            if args.local:
                with open(args.local, "rb") as src:
                    shutil.copyfileobj(src, dst)
            else:
                print(f"downloading {url}")
                with urllib.request.urlopen(url, timeout=60) as resp:
                    shutil.copyfileobj(resp, dst)
        sha = sha256_file(tmp)
        print(f"sha256 {sha} ({tmp.stat().st_size} bytes)")

        manifest = json.loads(args.manifest.read_text()) if args.manifest.exists() else None
        if manifest and manifest["sha256"] != sha and not args.accept_new_hash:
            print(
                f"hash mismatch: manifest has {manifest['sha256']}; nothing replaced "
                "(re-run with --accept-new-hash to accept a new file)",
                file=sys.stderr,
            )
            return 2
        try:
            df = load_raw(tmp)
            validate(df, schema, strict=True)
        except DataValidationError as exc:
            print(exc, file=sys.stderr)
            return 3

        tmp.replace(out)
        if manifest is None or manifest["sha256"] != sha:
            write_manifest(out, df, args.manifest, url)
            print(f"recorded {args.manifest}")
        else:
            print("hash verified against the manifest")
        print(f"{out}: {len(df)} rows")
        return 0
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
