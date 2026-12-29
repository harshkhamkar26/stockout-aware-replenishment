"""Download FreshRetailNet-50K (and LT eval metadata sample) with SHA-256 checksums."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
AUDIT_DIR = ROOT / "data" / "audits"

DOWNLOADS = [
    {
        "name": "frn50k_train",
        "repo": "Dingdong-Inc/FreshRetailNet-50K",
        "remote_path": "data/train.parquet",
        "local_path": RAW_DIR / "frn50k" / "train.parquet",
        "required": True,
    },
    {
        "name": "frn50k_eval",
        "repo": "Dingdong-Inc/FreshRetailNet-50K",
        "remote_path": "data/eval.parquet",
        "local_path": RAW_DIR / "frn50k" / "eval.parquet",
        "required": True,
    },
    {
        "name": "frnlt_eval",
        "repo": "Dingdong-Inc/FreshRetailNet-LT",
        "remote_path": "data/eval.parquet",
        "local_path": RAW_DIR / "frnlt" / "eval.parquet",
        "required": False,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Project03-DataAudit/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        done = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 20 or done == total:
                    print(f"  {dest.name}: {done/1e6:.1f}/{total/1e6:.1f} MB ({pct}%)", flush=True)
                    last_pct = pct
    tmp.replace(dest)


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC BY 4.0",
        "files": [],
    }
    for item in DOWNLOADS:
        dest: Path = item["local_path"]
        url = f"https://huggingface.co/datasets/{item['repo']}/resolve/main/{item['remote_path']}"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {item['name']} already exists at {dest} ({dest.stat().st_size/1e6:.2f} MB)")
        else:
            print(f"[download] {item['name']} from {url}")
            try:
                download_file(url, dest)
            except Exception as exc:
                print(f"[error] failed to download {item['name']}: {exc}", file=sys.stderr)
                if item["required"]:
                    return 1
                continue

        digest = sha256_file(dest)
        manifest["files"].append(
            {
                "name": item["name"],
                "repo": item["repo"],
                "url": url,
                "local_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "size_bytes": dest.stat().st_size,
                "sha256": digest,
            }
        )

    out_path = AUDIT_DIR / "download_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] wrote manifest to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
