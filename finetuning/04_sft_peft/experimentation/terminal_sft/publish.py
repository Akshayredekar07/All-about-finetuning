"""Publish the final trained adapter as a PUBLIC HF model repo.

Creates akshayredekar77/muse-glimmer-1.5-30b-terminal-sft-lora (public) and
uploads the staging folder: adapter weights, tokenizer, README model card,
and the evidence folder. Run only after reviewing the staging README.

Usage: python publish.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO_ID = "akshayredekar77/muse-glimmer-1.5-30b-terminal-sft-lora"
STAGING = Path(__file__).parent / "publish" / "muse-glimmer-1.5-30b-terminal-sft-lora"


def main():
    from huggingface_hub import HfApi

    files = sorted(p for p in STAGING.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    print(f"staging folder: {STAGING}")
    print(f"files to upload: {len(files)} ({total / 1e6:.1f} MB total)")
    for p in files:
        print(f"  {p.relative_to(STAGING)}  ({p.stat().st_size / 1e6:.1f} MB)")
    print(f"\ntarget repo: {REPO_ID} (PUBLIC - visible to everyone)")

    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
    print("repo created (or already existed)")

    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(STAGING),
        path_in_repo=".",
    )
    print(f"upload complete: https://huggingface.co/{REPO_ID}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
