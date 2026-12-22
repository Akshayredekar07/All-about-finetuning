"""Publish the static write-up space for the terminal SFT project.

Creates akshayredekar77/muse-glimmer-terminal-sft (public, static SDK) and
uploads the space/ folder: index.html write-up, README frontmatter, data.json.
Run only after reviewing space/index.html in a browser.

Usage: python publish_space.py
"""

import sys
from pathlib import Path

reconfigure_stdout = getattr(sys.stdout, "reconfigure", None)
if callable(reconfigure_stdout):
    reconfigure_stdout(encoding="utf-8")

REPO_ID = "akshayredekar77/muse-glimmer-terminal-sft"
SPACE_DIR = Path(__file__).parent / "space"


def main():
    from huggingface_hub import HfApi

    files = sorted(p for p in SPACE_DIR.rglob("*") if p.is_file())
    print(f"space folder: {SPACE_DIR}")
    for p in files:
        print(f"  {p.relative_to(SPACE_DIR)}  ({p.stat().st_size / 1e3:.1f} KB)")
    print(f"\ntarget space: {REPO_ID} (PUBLIC static space)")

    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="space", space_sdk="static",
                    private=False, exist_ok=True)
    print("space created (or already existed)")

    api.upload_folder(repo_id=REPO_ID, repo_type="space",
                      folder_path=str(SPACE_DIR), path_in_repo=".")
    print(f"upload complete: https://huggingface.co/spaces/{REPO_ID}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
