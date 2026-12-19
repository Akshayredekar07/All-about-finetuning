# 05 - Command reference: uv environment + HF CLI (reusable cheat sheet)

All commands verified against current docs (huggingface-hub 2.x). Never paste a real token into a file or chat - always reference the env var, e.g. `"$HF_WRITE_TOKEN"`. Tokens: https://huggingface.co/settings/tokens (revoke any token that was ever pasted in chat).

## 0. environment setup with uv (repo root, nothing is ever uninstalled)

```bash
cd /d/All-about-finetuning
uv venv --python 3.12        # default folder name is .venv (uv venv with no path = .venv); flag is --python
# if .venv exists and is locked (Access denied): close VS Code, then rmdir /s /q .venv (cmd) or Remove-Item -Recurse -Force .venv (PS), re-run above
# alternative name if you cannot clear .venv:  uv venv --python 3.12 venv
# install without activating:  uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install -r requirements.txt               # locked deps; uv pip install never removes packages
uv pip install python-dotenv jupyter ipykernel # notebook extras (python-dotenv is NOT in requirements.txt)
uv pip install bitsandbytes trl peft            # only on the HF cloud GPU runner (labs 03-09)
```

- `uv pip install` only adds; it never uninstalls existing packages. (`uv add` in a uv *project* does an exact sync and removes "extraneous" packages unless you pass `--inexact`; this repo has no pyproject.toml, so use `uv pip` here.)
- In VS Code, select the venv interpreter (`.venv\Scripts\python.exe` or `venv\Scripts\python.exe`) as the notebook kernel.

## 1. HF auth via CLI

```bash
hf auth login                                   # browser flow, stores token in ~/.huggingface/token
hf auth login --token "$HF_WRITE_TOKEN"         # non-interactive, from .env / env var
hf auth whoami                                  # user + token type (read / write / fine-grained)
hf auth list                                   # stored tokens (masked)
hf auth logout
# alternative without CLI login: export HF_TOKEN="$HF_WRITE_TOKEN"  (huggingface_hub reads HF_TOKEN automatically)
```

Token rules: a **write** token also grants **read**; push/upload needs write; gated repos additionally need the license accepted on the repo page. `hf` is the current CLI; `huggingface-cli` is an alias (old subcommands removed in hub 1.0).

## 2. list repos / inspect (hub 2.x: listing lives under models/datasets/spaces, NOT `hf repos ls`)

```bash
hf models ls --author me                         # my models
hf datasets ls --author me                      # my datasets
hf spaces ls --author me                        # my Spaces
hf models ls --search qwen --sort downloads --limit 20
hf models ls --filter text-generation
hf models info Qwen/Qwen3-4B-Instruct-2507      # metadata + file list of one repo
hf datasets info HuggingFaceH4/ultrachat_200k
hf spaces info my-user/my-space
# NOTE: in hub 2.x `hf repos` has NO ls/files (only: create, delete, delete-files, branch, tag, move, duplicate, settings)
```

## 3. download

```bash
hf download Qwen/Qwen3-4B-Instruct-2507                           # whole repo to HF cache
hf download Qwen/Qwen3-4B-Instruct-2507 tokenizer.json           # one file
hf download Qwen/Qwen3-4B-Instruct-2507 --include "*.safetensors"
hf download Qwen/Qwen3-4B-Instruct-2507 --repo-type dataset
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir ./models/
```

## 4. upload / create / delete

```bash
hf repos create my-model --private
hf upload my-user/my-model ./local-folder/
hf upload my-user/my-model ./adapter/ --repo-type model
hf repos delete-files my-user/my-model old.bin
hf repos delete my-user/my-model
```

## 5. buckets (S3-like object storage; URIs hf://buckets/<namespace>/<bucket>/<path>)

```bash
hf buckets ls                                   # my buckets
hf buckets ls --search train
hf buckets create my-bucket                     # add --private, or my-org/name for an org
hf buckets list my-user/my-bucket              # files in a bucket
hf buckets ls my-user/my-bucket -R -h           # recursive, human-readable
hf buckets cp ./model.safetensors hf://buckets/my-user/my-bucket/models/model.safetensors   # upload
hf buckets cp hf://buckets/my-user/my-bucket/models/model.safetensors ./local.bin          # download
cat config.json | hf buckets cp - hf://buckets/my-user/my-bucket/config.json               # stdin
hf buckets sync ./data hf://buckets/my-user/my-bucket/data                                 # dir -> bucket
hf buckets sync hf://buckets/my-user/my-bucket/data ./data                                 # bucket -> dir
hf buckets rm my-user/my-bucket/old.bin
hf buckets rm my-user/my-bucket/logs/ --recursive
hf buckets rm my-user/my-bucket --dry-run
hf buckets rm my-user/my-bucket                         # delete bucket
```

Buckets = non-versioned, mutable storage for checkpoints/logs/shards. Repos (git-based) = final published artifacts. Python: `list_buckets()`, `create_bucket()`, `upload_file_to_bucket()`, ... in `huggingface_hub`.

## 6. local cache

```bash
hf cache ls
hf cache ls --revisions
hf cache rm Qwen/Qwen3-4B-Instruct-2507
hf cache prune
hf cache verify Qwen/Qwen3-4B-Instruct-2507
```

## 7. debug

```bash
hf --version
hf env                                          # paste this in bug reports
hf <command> --help
```

## 8. run the stage-04 labs

```bash
# locally (CPU): labs 01 (loss math), 02 (VRAM calc), 03 (Hub inspection + Inference API smoke test)
uv pip install jupyter ipykernel python-dotenv
jupyter lab finetuning/04_sft_peft/labs/01_lora_from_scratch.ipynb

# GPU labs 04-09: run inside a HF Space / GPU Endpoint with a GPU, not locally
# there: uv pip install torch transformers trl peft bitsandbytes accelerate datasets python-dotenv
```

## One-by-one session plan

1. `hf --version`, `hf auth whoami`
2. `hf models ls --author me` (and datasets/spaces)
3. `hf models info Qwen/Qwen3-4B-Instruct-2507`
4. `hf download Qwen/Qwen3-4B-Instruct-2507 tokenizer.json`
5. `hf buckets ls` / `hf buckets create my-bucket`
6. `hf cache ls`
