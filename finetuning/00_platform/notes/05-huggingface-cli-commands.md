# 05 - Hugging Face CLI command reference (basic, one by one)

- Applies to `huggingface-hub` 2.x (this repo pins `huggingface-hub==2.5.0`), where the CLI is **`hf`**. `huggingface-cli` still works as an alias, but its old subcommands were removed in 1.0 - use `hf`.
- Docs: https://huggingface.co/docs/huggingface_hub/guides/cli
- Safety: never paste a token into chat or a script. Use `hf auth login` (browser) or reference the env var: `hf auth login --token "$HF_WRITE_TOKEN"`.

## 0. install and check

```bash
uv pip install -U huggingface_hub     # already in requirements.txt
hf --version                           # verify the CLI
hf --help                              # top-level command groups
```

## 1. auth

```bash
hf auth login                  # browser flow, stores token in ~/.huggingface/token
hf auth login --token "$HF_WRITE_TOKEN"   # non-interactive, from .env / env var
hf auth whoami                 # which user + token type (read / write / fine-grained)
hf auth list                   # all stored tokens
hf auth logout                 # remove the stored token
```

Token rules: a **write** token also grants **read**. Push/upload needs write. Gated repos additionally need the license accepted on the repo page. Create/revoke tokens at https://huggingface.co/settings/tokens.

## 2. list what you have (repos, results of listing)

```bash
hf repos ls --author me                          # all my repos
hf repos ls --author me --repo-type model         # models only (--repo-type dataset|space)
hf repos ls --search qwen                        # search the Hub
hf models ls --filter text-generation --sort downloads   # trending models
hf datasets ls --author HuggingFace
hf spaces ls --author me
hf models info Qwen/Qwen3-4B-Instruct-2507        # one model's metadata (gated? tags? files?)
hf repos files Qwen/Qwen3-4B-Instruct-2507        # list files in a repo
```

## 3. download

```bash
hf download Qwen/Qwen3-4B-Instruct-2507                          # whole repo into the HF cache
hf download Qwen/Qwen3-4B-Instruct-2507 tokenizer.json          # one file
hf download Qwen/Qwen3-4B-Instruct-2507 --include "*.safetensors" # filter
hf download Qwen/Qwen3-4B-Instruct-2507 --repo-type dataset    # datasets work the same
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir ./models/    # plain directory instead of cache
```

## 4. upload / create / delete

```bash
hf repos create my-model --private                 # create a repo (model; --type dataset|space)
hf upload my-user/my-model ./local-folder/         # upload files (needs write token)
hf upload my-user/my-model ./adapter/ --repo-type model
hf repos delete-files my-user/my-model old.bin    # delete single files
hf repos delete my-user/my-model                   # delete a whole repo (asks for confirmation)
```

## 5. buckets (S3-like object storage on the Hub)

Buckets are non-versioned, mutable object storage (checkpoints, logs, shards) - unlike git-based repos. URIs look like `hf://buckets/<namespace>/<bucket>/<path>`.

```bash
hf buckets ls                                     # list my buckets (id, private, size, files)
hf buckets ls --search my                        # filter by name
hf buckets create my-bucket                       # create (add --private, or my-org/name for an org)
hf buckets ls my-user/my-bucket                   # list files in a bucket
hf buckets ls my-user/my-bucket -R                  # recursive
hf buckets cp ./model.safetensors hf://buckets/my-user/my-bucket/models/model.safetensors   # upload
hf buckets cp hf://buckets/my-user/my-bucket/models/model.safetensors ./local.bin         # download
hf buckets sync ./data hf://buckets/my-user/my-bucket/data   # sync a directory up
hf buckets rm my-user/my-bucket/old.bin            # remove one file
hf buckets rm my-user/my-bucket/logs/ --recursive  # remove a prefix
hf buckets rm my-user/my-bucket --dry-run          # preview first
```

Python equivalents: `list_buckets()`, `create_bucket()`, `upload_file_to_bucket()` etc. in `huggingface_hub`.

## 6. local cache (what hf download filled)

```bash
hf cache ls                     # cached repos + sizes
hf cache ls --revisions          # per-revision detail
hf cache rm Qwen/Qwen3-4B-Instruct-2507   # remove one repo from cache
hf cache prune                  # remove detached revisions
hf cache verify Qwen/Qwen3-4B-Instruct-2507   # checksum files
hf cache delete --help          # interactive cleanup
```

## 7. environment / debugging

```bash
hf env          # versions, token presence, cache dir, endpoints - paste this in bug reports
hf <command> --help   # every command group has its own help
```

## One-by-one session plan

1. `hf --version`, `hf auth whoami` - confirm CLI + token
2. `hf repos ls --author me` - see my repos
3. `hf models info Qwen/Qwen3-4B-Instruct-2507` + `hf repos files ...` - inspect without downloading
4. `hf download ... tokenizer.json` - small download test
5. `hf buckets ls` / `hf buckets create` - try a bucket
6. `hf cache ls` - see what downloads used
