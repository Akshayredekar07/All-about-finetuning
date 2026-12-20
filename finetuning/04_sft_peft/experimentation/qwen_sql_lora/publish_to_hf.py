# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch==2.8.0", "transformers==4.56.2", "peft==0.17.1",
#   "accelerate==1.10.1", "huggingface_hub==0.35.3", "numpy==2.2.6",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Merge the verified 3k adapter, validate the full checkpoint, then upload privately."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil

MODEL_CARD = ""  # filled by build_hf_job.py --publish-full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_repo", default="akshayredekar77/qwen3-0.6b-sql-lora-runs")
    parser.add_argument("--source_run", default="full-6b279780b24e6835cb5bdbde")
    parser.add_argument("--source_revision", default="2a1cc69a5636f2140d9cd81048442316555f1b8b")
    parser.add_argument("--target_repo", default="akshayredekar77/qwen3-0.6b-sql-lora-merged")
    args = parser.parse_args()
    card = MODEL_CARD
    if not card:
        card_path = Path(__file__).resolve().parent / "README.md"
        if not card_path.is_file():
            parser.error("Build with build_hf_job.py --publish-full before cloud submission")
        card = card_path.read_text(encoding="utf-8")
    if not card.startswith("---") or "library_name: transformers" not in card:
        parser.error("README.md must be the full-model Transformers card")
    if not os.environ.get("HF_TOKEN"):
        parser.error("Forward authentication using --secrets HF_TOKEN")
    if not args.source_run or "/" in args.source_run or ".." in args.source_run:
        parser.error("source_run must be a run folder name")
    if args.target_repo == args.source_repo:
        parser.error("The release must not overwrite the source archive")

    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.repo_exists(args.target_repo):
        raise RuntimeError(f"Target already exists; refusing to overwrite {args.target_repo}")
    prefix = f"runs/{args.source_run}"
    print(f"Downloading saved run at immutable revision {args.source_revision}", flush=True)
    snapshot = Path(snapshot_download(
        args.source_repo, revision=args.source_revision, token=os.environ["HF_TOKEN"],
        allow_patterns=[f"{prefix}/adapter/*", f"{prefix}/training/run_summary.json",
                        f"{prefix}/results/eval_summary.json", f"{prefix}/logs/job_status.json"],
    ))
    run = snapshot / prefix
    summary = json.loads((run / "training/run_summary.json").read_text())
    status = json.loads((run / "logs/job_status.json").read_text())
    scores = json.loads((run / "results/eval_summary.json").read_text())
    if status["status"] != "completed" or status["data"]["train_rows"] != 3000:
        raise RuntimeError("Expected the verified completed 3000-example training run")
    if scores["sft"]["n"] != 600 or scores["sft"]["exec_acc"] != 345:
        raise RuntimeError("Source scores differ from the release card")
    adapter = run / "adapter"
    config = json.loads((adapter / "adapter_config.json").read_text())
    base_id = config["base_model_name_or_path"]
    base_revision = summary["model_revision"]
    print(f"Loading exact base: {base_id}@{base_revision} on CPU in FP32", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter))
    base = AutoModelForCausalLM.from_pretrained(base_id, revision=base_revision,
        dtype=torch.float32, device_map="cpu", attn_implementation="eager")
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    prompts = [
        "Schema:\nCREATE TABLE employees (id INTEGER, name TEXT);\n\nQuestion: How many employees are there?\n\nReturn only the SQL query.",
        "Schema:\nCREATE TABLE books (id INTEGER, title TEXT, year INTEGER);\n\nQuestion: List book titles published after 2020.\n\nReturn only the SQL query.",
    ]
    inputs = []
    for prompt in prompts:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs.append(tokenizer(text, return_tensors="pt"))

    def logits(current):
        with torch.no_grad():
            return [current(**item).logits[:, -1, :].detach().clone() for item in inputs]

    reference = logits(model)
    print("Merging trained adapter into base weights with safe_merge=True", flush=True)
    merged = model.merge_and_unload(safe_merge=True).eval()
    validations = []

    def check(label, current):
        for i, (expected, actual) in enumerate(zip(reference, logits(current))):
            error = float((expected - actual).abs().max())
            passed = bool(torch.allclose(expected, actual, atol=1e-4, rtol=1e-4))
            validations.append({"check": label, "prompt": i, "max_abs_logit_error": error, "passed": passed})
            print(f"{label}, prompt {i}: max_logit_error={error:.8f}, passed={passed}", flush=True)
            if not passed:
                raise RuntimeError("Merge validation failed; no release was uploaded")

    check("adapter_vs_merged", merged)
    out = Path("merged-release")
    if out.exists():
        raise RuntimeError("Output directory already exists; refusing to mix checkpoints")
    out.mkdir()
    merged.save_pretrained(out, safe_serialization=True, max_shard_size="1GB")
    tokenizer.save_pretrained(out)
    if (out / "adapter_config.json").exists() or (out / "adapter_model.safetensors").exists():
        raise RuntimeError("Output is still an adapter rather than a full model")
    del model, base, merged
    gc.collect()
    print("Reloading full checkpoint locally without PEFT", flush=True)
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32,
        device_map="cpu", local_files_only=True, attn_implementation="eager").eval()
    check("adapter_vs_saved_full_model", reloaded)
    with torch.no_grad():
        generated = reloaded.generate(**inputs[0], max_new_tokens=64, do_sample=False)
    smoke_output = tokenizer.decode(generated[0][inputs[0]["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Full-model generation smoke check: {smoke_output}", flush=True)
    del reloaded
    gc.collect()

    (out / "README.md").write_text(card, encoding="utf-8")
    # Preserve the exact upstream license, plus NOTICE when provided.
    for name in api.list_repo_files(base_id, revision=base_revision):
        if name in ("LICENSE", "LICENSE.txt", "NOTICE", "NOTICE.txt"):
            shutil.copyfile(hf_hub_download(base_id, name, revision=base_revision), out / name)
    if not any((out / name).exists() for name in ("LICENSE", "LICENSE.txt")):
        raise RuntimeError("Upstream license missing; no release was uploaded")
    shutil.copyfile(run / "training/run_summary.json", out / "training_summary.json")
    shutil.copyfile(run / "results/eval_summary.json", out / "adapter_eval_summary.json")
    provenance = {"source_repo": args.source_repo, "source_run": args.source_run,
        "source_revision": args.source_revision, "base_model": base_id, "base_revision": base_revision,
        "release_format": "merged full Transformers model", "dtype": "float32",
        "merge_checks": validations, "generation_smoke_output": smoke_output,
        "evaluation_note": "600-question scores describe the original BF16 adapter runtime; merged FP32 checkpoint has smoke/logit checks, not a new 600-question evaluation",
        "job_id": os.environ.get("HF_JOB_ID")}
    (out / "merge_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    checksums = []
    for path in sorted(out.iterdir()):
        if path.is_file():
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            checksums.append(f"{digest}  {path.name}")
    (out / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(f"Validated full checkpoint. Uploading to private repository {args.target_repo}", flush=True)
    api.create_repo(args.target_repo, private=True, exist_ok=False)
    commit = api.upload_folder(repo_id=args.target_repo, folder_path=str(out),
        commit_message="Release verified 3k SQL SFT adapter merged with Qwen3-0.6B")
    expected = {p.name for p in out.iterdir() if p.is_file()}
    remote = set(api.list_repo_files(args.target_repo))
    if not expected <= remote:
        raise RuntimeError(f"Missing uploaded files: {expected - remote}")
    print(f"Published full model: https://huggingface.co/{args.target_repo}", flush=True)
    print(f"Commit: {commit.commit_url}", flush=True)


if __name__ == "__main__":
    main()
