"""Local launcher for HF Jobs with a hard budget cap.

Submits train.py / evaluate.py as HF Jobs on the configured flavor. The job
clones the user's git repo at a pinned commit (never a generated bundle),
downloads the sample data from the private data repo at a pinned revision,
and uploads adapters and metrics to the private runs repo.

Budget control (hard cap, config hf.budget_usd):
  - Every submission reserves rate x timeout against a local ledger
    (data/spend.json, gitignored). A launch whose reservation would exceed
    the remaining budget is refused before anything is submitted.
  - The job timeout is the wall-clock hard stop; scripts also save artifacts
    before the cap so a capped run still produces usable output.
  - `status` reconciles reserved cost with actual job durations.

Commands:
  upload-data   upload sample parquets + config to the private data repo,
                record the pinned revision in data/hf_data_revision.txt
  smoke-train   20 rows x 2 epochs + adapter save + reload check
  smoke-eval    20 rows, mode both (base then adapter, one model load)
  train         full training run, 1000 rows by default (--rows, --epochs)
  eval          paired eval run, 100 rows by default, mode both
                (--rows, --adapter-run-id)
  status        reconcile the spend ledger with actual job durations
  report        paired base vs SFT loss comparison from the runs repo

All submit commands accept --dry-run: print the command and reserved cost
without submitting anything.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

LEDGER_PATH = Path("data/spend.json")
DATA_REVISION_PATH = Path("data/hf_data_revision.txt")

# Cost model constants, refined with the smoke run's real measurements:
# 40 steps in 799 s on rows averaging 12.0k tokens, eval 3.9 s/row/mode.
# Train time scales with tokens at ~0.00166 s/token; the pool average row is
# 10.5k tokens, so ~17.4 s/row at the pool average.
LOAD_S = 300          # tokenizer + data + model download + load per job
RELOAD_S = 300        # train.py reload check loads the base again
TRAIN_S_PER_ROW = 18
EVAL_S_PER_ROW = 4
MARGIN = 1.15


def log(message):
    print(message, flush=True)


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def flavor_rate_per_hour(flavor):
    with urllib.request.urlopen("https://huggingface.co/api/jobs/hardware", timeout=30) as response:
        hardware = json.load(response)
    for entry in hardware:
        if entry["name"] == flavor and entry.get("unitLabel") == "minute":
            return entry["unitCostUSD"] * 60
    raise ValueError(f"flavor {flavor} not found in HF Jobs hardware list")


def load_ledger(config):
    if LEDGER_PATH.exists():
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        # config is the source of truth for the cap; the ledger keeps the jobs
        ledger["budget_usd"] = config["hf"]["budget_usd"]
        return ledger
    return {"budget_usd": config["hf"]["budget_usd"], "jobs": []}


def save_ledger(ledger):
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")


def reserved_total(ledger):
    return sum(job.get("actual_usd", job["reserved_usd"]) for job in ledger["jobs"])


def build_command(config, script, script_args, revision):
    hf = config["hf"]
    if not revision:
        raise ValueError("git_revision is empty; commit and push, then pass --revision <sha>")
    project = hf["project_path"]
    install = ("pip install -q transformers==5.24.1 peft==0.22.0 accelerate "
               "bitsandbytes==0.51.0 pyarrow pyyaml 'huggingface_hub>=2.5'")
    args = " ".join(script_args)
    script_text = (
        "set -e\n"
        "which git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git)\n"
        f"git clone --quiet {hf['git_repo']} /work/repo\n"
        "cd /work/repo\n"
        f"git checkout --quiet {revision}\n"
        f"cd {project}\n"
        f"{install}\n"
        f"python {script} {args}\n"
    )
    return ["bash", "-lc", script_text]


def submit(config, args, name, script, script_args, timeout_s, revision):
    from huggingface_hub import HfApi
    hf = config["hf"]
    rate = flavor_rate_per_hour(hf["flavor"])
    reserved = rate * timeout_s / 3600
    ledger = load_ledger(config)
    remaining = ledger["budget_usd"] - reserved_total(ledger)
    log(f"flavor {hf['flavor']}: ${rate:.2f}/h; timeout {timeout_s}s reserves ${reserved:.2f}; "
        f"remaining budget ${remaining:.2f}")
    if reserved > remaining + 1e-9:
        log(f"REFUSED: reservation ${reserved:.2f} exceeds remaining budget ${remaining:.2f}. "
            f"Nothing was submitted.")
        return 1
    command = build_command(config, script, script_args, revision)
    if args.dry_run:
        log("DRY RUN - command that would be submitted:")
        log(command[2])
        log(f"DRY RUN - reserved cost ${reserved:.2f}, nothing submitted")
        return 0
    api = HfApi()
    from huggingface_hub import get_token
    token = get_token()
    if not token:
        raise ValueError("no HF token found locally; run `hf auth login` first")
    job = api.run_job(
        image=hf["image"],
        command=command,
        flavor=hf["flavor"],
        timeout=timeout_s,
        name=name,
        env={"USE_HUB_KERNELS": "NO"},
        secrets={"HF_TOKEN": token},
        token=True,
        namespace=hf["namespace"],
    )
    job_id = getattr(job, "id", str(job))
    ledger["jobs"].append({
        "job_id": job_id, "name": name, "flavor": hf["flavor"],
        "rate_per_hour": rate, "timeout_s": timeout_s, "reserved_usd": round(reserved, 4),
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "submitted",
    })
    save_ledger(ledger)
    log(f"submitted job {job_id} ({name}); reserved ${reserved:.2f}; "
        f"ledger total ${reserved_total(ledger):.2f} of ${ledger['budget_usd']:.2f}")
    log(f"watch: hf jobs logs -f {hf['namespace']}/{job_id}")
    return 0


def data_revision(args, config):
    if args.data_revision:
        return args.data_revision
    if DATA_REVISION_PATH.exists():
        return DATA_REVISION_PATH.read_text(encoding="utf-8").strip()
    raise ValueError("no data revision; run `python launch.py upload-data` first "
                     "or pass --data-revision")


def cmd_upload_data(config, args):
    from huggingface_hub import HfApi
    hf = config["hf"]
    api = HfApi()
    api.create_repo(repo_id=hf["data_repo"], repo_type="dataset", private=True, exist_ok=True)
    for name in ("train.parquet", "eval.parquet"):
        local = Path("data/sft") / name
        if not local.exists():
            raise FileNotFoundError(f"{local} missing; run `python data.py sample` first")
        api.upload_file(repo_id=hf["data_repo"], repo_type="dataset",
                        path_or_fileobj=str(local), path_in_repo=name)
        log(f"uploaded {local}")
    api.upload_file(repo_id=hf["data_repo"], repo_type="dataset",
                    path_or_fileobj="config.yaml", path_in_repo="config.yaml")
    info = api.repo_info(hf["data_repo"], repo_type="dataset")
    revision = info.sha
    DATA_REVISION_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_REVISION_PATH.write_text(revision, encoding="utf-8")
    log(f"data repo {hf['data_repo']} pinned at revision {revision}")
    log(f"recorded in {DATA_REVISION_PATH}; set hf.data_revision or pass --data-revision")
    return 0


def cmd_status(config, args):
    from huggingface_hub import HfApi
    api = HfApi()
    ledger = load_ledger(config)
    for job in ledger["jobs"]:
        try:
            info = api.inspect_job(job_id=job["job_id"], namespace=config["hf"]["namespace"])
            stage = str(getattr(info.status, "stage", info.status))
            job["status"] = stage
            running = getattr(info.durations, "running_secs", None)
            if running is None and getattr(info, "finished_at", None) and getattr(info, "started_at", None):
                running = (info.finished_at - info.started_at).total_seconds()
            if running and stage in {"COMPLETED", "CANCELED", "ERROR", "DELETED"}:
                job["actual_s"] = running
                job["actual_usd"] = round(job["rate_per_hour"] * running / 3600, 4)
        except Exception as exc:
            job["status"] = f"inspect failed: {type(exc).__name__}: {exc}"
    save_ledger(ledger)
    spent = sum(job.get("actual_usd", job["reserved_usd"]) for job in ledger["jobs"])
    log(f"ledger: {len(ledger['jobs'])} jobs; spent/reserved ${spent:.2f} of "
        f"${ledger['budget_usd']:.2f}")
    for job in ledger["jobs"]:
        log(f"  {job['name']}: {job['job_id']} status={job['status']} "
            f"reserved=${job['reserved_usd']:.2f} actual=${job.get('actual_usd', 0):.2f}")
    return 0


def cmd_report(config, args):
    from huggingface_hub import HfApi
    import statistics
    api = HfApi()
    runs_repo = config["hf"]["runs_repo"]

    def load_losses(prefix):
        files = [f for f in api.list_repo_files(runs_repo, repo_type="model") if f.startswith(prefix)]
        if not files:
            raise FileNotFoundError(f"no files under {prefix} in {runs_repo}")
        latest = sorted(files)[-1]
        local = api.hf_hub_download(repo_id=runs_repo, repo_type="model", filename=latest)
        records = {}
        for line in Path(local).read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["trial_name"]] = record["loss"]
        return latest, records

    base_file, base = load_losses(f"eval/{args.base_run}/eval_losses_base.jsonl")
    sft_file, sft = load_losses(f"eval/{args.sft_run}/eval_losses_sft.jsonl")
    shared = sorted(set(base) & set(sft))
    if not shared:
        log("ERROR: no shared trial_names between base and sft evals")
        return 1
    deltas = [sft[name] - base[name] for name in shared]
    wins = sum(1 for d in deltas if d < 0)
    losses = sum(1 for d in deltas if d > 0)
    ties = len(deltas) - wins - losses
    base_mean = statistics.fmean(base[name] for name in shared)
    sft_mean = statistics.fmean(sft[name] for name in shared)
    log("=== paired loss comparison (same rows, same rendering) ===")
    log(f"base eval: {base_file}")
    log(f"sft eval:  {sft_file}")
    log(f"paired rows: {len(shared)}")
    log(f"base mean loss: {base_mean:.6f}")
    log(f"sft mean loss:  {sft_mean:.6f}")
    log(f"delta (sft - base): {sft_mean - base_mean:+.6f}")
    log(f"per-row: wins (sft lower) {wins}, losses {losses}, ties {ties}")
    log(f"delta spread (stdev): {statistics.pstdev(deltas):.6f}")
    claim = sft_mean < base_mean
    log(f"claim rule (sft mean below base mean): {'MET' if claim else 'NOT MET'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["upload-data", "smoke-train", "smoke-eval",
                                            "train", "eval", "status", "report"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--revision", default="", help="pinned git commit sha")
    parser.add_argument("--data-revision", default="")
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--adapter-run-id", default="", help="run folder holding the adapter")
    parser.add_argument("--base-run", default="", help="eval run id for report")
    parser.add_argument("--sft-run", default="", help="eval run id for report")
    parser.add_argument("--timeout", type=int, default=0, help="override job timeout seconds")
    parser.add_argument("--max-seconds", type=int, default=0, help="override the script wall cap")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    hf = config["hf"]
    revision = args.revision or hf.get("git_revision", "")

    if args.command == "upload-data":
        return cmd_upload_data(config, args)
    if args.command == "status":
        return cmd_status(config, args)
    if args.command == "report":
        return cmd_report(config, args)

    data_rev = data_revision(args, config)
    common = ["--config", "config.yaml", "--data-repo", hf["data_repo"],
              "--data-revision", data_rev, "--out-repo", hf["runs_repo"]]

    if args.command == "smoke-train":
        run_id = "smoke-train"
        script_args = common + ["--rows", "20", "--epochs", "2", "--run-id", run_id,
                                "--max-seconds", "1500"]
        timeout = args.timeout or int((LOAD_S + 40 * TRAIN_S_PER_ROW * MARGIN + RELOAD_S))
        return submit(config, args, run_id, "train.py", script_args, timeout, revision)
    if args.command == "smoke-eval":
        run_id = "smoke-eval"
        adapter_run = args.adapter_run_id or "smoke-train"
        script_args = common + ["--mode", "both", "--rows", "20", "--run-id", run_id,
                                "--adapter-repo", hf["runs_repo"],
                                "--adapter-path", f"runs/{adapter_run}/adapter",
                                "--max-seconds", "1200"]
        timeout = args.timeout or int((LOAD_S + 2 * 20 * EVAL_S_PER_ROW * MARGIN + 300))
        return submit(config, args, run_id, "evaluate.py", script_args, timeout, revision)
    if args.command == "train":
        rows = args.rows or 1000
        run_id = f"train-{rows}r{args.epochs}e"
        max_seconds = args.max_seconds or int(LOAD_S + rows * args.epochs * TRAIN_S_PER_ROW * MARGIN)
        script_args = common + ["--rows", str(rows), "--epochs", str(args.epochs),
                                "--run-id", run_id, "--max-seconds", str(max_seconds)]
        timeout = args.timeout or int(max_seconds + RELOAD_S + 300)
        return submit(config, args, run_id, "train.py", script_args, timeout, revision)
    if args.command == "eval":
        rows = args.rows or 100
        adapter_run = args.adapter_run_id
        if not adapter_run:
            raise ValueError("eval needs --adapter-run-id <train run id>")
        run_id = f"eval-{rows}r"
        max_seconds = args.max_seconds or int(LOAD_S + 2 * rows * EVAL_S_PER_ROW * MARGIN)
        script_args = common + ["--mode", "both", "--rows", str(rows), "--run-id", run_id,
                                "--adapter-repo", hf["runs_repo"],
                                "--adapter-path", f"runs/{adapter_run}/adapter",
                                "--max-seconds", str(max_seconds)]
        timeout = args.timeout or int(max_seconds + 300)
        return submit(config, args, run_id, "evaluate.py", script_args, timeout, revision)
    return 1


if __name__ == "__main__":
    sys.exit(main())
