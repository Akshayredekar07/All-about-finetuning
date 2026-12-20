# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch==2.8.0", "transformers==4.56.2", "trl==0.23.1",
#   "peft==0.17.1", "datasets==4.1.1", "accelerate==1.10.1",
#   "huggingface_hub==0.35.3", "numpy==2.2.6",
# ]
# ///
"""Remote pipeline. Build with build_hf_job.py, then submit outputs/hf_job.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

SOURCES = {}  # filled by build_hf_job.py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "full", "eval"), default="smoke")
    parser.add_argument("--source_run", help="Saved run folder, e.g. full-JOB_ID; required for --stage eval")
    parser.add_argument("--source_revision", default="main")
    parser.add_argument("--repo_id", default="akshayredekar77/qwen3-0.6b-sql-lora-runs")
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--skip_3shot", action="store_true", help="Evaluate only zero-shot base and SFT")
    args = parser.parse_args()
    if args.stage == "eval" and (not args.source_run or "/" in args.source_run or ".." in args.source_run):
        parser.error("--stage eval requires --source_run STAGE-JOB_ID")
    if not SOURCES:
        parser.error("Run build_hf_job.py and submit outputs/hf_job.py instead.")
    if not os.environ.get("HF_JOB_ID"):
        parser.error("This bundle is for HF Jobs, not local training.")
    if not os.environ.get("HF_TOKEN"):
        parser.error("Forward your token using --secrets HF_TOKEN.")

    from huggingface_hub import HfApi
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available; submit with --flavor l4x1")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(args.repo_id).private:
        raise RuntimeError("Use a private repository for experimental run artifacts.")
    run_id = args.stage + "-" + os.environ["HF_JOB_ID"]
    prefix = f"runs/{run_id}"
    work = Path("/tmp/qwen_sql_lora")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    for name, source in SOURCES.items():
        Path(name).write_text(source, encoding="utf-8")
    Path("logs").mkdir(exist_ok=True)
    status = {"stage": args.stage, "job_id": os.environ["HF_JOB_ID"],
              "gpu": torch.cuda.get_device_name(0), "args": vars(args), "status": "running"}
    print(f"Artifacts: https://huggingface.co/{args.repo_id}/tree/main/{prefix}", flush=True)

    def upload(folder, destination, allow_patterns=None):
        if Path(folder).exists():
            api.upload_folder(repo_id=args.repo_id, folder_path=folder,
                              path_in_repo=f"{prefix}/{destination}",
                              allow_patterns=allow_patterns,
                              commit_message=f"{run_id}: save {destination}")

    def run(name, *command):
        print(f"\n== {name} ==", flush=True)
        with open(f"logs/{name}.txt", "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", *command], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            completed_questions = 0
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if "running_correct=" in line:
                    completed_questions += 1
                    if completed_questions % 25 == 0:
                        upload("results", "results")
            code = proc.wait()
        upload("logs", "logs")
        if code:
            raise RuntimeError(f"{name} failed (exit {code}); see uploaded logs")

    try:
        smoke = args.stage == "smoke"
        if args.stage == "eval":
            from huggingface_hub import snapshot_download
            source_root = f"runs/{args.source_run}"
            revision = api.model_info(args.repo_id, revision=args.source_revision).sha
            snapshot = Path(snapshot_download(args.repo_id, revision=revision,
                allow_patterns=[f"{source_root}/adapter/*", f"{source_root}/training/run_summary.json"],
                token=os.environ["HF_TOKEN"]))
            saved = snapshot / source_root
            saved_args = json.loads((saved / "training/run_summary.json").read_text())["args"]
            if saved_args.get("smoke"):
                raise ValueError("Evaluation recovery currently expects a full training run")
            import shutil
            shutil.copytree(saved / "adapter", "outputs/qwen3-0.6b-sql-lora/adapter", dirs_exist_ok=True)
            shutil.copyfile(saved / "training/run_summary.json", "outputs/qwen3-0.6b-sql-lora/run_summary.json")
            status["source_run"] = args.source_run
            status["source_revision"] = revision
            print(f"Evaluation only: reusing {args.source_run}; training will be skipped", flush=True)
        run("prepare", "prep_data.py", "--db_dir", "spider_db", "--train",
            str(64 if smoke else args.train), "--val", str(32 if smoke else args.val))
        summary = json.loads(Path("data/data_summary.json").read_text(encoding="utf-8"))
        db_dir = summary["db_dir"]
        status["data"] = summary
        train_args = ["train_lora.py", "--bs", str(args.bs), "--grad_accum", "16",
                      "--grad_ckpt", "--max_length", str(args.max_length)]
        if smoke:
            train_args.append("--smoke")
        if args.stage != "eval":
            run("render", *train_args, "--render-only")
            run("train", *train_args)
        # Persist the trained adapter BEFORE potentially long evaluation.
        upload("outputs/qwen3-0.6b-sql-lora/adapter", "adapter")
        upload("outputs/qwen3-0.6b-sql-lora", "training", ["run_summary.json"])
        command = ["eval_baseline.py", "--all", "--db_dir", db_dir,
                   "--adapter", "outputs/qwen3-0.6b-sql-lora/adapter"]
        if args.skip_3shot:
            command.append("--skip_3shot")
        if smoke:
            command += ["--limit", "10"]
        run("evaluate", *command)
        upload("results", "results")
        status["status"] = "completed"
    except BaseException:
        status["status"] = "failed"
        Path("logs/failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        Path("logs/job_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        upload("logs", "logs")
        upload("outputs/qwen3-0.6b-sql-lora/adapter", "adapter")
        upload("outputs/qwen3-0.6b-sql-lora", "training", ["run_summary.json"])
        upload("results", "results")
    print(f"Completed. Saved to https://huggingface.co/{args.repo_id}/tree/main/{prefix}", flush=True)


if __name__ == "__main__":
    main()
