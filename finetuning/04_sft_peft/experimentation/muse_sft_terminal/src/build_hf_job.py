"""Bundle experiment source for HF Jobs. No uploads or paid jobs are started.

Usage:
  python build_hf_job.py            # bundle into outputs/hf_job.py
"""
import ast
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    src_dir = root / "src"
    names = ("prep_data.py", "leak_check.py", "train_lora.py", "eval_harbor.py", "stats.py", "runtime.py", "cpu_check.py")
    sources = {}
    for name in names:
        fpath = src_dir / name
        if fpath.exists():
            sources[name] = fpath.read_text(encoding="utf-8")
            ast.parse(sources[name], filename=name)
        else:
            raise FileNotFoundError(fpath)

    sources["train_config.yaml"] = (root / "configs/train_config.yaml").read_text(encoding="utf-8")
    template_path = src_dir / "hf_job.py"
    template = template_path.read_text(encoding="utf-8")
    bundle = template.replace("SOURCES = {}  # filled by build_hf_job.py",
                              f"SOURCES = {sources!r}", 1)
    ast.parse(bundle, filename="hf_job.py")
    output = root / "outputs" / "hf_job.py"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(bundle, encoding="utf-8", newline="\n")
    end = bundle.index('# ///', bundle.index('# ///') + 5) + len('# ///')
    cpu_header = '# /// script\n# requires-python = ">=3.12,<3.13"\n# dependencies = ["torch==2.8.0+cpu", "transformers==5.27.1", "trl==1.20.0", "peft==0.22.0", "datasets==5.2.0", "accelerate==1.16.0", "huggingface_hub==2.8.0", "pyyaml==6.0.5"]\n# [tool.uv.sources]\n# torch = { index = "pytorch-cpu" }\n# [[tool.uv.index]]\n# name = "pytorch-cpu"\n# url = "https://download.pytorch.org/whl/cpu"\n# explicit = true\n# ///'
    cpu_bundle = cpu_header + bundle[end:]
    (output.parent / 'cpu_job.py').write_text(cpu_bundle, encoding='utf-8', newline='\n')
    print(f"Built {output} ({output.stat().st_size:,} bytes). No job submitted.")


if __name__ == "__main__":
    main()
