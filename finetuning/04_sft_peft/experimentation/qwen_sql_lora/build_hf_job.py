"""Bundle only experiment source for HF Jobs. No uploads or paid jobs are started."""
import ast
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-full", action="store_true", help="Bundle the full-model publisher with README.md")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.publish_full:
        card = (root / "README.md").read_text(encoding="utf-8")
        if not card.startswith("---") or "library_name: transformers" not in card:
            parser.error("README.md must identify the full Transformers model")
        source = (root / "publish_to_hf.py").read_text(encoding="utf-8")
        marker = 'MODEL_CARD = ""  # filled by build_hf_job.py --publish-full'
        if source.count(marker) != 1:
            raise ValueError("Publisher card marker missing or duplicated")
        bundle = source.replace(marker, f"MODEL_CARD = {card!r}", 1)
        ast.parse(bundle)
        output = root / "outputs" / "publish_to_hf.py"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(bundle, encoding="utf-8", newline="\n")
        print(f"Built {output}. No job submitted.")
        return
    names = ("prep_data.py", "train_lora.py", "eval_baseline.py", "sql_metrics.py")
    sources = {name: (root / name).read_text(encoding="utf-8") for name in names}
    for name, source in sources.items():
        ast.parse(source, filename=name)
    template = (root / "hf_job.py").read_text(encoding="utf-8")
    bundle = template.replace("SOURCES = {}  # filled by build_hf_job.py", f"SOURCES = {sources!r}", 1)
    ast.parse(bundle, filename="hf_job.py")
    output = root / "outputs" / "hf_job.py"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(bundle, encoding="utf-8", newline="\n")
    print(f"Built {output} ({output.stat().st_size:,} bytes). No job submitted.")


if __name__ == "__main__":
    main()
