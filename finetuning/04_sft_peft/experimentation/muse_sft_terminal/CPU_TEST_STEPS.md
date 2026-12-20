# CPU Test Steps

Run each command separately. Copy one at a time.

## 1. Go to project folder

```bash
cd D:\All-about-finetuning\finetuning\04_sft_peft\experimentation\muse_sft_terminal
```

## 2. Syntax check all source files

```bash
D:\All-about-finetuning\venv\Scripts\python.exe -c "import ast,pathlib; [ast.parse(f.read_text()) for f in pathlib.Path('src').glob('*.py')]; print('All OK')"
```

## 3. Stats self-test

```bash
D:\All-about-finetuning\venv\Scripts\python.exe src/stats.py
```

## 4. Build HF Jobs bundle

```bash
D:\All-about-finetuning\venv\Scripts\python.exe src/build_hf_job.py
```

## 5. GPU smoke test (cloud, ~$2.50)

```bash
hf jobs uv run --flavor a100-large --python 3.12 --timeout 1h --secrets HF_TOKEN outputs/hf_job.py --stage smoke
```
