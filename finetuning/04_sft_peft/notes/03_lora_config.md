# 03. The markdown formatting handoff prompt: what it is and how to apply it

| Related | `notes/01_sft_in_the_stack.md`, `notes/02_lora_math.md` |

## Goal

After this note you can:

1. State the full formatting contract that every note in this stage follows.
2. Apply it to a new note without re-reading the chat history, by pasting the handoff prompt.
3. Check an existing note against the contract with a short script.

## Before you read

- You have read notes 01 and 02, which are written under this contract.
- You know what a handoff prompt is: a fixed block of instructions you paste at the start of a new session so the output format does not depend on memory.

---

## 1. Problem setup

Formatting drift is the failure mode. One note uses em dashes, the next uses blockquotes, a third opens with a one-line idea label, and the math stops showing steps. Nobody noticed at write time; the inconsistency only shows when the notes are read side by side. The fix is not discipline, it is a written contract: a single prompt that is pasted into every session that writes or edits these notes.

---

## 2. The contract at a glance

| Area | Rule |
|---|---|
| File type | .md by default, no HTML unless asked, never .docx |
| Emoji | none; ✓ and ✕ are the only allowed symbols |
| Blockquotes | never |
| Dashes in prose | no em dashes, no spaced dashes |
| Opener | no "One-line idea" style one-line label |
| Math | every calculation step on its own line, worked examples over code |
| Final answers | \boxed{} |
| Code | only in a dedicated implementation section, small, torch/transformers, no numpy |
| Structure | fixed 10-section order, problem setup to key-rules cheatsheet |
| Diagrams | one Mermaid network diagram per note |

---

## 3. How the rules map to what you see in notes 01 and 02

```mermaid
flowchart TB
    A["New note requested"] --> B["Paste handoff prompt first"]
    B --> C["Draft in 10 fixed sections"]
    C --> D["Math: steps on own lines, boxed finals"]
    C --> E["One Mermaid diagram"]
    C --> F["Code only in implementation section"]
    D --> G["Run the check script, section 8"]
    E --> G
    F --> G
    G --> H["Pass: note ships. Fail: fix formatting only, keep content"]
```

The important part is the last node: when a note already has content, only formatting is corrected, the prose is not rewritten.

---

## 4. Output and format rules

- Default output is .md. No HTML unless explicitly asked. Never .docx.
- No emojis. Use ✓ and ✕ for correct and wrong.
- No blockquote (>) blocks anywhere.
- No em dashes or spaced dashes in prose. Use a comma, a colon, or parentheses.
- Do not open with a "One-line idea" label or similar one-line opener.

---

## 5. Math and deep learning note rules

- Examples come only from deep learning, neural networks and transformers, not computer vision or RAG.
- Show every calculation step, each on its own line with generous spacing.
- Prefer worked calculations over code blocks. Code goes only in a dedicated implementation section when requested.
- MLP notes are .md (not .tex plus PDF), with \boxed{} for final answers.
- Matrix multiplication is shown row by row.
- Bracket notation: W^[l], z^[l], a^[l], delta^[l].
- Include a Mermaid network diagram.
- Fixed 10-section order, from problem setup through a key-rules cheatsheet.

---

## 6. Code-inside-notes rules

- Keep it small. No separate large code files and no numpy. Use suitable libraries such as torch and transformers.
- Banner comment headers like `# ── 3. Title ──`, with indented comment lines and blank lines between blocks.
- Print labels use a colon, never an equals sign. Print dividers use ─, never =.
- File names never contain "demo".
- In Python code files, wide sections use `# ══════...══` and subsections use `# ── Section Name ────...─`. Never use `---`, `===` or `***` separators.

---

## 7. The handoff prompt, verbatim

Paste this block at the start of any session that writes or edits these notes:

```
Output and format

- Default output is .md. No HTML unless asked. Never .docx.
- No emojis. Use ✓ and ✕ for correct and wrong.
- No blockquote (>) blocks anywhere.
- No em dashes or spaced dashes in prose.
- Do not open with a "One-line idea" label or similar one-line opener.

Math and deep learning notes

- Examples come only from deep learning, neural networks and transformers, not computer vision or RAG.
- Show every calculation step, each on its own line with generous spacing.
- Prefer worked calculations over code blocks. Code goes only in a dedicated implementation section when requested.
- MLP notes are .md (not .tex plus PDF), with \boxed{} for final answers.
- Matrix multiplication is shown row by row.
- Bracket notation: W^[l], z^[l], a^[l], delta^[l].
- Include a Mermaid network diagram.
- Fixed 10-section order, from problem setup through a key-rules cheatsheet.

Code inside notes

- Keep it small. No separate large code files and no numpy. Use suitable libraries such as torch and transformers.
- Banner comment headers like # ── 3. Title ──, with indented comment lines and blank lines between blocks.
- Print labels use a colon, never an equals sign. Print dividers use ─, never =.
- File names never contain "demo".
- In Python code files, wide sections use # ══════...══ and subsections use # ── Section Name ────...─. Never use ---, === or *** separators.
```

---

## 8. Implementation: a check script for an existing note

Run from the folder that holds the note. It prints one line per rule, with ✓ for pass and ✕ for fail:

```python
# ── 8. Check a note against the formatting contract ──

import re
import sys

# path to the note to check
path = sys.argv[1] if len(sys.argv) > 1 else "01_sft_in_the_stack.md"
text = open(path, encoding="utf-8").read()

# ── checks ──

checks = {
    "no em dashes": "—" not in text,
    "no blockquotes": not re.search(r"^>", text, re.M),
    "has mermaid diagram": "```mermaid" in text,
    "has boxed answer": "\\boxed{" in text,
    "no one-line idea opener": "one-line idea" not in text.lower(),
}

# ── report ──

for name, ok in checks.items():
    print(f"{name}:", "✓" if ok else "✕")
```

---

## 9. What goes wrong (and what it looks like)

| Symptom | Likely cause | Check |
|---|---|---|
| Mixed dash styles across notes | The handoff prompt was not pasted in one session | Run the check script on each note |
| Math shown as one long line | Steps were collapsed to save space | Every step gets its own display line |
| Code blocks outside the implementation section | Code was written inline during drafting | Move it to the dedicated section |
| Note opens with a one-line summary label | Habit from other formats | Delete the opener, start with the title |
| A restored note gets rewritten instead of reformatted | Content and formatting were not separated | Fix formatting only, keep the prose |

---

## 10. Key-rules cheatsheet

| Rule | One-liner |
|---|---|
| Format | .md, no HTML, never .docx |
| Symbols | no emojis, only ✓ and ✕ |
| Blockquotes | never |
| Dashes | none in prose |
| Opener | no one-line idea label |
| Math | steps on own lines, \boxed{} finals, row-by-row matmul, W^[l] notation |
| Diagram | one Mermaid network diagram |
| Structure | fixed 10 sections, problem setup to cheatsheet |
| Code | small, torch/transformers, banner comments, colon prints, only in implementation section |
| Existing content | fix formatting only, never rewrite prose |

## Sources

- The handoff prompt itself, pasted verbatim in section 7.
- Applied examples: `notes/01_sft_in_the_stack.md`, `notes/02_lora_math.md`.

## Verified against

- Date: 2026-12-17.
- Check script logic reviewed by hand; run it once on notes 01 and 02 before relying on it.
