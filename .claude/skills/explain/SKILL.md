---
name: explain
description: Explains a technical concept that came up in the project (in a research note, a PR, an experiment or the conversation) in an accessible but rigorous way, anchored to this contest. Invoke with /explain <concept>.
argument-hint: "[concept] [--save]"
---

# /explain $ARGUMENTS

Audience: two people with a solid background in ML and physics who are not specialists in this particular topic.
Answer in the conversation, in the user's language.

1. Find where the concept appeared (conversation, `docs/research/`, `experiments/`, code) to anchor the
   explanation to OUR case, not to a generic one.
2. Structure (max. ~40 lines):
   - **In one sentence**: what it is.
   - **Intuition**: an analogy or a small numerical example, with numbers from this contest when possible.
   - **Formalization**: the minimal formulas in LaTeX (`$...$`, `$$...$$`), defining every symbol.
   - **Why it matters here**: expected effect on the Score, the latency or the robustness to the shift.
   - **Limits and pitfalls**: when it fails or when the intuition misleads.
   - **Further reading**: 1–2 references with URL (if they exist in `docs/research/`, link them).
3. Do not write any file unless the user asks for it (e.g. `--save`). Only then, append a short entry (≤ 8 lines)
   to the "Glossary" section of `README.md` (create it at the end if it is missing), in alphabetical order, with
   a link to the source.
