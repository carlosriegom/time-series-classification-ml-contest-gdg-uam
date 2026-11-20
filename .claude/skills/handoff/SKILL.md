---
name: handoff
description: Closes a work session leaving the state ready for a teammate or the next session (session summary, EXPERIMENTS.md lines, PR description, open experiments, next steps). Invoke with /handoff when finishing.
disable-model-invocation: true
---

# /handoff

1. Summarize in ≤ 10 lines what was done in this session (commits, runs, decisions), with links to files.
2. State for whoever picks up next: best model and its score_hat, open hypotheses, blockers and the next concrete
   step for each person. Put it in the description of the current branch's open PR, if there is one
   (`gh pr edit`); otherwise print it to the user together with the summary.
3. Make sure every experiment closed in this session has its line in `EXPERIMENTS.md`
   (id | hypothesis | result | latency effect | decision).
4. List the open `exp/` branches and their status (pending eval, critic or PR).
5. If a lasting design decision was made, write a short ADR in `docs/decisions/NNNN-<slug>.md`
   (context, decision, discarded alternatives, consequences).
6. Commit these documents on the current branch with `docs: handoff <date>`.
