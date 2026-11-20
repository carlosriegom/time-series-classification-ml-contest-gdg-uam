---
name: research
description: Launches a state-of-the-art investigation scoped to one concrete question and returns an actionable, evidence-backed recommendation. Invoke with /research <question>.
argument-hint: "[concrete question tied to a decision]"
context: fork
agent: sota-researcher
---

Research question: $ARGUMENTS

Follow your full procedure with a 45-minute time-box. Before searching, rephrase the question as a project
decision and check your memory and docs/research/ to avoid repeating work.
Filter everything by our constraints: per-sample latency of 10–100 µs on 1 thread, robustness to the train→test
shift, the per-class geometric-mean metric, and the implementation cost in hours.
Deliver the note in docs/research/ and a summary of ≤ 25 lines with 1–3 pre-registrable experiments.
