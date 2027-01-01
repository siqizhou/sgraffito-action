---
name: brief-agents
description: What every brief to a subagent working on this repo must contain, and what to do when it reports. Use before launching or messaging any agent for work in this repo, and when an agent's report arrives.
---

# Brief agents

An agent knows only what the brief says, and its report is a claim until checked.

## Every brief contains

1. **Read first**: `docs/status.txt`, the relevant entries of `docs/findings.txt`, and the files it will change.
2. **The goal, and what was already measured or ruled out**, with numbers and file paths.
3. **The owner's rules**, by pointing at the skills: method-rules (one clean method, no tuning, no tool
   markers, rendering as the signal), clean-code (concise, docstrings a junior can read, no redundancy),
   show-results (figures saved, looked at, before and after, per stroke).
4. **Scope**: exactly which files it may edit, which it must not (other agents' files, `docs/`), where scratch
   goes (`/tmp/claude-1000/.../scratchpad/<agent>/`) and where kept results go (`data/agent_results/<task>/`).
   No commit, no push, no stash.
5. **Machine limits**: the root disk is nearly full (new environments go under `/home/siqizhou/second_ssd`);
   the GPU may be shared (check free memory; stop only your own processes); matplotlib is only in
   `/home/siqizhou/anaconda3/bin/python`; pipeline Python is `$FP_PYTHON` after `source third_party/env.sh`.
6. **Privacy**: everything runs locally; no project data, names or paths to outside services; web searches
   with generic queries only.
7. **The report wanted**: the headline result first, fixed evaluation before and after in full including what
   got worse, figure paths, every constant and its origin, run time, line counts, what is open, and measured
   versus inferred. An early picture within the first hour for long jobs.

## While it runs and when it reports

- Write the task and its brief to `docs/todo.txt` and `docs/status.txt` when it starts (keep-notes skill).
- If the owner corrects or adds something, send it to the running agent at once and note it.
- On the report: rerun the evaluation yourself, open the figures, then write `docs/findings.txt`, show the
  owner the result with its pictures, commit the agent's files (only its own paths), and push.
- Do not start an agent on files another agent is editing; queue it.
