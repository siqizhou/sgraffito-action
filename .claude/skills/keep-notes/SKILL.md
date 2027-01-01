---
name: keep-notes
description: Keep the repo's written record current so work can resume after a session stops. Use at the start of every session in this repo (read the notes first), whenever a task, experiment or agent finishes (write its conclusion), whenever work is started, handed to an agent, or left running, and before ending a turn in which anything changed.
---

# Keep notes

The owner wants a durable record in the repo, written without being asked: every conclusion goes into a
doc, and there are always enough notes to pick the work up if the session stops. Chat history and the
scratch folder do not survive; these three files do.

| File | Holds | Update when |
|---|---|---|
| `docs/status.txt` | Where things stand right now: what is running, what is half done, what to do next | Anything starts, finishes, or changes state |
| `docs/findings.txt` | One dated entry per finished task: asked, found, means | A task, experiment or agent reaches a conclusion |
| `docs/todo.txt` | Open tasks, and what each agent was asked to do | A task is added, handed off, or closed |

## At the start of a session

Read `docs/status.txt`, then `docs/todo.txt`, then the latest entries of `docs/findings.txt`, before doing
anything else. Check what `status.txt` says is running or half done against reality (files exist, processes
alive, `git status`) and correct the file if it is stale.

## When something concludes

In the same turn as reporting it to the owner:

1. Append an entry to `docs/findings.txt`, newest last:

       YYYY-MM-DD  Short title (agent, if one did it)
         Found:  the result, with the numbers that support it
         Means:  what changes because of it
         Open:   what was not determined (leave out if nothing)

   Write what was measured, not what was hoped. Say when a number is an estimate or untested. Include a
   negative or inconclusive result the same way; "tried X, no gain" saves doing it again.
2. Mark the task in `docs/todo.txt` (`[x]`, or "finished" in the agents section) and add any follow-up tasks.
3. Update `docs/status.txt`.

A decision by the owner is a conclusion too: record it as `Decided (owner): ...` under the entry it settles.

## Keeping `docs/status.txt` resumable

Rewrite it (do not append) so that someone with no memory of the session could continue. Keep these
sections, each short:

- **Last updated**: date and time.
- **Goal right now**: the step being worked on and why.
- **Running**: each agent or background job, what it was asked, where it writes, and what to do with its result.
  Say what is lost if it died and how to restart it (the brief is in `todo.txt`).
- **Half done**: work in progress that is not a conclusion yet: what exists, where, the latest numbers,
  the next thing to try.
- **Code state**: uncommitted files and what each change is; anything installed or changed outside the repo.
- **Next steps**: in order.
- **How to run**: the commands needed to reproduce the current outputs.
- **Waiting on the owner**: open questions and decisions.

Anything worth keeping that lives in the scratch folder must be named there with its full path and a note
that the folder can be wiped; copy results that would be expensive to redo into `data/` (git-ignored) when
the owner has agreed to files there, otherwise record the numbers in the notes.

## Rules

- Write the note before ending the turn, not later. If a long job is started, note it before waiting on it.
- These files are for the owner to read: plain sentences, numbers with units, no unexplained abbreviations.
- Commit the notes with each conclusion and push: the owner asked to "push everything" on 2027-01-02.
  Code is committed and pushed only after it is verified (clean-code and show-results skills).
- Related skills: show-results (a conclusion comes with its picture), method-rules, clean-code, brief-agents.
- Nothing private beyond what the repo already holds: no credentials, no personal details.
