---
name: show-results
description: Every conclusion given to the owner comes with the result that backs it. Use whenever reporting a finding, an agent's result, a comparison, a "fixed" or "not fixed", or a decision based on data in this repo; and whenever a render, figure or video exists that the owner has not seen yet.
---

# Show results with every conclusion

The owner's words: "when you give me conclusions you must show corresponding results" and "You could show
some quick renders right away". Numbers and prose alone are not accepted, and a preference the owner has
stated is never overridden on the strength of results they have not seen.

## What to do

1. **Look first.** Open the figure, render or video yourself before reporting it. An agent's numbers are a
   claim; the picture is the evidence. Say what you saw, including what still looks wrong.
2. **Show it in the same message as the conclusion.** Put the figure on a private artifact page and give the
   link. The owner has no display on this machine; private artifact pages are approved.
3. **Show early.** A quick partial render now beats a finished one later. Ask agents for an early picture
   within their first hour and pass it on.
4. **Show before and after** for every fix, on the same view and scale, with the real data next to the
   estimate or simulation.
5. **Show every action**, not an average. Averages have hidden missed action starts and the actions inside
   dropped-frame bursts before. Split results by clear / burst actions and by action start.

## Standard views

- **Per-action report**: `data/agent_results/report_current/make_report.py` (carving path on each mark, tip
  height over time with frame gaps, table per action). Regenerate after every change to the estimate.
- **Replay**: `modules/sim/replay.py` (video | simulated clay rendered through the camera; `--clay heightfield` is quick).
- **Render against video**: real canvas | rendered canvas | difference (missed contact, false contact).

## Rules

- A result that contradicts what the owner expects is shown, not argued.
- "Fixed" means the picture shows it fixed. Until then say "handed to an agent" or "not fixed yet".
- Keep the scripts that made a figure next to it so it can be regenerated.
- Record the page link and what it showed in `docs/findings.txt` (see the keep-notes skill).
