---
name: learn
description: Propose a lasting project rule or procedure from a user correction or a verified solution. Use when asked to remember a lesson for this project or when the same correction recurs.
---

# Learn

With `$learn`, review the recent conversation for a correction or solution that would change a future decision. With `$learn <topic>`, focus on that point. Identify what the user corrected, what evidence supports the lesson, and when it applies. If the cause is uncertain, preserve that uncertainty.

Read the relevant part of `AGENTS.md` and follow `docs/README.md` to the existing reference. If a rule already exists but was missed, identify where the agent should have consulted it. Propose a change to that entry point only if it would prevent the mistake. If the existing guidance suffices, point to it and finish.

Use the narrowest durable home. Agent instructions go in `AGENTS.md`, scientific principles in the relevant reference, and reusable procedures in the existing guide or skill. A measured result belongs in the experiment ledger with its scope and evidence. A failed trial alone cannot establish a general principle. Keep project lessons in this repository unless the user asks for wider scope.

Before applying a new lesson, show the user what future decision it changes, the destination, and the exact proposed edit. For a multi-file change, put the diff in `.tmp/learn/<topic>/learning_proposal.md` and link to it. A short edit can be reviewed directly in chat. Apply the agreed text after approval, verify it in the target file, and link to it. If the user revises or declines the proposal, follow that decision.
