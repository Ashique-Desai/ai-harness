---
name: sync-plan
description: Check PLAN.md's checkboxes against the actual code and tests, then propose which items to tick or untick. Use when the user asks whether PLAN.md is up to date, after finishing or committing work on a plan item, or before starting a new phase.
---

# sync-plan

Make `PLAN.md`'s checkboxes reflect what the repo actually contains.

## Steps

1. **Read `PLAN.md`.** Collect every checkbox line (`- [ ]` / `- [x]`) in section 4 (the phases) and section 7 (the progress checklist), along with each phase's "Done when" line.

2. **Gather evidence for each item in the current phase and the ones before it.** Later phases are usually untouched; scan them quickly for surprises.
   - Read the modules the item names (see the repo layout in `PLAN.md`). A file with only a docstring is a stub: the item is **not** done.
   - Look for tests that cover it in `tests/`.
   - For CLI items, check that the command exists in `src/sitediary/cli.py`.
   - For data or people items (exports, gold sets, lists from the brother), check only that the files exist and roughly fit the item (folder present, date range, row count). Do not print or quote their contents: they hold private data.
   - For items about talking to people ("ask your brother..."), you can't verify them from the repo. Report them as **unverifiable** and ask the user.
   - `git log --oneline` and `git status` show what's committed and what's still uncommitted.

3. **Run the tests** with `uv run pytest -q`. If they can't run (for example uv is missing, or `.venv` was built on another machine), say so and don't treat the tests as passing.

4. **Decide each item:**
   - **Tick** when the implementation exists and has tests that pass (or, for setup or data items, the artifact exists).
   - **Untick** an `[x]` item whose code is missing, still a stub, or broken.
   - **Partial:** leave it unticked and say what's missing. Don't tick an item because most of it is there.
   - **Phases in section 7:** tick one only when every item in that phase is ticked **and** its "Done when" line is true.

5. **Report before editing.** Use a short table: item | current state | proposed state | evidence (a file path, a test name, or what's missing). List unverifiable items separately.

6. **Apply the changes** after the user agrees, or straight away if they asked you to update the plan. Change only checkbox characters: leave the rest of `PLAN.md` exactly as it is. Don't commit unless asked.
