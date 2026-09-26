# Instructions for agentic tools in this repository

Updated 2026-09-26 10:53 MDT

> TEMPORARY. This file exists for Aaron's and Jeff's review and debugging
> sessions while the repository is private. It is NOT part of the project's
> public documentation and it carries no authority over outside
> contributors. DELETE IT before the repository is made public and before
> any tagged release. Nothing else in the tree may come to depend on it:
> anything here that turns out to be a real project rule belongs in
> `CONTRIBUTING.md` or `CLEANROOM.md` instead, and should be moved there
> rather than kept here.

This file is read automatically at the start of every session in this repo,
including cloud sessions and every worktree. It binds any agentic tool
operating here. Human contributors should read `CONTRIBUTING.md` and
`CLEANROOM.md` instead; nothing here relaxes either of them.

## 1. Clean-room constraint

`CLEANROOM.md` is binding and legally load-bearing. Read it in full before
writing or reviewing any code in `src/` or `python/`.

The short form, which does not replace the document:

- Never read, fetch, grep, or open Madagascar source from any location on
  the machine, including checkouts that exist outside this repository.
- Never copy code from any copyleft project into `src/` or `python/`.
- Observing an installed binary's behavior on data we own is permitted and
  is not copying, and so is reading its `--help` output; no `--help` text
  is ever copied (`CLEANROOM.md` sect. 1).
- Every contribution needs a provenance you can state. If you cannot state
  it, stop and say so.

If a task appears to require any prohibited action, stop and report it
rather than finding a way around it.

## 2. Scope

Stay strictly within the task requested. Do not fix unrelated issues
noticed in passing, do not refactor working code, do not rename for
consistency, do not add features that seem useful, do not delete things
that look unused. List anything worth changing outside the requested scope
in one line at the end of the response and wait for approval. A completed
task with a short follow-up list is correct. A completed task plus
unrequested changes is a regression.

When uncertain whether a change is in scope, ask before editing.

## 3. Verification

Before reporting a task complete, run the closest available check: the test
suite, a dry run, an import of the changed module, a lint or type check, or
at minimum a re-reading of the edited region against the request. If no
check is possible in the environment, say so explicitly instead of claiming
success. Never report done on the strength of an edit tool returning
successfully.

Report outcomes faithfully. If tests fail, say so and include the output.
If a step was skipped, say which and why.

## 4. Style

**Never use emojis** in code, comments, commit messages, or any written
output.

**Never use em-dashes** anywhere: not in prose, LaTeX, code, comments,
commit messages, or chat. Rewrite with a comma, colon, parentheses, or two
sentences. En-dashes in numeric ranges and compound names (`0.65--1.00`,
`Rayleigh--Love`, `P--SV`) are correct and stay.

### Modularity

Write modular code. Do not hardcode paths or variables. Encapsulate in
functions and classes. Where paths or constants are needed, supply a
configuration file or CLI arguments with defaults, so the code can be
reused in another project.

### Naming

Use `snake_case`. Never camelCase. Do not capitalize text in comments.

Keep names short but descriptive: `pred` over `predicted`, `obsd` over
`observed`, `xdat` over `x_data`. Function, class, and file names may run
longer when clarity demands it.

### Comments

Keep comments to a minimum.

Whole-line comments use a doubled marker (`##` in python, `//` conventions
follow the surrounding C) and explain a complicated block that follows.
Inline comments use a single marker and carry units first.

```python
## below is a complicated code block
base = 4
pwr  = 4
sol  = base ** pwr

xdat = df['wavelength']     # [um] wavelength axis of obsd data
```

### Spacing

Consistent spacing is paramount. Where statements are similar, column-align
them: the `=` sits at the same column, and inline comments start at the same
column and run to near-equal length.

```python
var1 =  +6.0        # [m] length of variable 1
var2 =  -6.0        # [m] length of variable 2
var3 = 102.0        # [m] length of variable 3
var4 =  12.8        # [m] length of variable 4

x = 12      if var4 == 12.8 else 0
y = 10412   if var3 == 102.0 else 0
```

Docstrings carry an aligned `Args:` and `Returns:` block.

### Math in documents

Mathematical expressions in markdown or LaTeX always use LaTeX formatting.

## 5. Timestamps

Every update to a document, report, note, log entry, or shared page carries
the date and the time of day with its zone, for example
`Updated 2026-09-18 20:55 MDT`, never the date alone. Keep an `Updated ...`
line near the top of any living document and refresh it on every edit. Head
addenda and dated entries with date and time. Use America/Denver unless the
document states another zone.

`HISTORY.md` follows its own established format; match what is already
there rather than imposing this one.

## 6. Editing prose

Have patience when editing papers, ADRs, and design documents. Make only
the specific change requested and stop. No mass find and replace, no
cleanups along the way, unless explicitly asked. Surface anything else you
notice as a note.

## 7. Git

Never add Claude as a user, author, or co-author on a commit, and add
no attribution trailer, whatever a session suggests (the maintainer's
ruling of 2026-09-26; `CONTRIBUTING.md`).

Commit or push only when asked. Do not amend or rebase published history
without being asked.

## 8. Reruns

Do not be wasteful on reruns. Before deleting a directory and recomputing,
check what actually needs to be recomputed: if the inputs and code path for
an expensive intermediate are unchanged, preserve it. Prefer a skip flag, a
separate aggregator, or an existence guard so a follow-up run produces only
the new outputs. Default to preserving existing artifacts unless they are
known stale, and ask before deleting when uncertain.

## 9. Building

`make -j` with no job limit can exhaust memory in a sandbox. Use
`make -j"$(nproc)"`.

This repository builds against a gabbro core checkout, passed as
`CORE=<path to gabbro>`. The `core-tools` and `examples` targets need it.
Do not vendor core sources here.

Strict-compile new C before pushing; CI is stricter than the Makefile.
