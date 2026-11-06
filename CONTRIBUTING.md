# Contributing to gabbro-passive

Updated 2026-11-05 22:35 MST

Everything in the core's `CONTRIBUTING.md` and `CLEANROOM.md`
applies here unchanged; this file only states what is specific to
the sibling.

- **DCO sign-off** (`git commit -s`) on every commit, merge commits
  included (`git merge --signoff`), checked by ci on every commit a
  push or a pull request adds. No AI tool is ever named as a commit's
  author, committer, or co-author (no `Co-Authored-By` trailer names
  one), and ci refuses a commit that does (the maintainer's rulings
  of 2026-09-26 10:53 MDT; the core's `CONTRIBUTING.md` sect. 1a).

  *The record before the ruling (written 2026-10-12 00:10 MDT).* Of
  the 118 commits on `main` as of 2026-10-10, 7 carry no
  `Signed-off-by` line and 5 carry an AI co-author trailer, all
  dated between 2026-09-15 and 2026-09-26, all the maintainer's own,
  and all before the ruling of 2026-09-26 10:52 MDT that set the
  policy above; ci has checked every commit a push or a pull request
  adds since. History is not rewritten: those commits stand as they
  are, and this paragraph is the record that the policy and the
  history disagree there and why (the outside review of 2026-10-10,
  G5 and C6). Every one of them is the copyright holder's own work,
  so the DCO carries no third-party risk there.
- **The clean room**: `CLEANROOM.md` here binds the core's policy
  at the pin and adds the sibling's own rules (the CWP_CTEAM audit
  as the provenance record, flagged files unread). Every external
  source consulted goes in `PROVENANCE.md` here, in the same PR as
  the work that consulted it.
- **The core pin** (`meta/CORE_PIN`) is bumped deliberately, in its
  own commit, with the reason in the message. A tooling fix in the
  core reaches this repo only through a bump, which is what keeps
  the gates and the library versioned together (ADR 0014). The file
  is one line, the tag and the full sha it resolves to; a bump
  writes both, the sha from `git rev-parse <tag>^{commit}` in the
  core, and `make core-pin CORE=<the core at that sha>` passes
  before the commit, as it must in every ci job. `pyproject.toml`'s
  `gabbro` dependency takes the same sha (a tag can move, a sha
  cannot), and `tests/test_ci.py` holds the two files to each other.
  The build takes the core as a checkout, `CORE=<path to gabbro>`
  (the `core-tools` and `examples` targets need it); core sources
  are never vendored here.
- **Spec before code.** A kernel lands after its spec: the analytic
  or reference case, the tolerance, and the cpu/gpu agreement gate,
  written first. A tool without an executable example does not
  merge.
- **The device story** (core `docs/design/gpu-device-story.md`)
  shapes every tool here: one `tool.toml` with a `[device]` table,
  one shared core, a cpu backend that is the reference, dispatch
  and memory movement in the backends and nothing else.
- If you have read Madagascar source code in the last 12 months, do
  not contribute kernel code here. Say so in your PR.
