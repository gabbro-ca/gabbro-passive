# Contributing to gabbro-passive

Everything in the core's `CONTRIBUTING.md` and `CLEANROOM.md`
applies here unchanged; this file only states what is specific to
the sibling.

- **DCO sign-off** (`git commit -s`) on every commit, enforced in
  ci on pull requests.
- **The clean room**: `CLEANROOM.md` here binds the core's policy
  at the pin and adds the sibling's own rules (the CWP_CTEAM audit
  as the provenance record, flagged files unread). Every external
  source consulted goes in `PROVENANCE.md` here, in the same PR as
  the work that consulted it.
- **The core pin** (`meta/CORE_PIN`) is bumped deliberately, in its
  own commit, with the reason in the message. A tooling fix in the
  core reaches this repo only through a bump, which is what keeps
  the gates and the library versioned together (ADR 0014).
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
