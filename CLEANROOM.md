# Clean-room contribution policy, gabbro-passive

Updated 2026-09-26 10:53 MDT

This repository is a sibling of the core, `gabbro-ca/gabbro` (ADR
0014), and **the core's `CLEANROOM.md` binds here in full**, at the
tag `meta/CORE_PIN` names. It is not copied here, so the two
cannot drift: where this file and the core's differ, the core's
governs, and a gate message that cites "CLEANROOM.md sect. N" (the
provenance gate prints one) means the core's section. Read it
before contributing. These rules bind every contributor and any
agentic tool operating in this repository.

## 1. The core's rules, in brief

- Never fetch, open, or read Madagascar source, its wiki, selfdoc
  HTML, or reference manual. Running an installed binary as a black
  box on data you own is fact-finding, not copying, and so is
  reading its `--help` output to learn a parameter's name, type and
  default; none of its text is copied, and a meaning is written in
  our own words. Both hold as long as the GPL-licensed code itself
  is never touched (the maintainer's ruling of 2026-09-26 10:53 MDT; the
  core's `CLEANROOM.md` sect. 2).
- No code from a GPL, LGPL, AGPL, or other copyleft project in any
  source file here.
- Permitted sources: published papers, textbooks, and standards
  (cite them); Seismic Un*x source through the core's vendoring
  gate; the permissive licenses the core lists; CC-BY-4.0 with ADR
  0017's three qualifications.
- Every source file carries the SPDX licence and copyright lines
  and one of the three `Provenance:` forms. ci runs the core's own
  gate against this tree (`check_provenance.py --root .`).
- DCO sign-off (`git commit -s`) on every commit.
- If you have read Madagascar source code in the last 12 months,
  do not contribute kernel code here, and say so in your PR.
- When in doubt, stop and ask a maintainer.

## 2. What the sibling adds

From the core's `docs/phase-7-handoff.md`, sect. 1 and 5, where
the passive work is set out:

- **The CWP_CTEAM audit is the provenance record.** The core's
  `docs/design/cwp-cteam-audit.md` pins every ported capability's
  `Algorithm:` lines; use them verbatim and do not re-litigate
  them.
- **No code crosses from `~/CWP_CTEAM`.** Every stream here took
  the literature route: code is written against its spec and the
  papers the spec cites, never against a file in that tree. The
  one `derived from` of phase 7, the HVSR core (O'Connell 2026,
  CC-BY-4.0, admitted by ADR 0017), needs
  `third_party/hvsr/MANIFEST.toml` and its attribution in the
  source header.
- **Flagged files stay unread**, even where reading one would be
  convenient. The audit's list is binding here.
- **Copyright notices in that tree are not evidence** of dates,
  ownership, or order (standing ruling 2026-09-14).
- **Test data** is the maintainer's own, used black-box in
  scratch and never committed (ruling 2026-09-08); fixtures in
  this repository are synthetic.

## 3. The records kept here

- **`PROVENANCE.md`** in this repository records every external
  source consulted for its code and documents, per module, in the
  same PR as the work that consulted it. The core's log covers the
  core; this one covers what lives here.
- **Vendored code** would sit under this repository's own
  `third_party/`, through the core's vendoring gate and `NOTICE`.
  One tree exists, `third_party/hvsr/`: the attribution record of
  the hvsr port's CC-BY-4.0 upstream (`MANIFEST.toml`) and that
  licence's text, and no upstream code. The core's vendored
  PocketFFT is compiled from the core checkout at the pin, never
  copied into this tree.
