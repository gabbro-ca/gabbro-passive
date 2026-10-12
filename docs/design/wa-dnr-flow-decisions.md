# The WA DNR flow: the decisions behind its conventions

Updated 2026-10-12 00:10 MDT

The decision record for `examples/wa_dnr/`: where the flow departs
from the WA DNR Phase I deliverable (the core's
`docs/design/wa-dnr-reproduction.md`), and which ruling of the
core's triage each departure rests on. The example's
[README](../../examples/wa_dnr/README.md) says what the flow does and
what `check.py` holds it to; this page keeps the pointers into the
core's review packets, which a reader running the example need not
follow. Each departure is a decision for the maintainer.

## Conventions that differ from the deliverable

- **The window selection** is decided on Z and applied to N and E,
  so the three cubes stay congruent for the correlator.
- **The balance** is `scale axis=1` (each trace to unit peak), a
  stand-in for the temporal balance until its definition is
  confirmed.
- **The SEG-Y export** starts its time axis at zero (zero lag at
  sample round(maxlag / dt)) because the lag origin does not fit the
  two-byte delay field, and the 40 ms interval goes to the rev 2
  extended field, where the deliverable wrote it as an unsigned
  two-byte value in rev 1.
- **The dispersion panels** come out frequency by velocity; the
  deliverable's are velocity by frequency (a transpose).
- **The velocity map** is the flow's own addition; the deliverable
  stops at the panels. Its knobs and their rulings:
  - `pickpanel` on the broadband ZZ panel, windowed to `pick.fmax`
    (5 Hz), for the reference curve: ruling 37 of the core's
    2026-09-26 review. Above about 6 Hz the panel is under its noise
    floor and a reference picked there follows noise (the README's
    "What it does not yet get right" has the numbers).
  - `pickdisp` on the ZZ block: `pick.dmin` in metres and `pick.tier`
    are the knobs the real array needs (two-station D7 of the core's
    triage).
  - `pick.repick` `y` re-picks a pick that has left the reference's
    branch, which a reference picked from these data allows, and
    `pick.minlam` 0.383 leaves a pair unpicked at a frequency where it
    is nearer than 0.383 of a wavelength, where tier 1 reads low. Both
    are two-station D8, rulings 33 and 34 of the core's triage, ruled
    for this flow and not as the tool's defaults.
  - `raytomo` under an L-curve whose sweep `tomo.epsmin` to
    `tomo.epsmax` is set for metre-scaled rays (tomography D7).

## The band to 5 Hz

The map's claims reach 5 Hz since 2026-09-27, when the flow took
`pick.repick` and `pick.minlam` (two-station D8; rulings 33 and 34).
Before, the ridge's chain slipped a cycle fast above 2 Hz, and the
map there was $+12\%$, $+16\%$ and $+13\%$ at 3, 4 and 5 Hz on seed
2026 and up to $+36\%$ on the other two; `check.py` claimed 0.5 to
2 Hz only. The re-pick takes it to $+2\%$, $+2\%$ and $0\%$, and the
floor takes 0.5 Hz from $-6.8\%$, where two pairs a tenth and a
fifth of a wavelength long read about 40% low, to $+2.1\%$.

## The triage's size

The first triage of the flow ran at 64 windows by 8 stations (the
core's `docs/design/critic-review-2026-09-26.md` sect. 6); at that
size the map is 16% high at 2 Hz, and from 96 windows its median is
within 5.3% of $c(f)$ at every frequency from 0.5 to 2 Hz, which is
why `ci.json` uses 192 windows (the README's table).
