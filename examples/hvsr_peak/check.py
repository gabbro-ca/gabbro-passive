#!/usr/bin/env python3
# the hvsr_peak example's claim, checked on the flow's outputs.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
#
# Copyright 2026 The gabbro authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the hvsr_peak example's claim, checked on the flow's outputs.

The STA/LTA gate drops the one window the burst spoils and no other;
the combined ratio is the vector sum of the two horizontal rows; each
receiver's peak sits within PEAK_BINS of the peak of the known curve,
sqrt(2) |G| smoothed as hvsr smooths it; and the mean of the
receivers' ratios lies within MEAN_TOL of that curve at every bin of
the band. Run after gb run, in the flow's directory; exits 1 when any
claim fails.
'''
import sys

import numpy as np

import gabbro

## the flow's parameters, read from its source: no byte code is
## written, so an edit to flow.py can never be shadowed by a stale one
sys.dont_write_bytecode = True
from flow import CFG, truth                                 # noqa: E402

VSUM_TOL  = 1e-5    # relative error of the vector-sum identity (float32)
PEAK_BINS = 1       # [bins] most a receiver's peak may sit from the known one
MEAN_TOL  = 0.10    # relative error of the receivers' mean, at every bin


def report(name, ok, detail):
    '''print one claim's verdict.

    Args:
        name   : what is claimed
        ok     : whether it holds
        detail : the numbers behind the verdict

    Returns:
        ok
    '''
    print(f'{"ok  " if ok else "FAIL"} {name}: {detail}')
    return ok


def main():
    c         = CFG
    ok        = True
    hv        = gabbro.open('hv.rsf')
    ax1       = hv.axes[0]
    nrec      = hv.axes[1].n
    freq      = ax1.o + ax1.d * np.arange(ax1.n)
    rows      = np.asarray(hv.array, dtype=np.float64).reshape(-1, nrec, ax1.n)
    kept      = np.asarray(gabbro.open('kept.rsf').array).reshape(-1)
    smooth, _ = truth((ax1.n, ax1.d, ax1.o))
    kt        = int(np.argmax(smooth))

    ## the gate: every window kept but the burst's
    want      = [c['nwin'] - (r == c['brec']) for r in range(nrec)]
    ok       &= report('windows kept', kept.tolist() == want,
                       f'{kept.tolist()} per receiver, want {want}')

    for r in range(nrec):
        comb, h1, h2 = rows[0, r], rows[1, r], rows[2, r]
        err  = float(np.max(np.abs(comb - np.hypot(h1, h2)) / comb))
        ok  &= report(f'receiver {r} vector sum', err <= VSUM_TOL,
                      f'combined against sqrt(H1^2 + H2^2): {err:.1e}, '
                      f'at most {VSUM_TOL:.0e}')
        k    = int(np.argmax(comb))
        ok  &= report(f'receiver {r} peak', abs(k - kt) <= PEAK_BINS,
                      f'{freq[k]:.4f} Hz, {comb[k]:.2f}; known {freq[kt]:.4f} Hz, '
                      f'{smooth[kt]:.2f}; {k - kt:+d} bins, at most {PEAK_BINS}')

    mean = rows[0].mean(axis=0)
    rel  = mean / smooth - 1
    j    = int(np.argmax(np.abs(rel)))
    ok  &= report('the mean ratio on the known curve', abs(rel[j]) <= MEAN_TOL,
                  f'worst {rel[j]:+.1%} at {freq[j]:.3f} Hz, median {np.median(rel):+.1%} '
                  f'over {ax1.n} bins from {freq[0]:.3f} to {freq[-1]:.3f} Hz, '
                  f'within {MEAN_TOL:.0%}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
