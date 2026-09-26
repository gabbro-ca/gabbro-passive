#!/usr/bin/env python3
# the xcorr_lag example's claim, checked on the flow's outputs.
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
# Algorithm:  the lag convention of docs/specs/xcorr-v1.md sect. 3.
'''
the xcorr_lag example's claim, checked on the flow's outputs.

The lag axis is symmetric about an exact zero and holds maxlag either
side; the correlation with B as master peaks at +delay and with A as
master at -delay, positive lag being energy that reaches the master
later; each station's autocorrelation peaks at zero lag; the peak's
correlation coefficient is the one the construction predicts, within
RHO_TOL; and the header counts the windows stacked. Run after gb run,
in the flow's directory; exits 1 when any claim fails.
'''
import math
import sys

import numpy as np

import gabbro

## the flow's parameters, read from its source: no byte code is
## written, so an edit to flow.py can never be shadowed by a stale one
sys.dont_write_bytecode = True
from flow import CFG                                        # noqa: E402

AXIS_TOL = 1e-6     # [s] rounding allowed on the lag axis
RHO_TOL  = 0.03     # absolute tolerance on the peak's correlation coefficient
NAMES    = 'AB'     # receiver and master indices 0 and 1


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


def predicted_rho():
    '''the correlation coefficient at the delay the construction gives.

    The field has unit variance and each station adds noise of
    variance var. B's window holds the field for its last nt - kd
    samples only (convolve's zeros before the delay), so the pair
    shares nt - kd samples of field per window, A's energy is
    nt (1 + var) per window and B's (nt - kd) + nt var.

    Returns:
        (nt - kd) / sqrt(nt (1 + var) ((nt - kd) + nt var))
    '''
    c  = CFG
    nt = c['nt']
    kd = round(c['delay'] / c['dt'])
    return (nt - kd) / math.sqrt(nt * (1 + c['var']) * ((nt - kd) + nt * c['var']))


def main():
    c    = CFG
    ok   = True
    xc   = gabbro.open('xc.rsf')
    ax1  = xc.axes[0]
    lag  = ax1.o + ax1.d * np.arange(ax1.n)
    cc   = np.asarray(xc.array, dtype=np.float64).reshape(2, 2, ax1.n)
    nl   = round(c['maxlag'] / c['dt'])

    ## the axis: 2 L + 1 lags of dt, zero in the middle
    ok  &= report('lag axis', ax1.n == 2 * nl + 1 and abs(lag[nl]) <= AXIS_TOL
                  and abs(ax1.d - c['dt']) <= AXIS_TOL,
                  f'{ax1.n} lags of {ax1.d:g} s from {ax1.o:g} s, {lag[nl]:g} s at '
                  f'sample {nl}; want {2 * nl + 1} of {c["dt"]:g} s, zero at {nl}')

    ## each pair's peak: +delay with B as master, -delay with A
    for m in range(2):
        for r in range(2):
            want = 0.0 if m == r else (c['delay'] if m == 1 else -c['delay'])
            k    = int(np.argmax(cc[m, r]))
            ok  &= report(f'master {NAMES[m]}, receiver {NAMES[r]}',
                          abs(lag[k] - want) <= ax1.d / 2,
                          f'peak at {lag[k]:+.2f} s, want {want:+.2f} s')

    ## the coherent part: the coefficient the construction predicts
    rho  = float(cc[1, 0].max() / np.sqrt(cc[0, 0].max() * cc[1, 1].max()))
    want = predicted_rho()
    ok  &= report('correlation coefficient at the delay', abs(rho - want) <= RHO_TOL,
                  f'{rho:.4f}, predicted {want:.4f}, within {RHO_TOL}')

    nwin = int(xc.header.get('xcorr_nwin', -1))
    ok  &= report('windows stacked', nwin == c['nwin'],
                  f'xcorr_nwin={nwin}, want {c["nwin"]}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
