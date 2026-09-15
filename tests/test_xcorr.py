#!/usr/bin/env python3
# the xcorr anchors: docs/specs/xcorr-v1.md sect. 6, A1 through A6.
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
the xcorr anchors: docs/specs/xcorr-v1.md sect. 6, A1 through A6.

A1 holds the cpu backend to an independent numpy construction of the
spec's sect. 3 math over the parameter grid; A2 pins the lag sign
with a plane wave; A3 the rotation; A4 the involution and the sym
shortcut; A5 rides A1's decon cells; A6 the RMS curve. A7 (cpu/gpu
agreement) joins when the cuda backend exists; A8 (the published
figure) is a maintainer-run check on real data and never sits in ci.

    tests/test_xcorr.py --build build --core <core checkout>
'''
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
checks = 0
RTOL   = 1e-6


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'  FAIL {name}: {detail}')


def close(name, got, want, rtol=RTOL):
    scale = np.max(np.abs(want))
    err   = np.max(np.abs(got - want)) / (scale if scale > 0 else 1.0)
    check(name, err <= rtol, f'rel err {err:g}')


## ---- the reference: sect. 3 of the spec, straightforwardly -------

def rotated(X, c, theta, rotate):
    '''component c of a station's spectra under the pair rotation:
    R = E cos + N sin, T = -E sin + N cos; Z and P pass through.'''
    if not rotate or c >= 2:
        return X[c]
    if c == 0:
        return X[1] * np.cos(theta) + X[0] * np.sin(theta)
    return X[0] * np.cos(theta) - X[1] * np.sin(theta)


def reference(X, recs=None, masters=None, rotate=False, dtheta=0.0,
              decon=False, eps=1e-4):
    '''X: list of (nwin, nr, nfreq) complex arrays, one per
    component. returns (nblocks, nm, nr, nfreq) complex128.'''
    ncomp = len(X)
    nwin, nr, nfreq = X[0].shape
    if masters is None:
        masters = list(range(nr))
    if recs is not None:
        recs = np.asarray(recs, dtype=np.float64)
    nm  = len(masters)
    acc = np.zeros((ncomp * ncomp, nm, nr, nfreq), dtype=np.complex128)

    pref = None
    if decon:
        pref = [np.mean(np.abs(X[c][:, masters, :].astype(np.complex128))
                        ** 2, axis=(0, 1)) for c in range(ncomp)]
        if rotate:
            h = 0.5 * (pref[0] + pref[1])
            pref[0] = pref[1] = h

    for mi, m in enumerate(masters):
        for r in range(nr):
            theta = 0.0
            if rotate:
                theta = np.arctan2(recs[1, r] - recs[1, m],
                                   recs[0, r] - recs[0, m]) \
                        + np.deg2rad(dtheta)
            Xm = [rotated([X[c][:, m, :].astype(np.complex128)
                           for c in range(ncomp)], i, theta, rotate)
                  for i in range(ncomp)]
            Xr = [rotated([X[c][:, r, :].astype(np.complex128)
                           for c in range(ncomp)], j, theta, rotate)
                  for j in range(ncomp)]
            for i in range(ncomp):
                for j in range(ncomp):
                    v = Xm[i] * np.conj(Xr[j])
                    if decon:
                        v = v / (np.abs(Xm[i]) ** 2 + eps * pref[i])
                    acc[i * ncomp + j, mi, r, :] = v.sum(axis=0)
    return acc


def reference_time(acc, ntime, lmax):
    ct  = np.fft.irfft(acc, n=ntime, axis=-1)
    lag = [(l + ntime) % ntime for l in range(-lmax, lmax + 1)]
    return ct[..., lag].astype(np.float64)


def reference_rms(X, masters=None, decon=False, eps=1e-4):
    '''the running curve on the single-component (or ZZ) block.'''
    ncomp = len(X)
    zc    = 0 if ncomp == 1 else 2
    nwin, nr, nfreq = X[0].shape
    if masters is None:
        masters = list(range(nr))
    Z   = X[zc].astype(np.complex128)
    out = np.zeros(nwin)
    S   = np.zeros((len(masters), nr, nfreq), dtype=np.complex128)
    pref = None
    if decon:
        pref = np.mean(np.abs(Z[:, masters, :]) ** 2, axis=(0, 1))
    for w in range(nwin):
        v = Z[w, masters, None, :] * np.conj(Z[w, None, :, :])
        if decon:
            v = v / (np.abs(Z[w, masters, None, :]) ** 2 + eps * pref)
        S += v
        out[w] = np.sqrt(np.sum(np.abs(S) ** 2)) / (w + 1)
    return out


## ---- driving the tool --------------------------------------------

class harness:
    def __init__(self, build, core, work):
        self.bin  = str(Path(build).resolve() / 'gbxcorr')
        self.work = Path(work)
        self.env  = dict(os.environ,
                         GB_DATAPATH=str(self.work / 'datapath'))
        (self.work / 'datapath').mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(Path(core) / 'python'))
        from gabbro.io import rsf
        self.rsf = rsf
        self.n   = 0

    def write(self, name, arr, d1=1.0, o1=0.0, keys=None):
        '''arr in numpy order (..., nfreq): axes reversed into rsf.'''
        path = self.work / name
        axes = [(arr.shape[-1], d1, o1)] + \
               [(n, 1.0, 0.0) for n in arr.shape[-2::-1]]
        with self.rsf.create(path, axes, dtype=str(arr.dtype),
                             pack=True, keys=keys) as g:
            g[:] = arr
        return str(path)

    def run(self, args, expect_fail=False):
        p = subprocess.run([self.bin] + args, capture_output=True,
                           env=self.env, cwd=self.work)
        if expect_fail:
            return p
        if p.returncode != 0:
            raise RuntimeError(f'gbxcorr {" ".join(args)}: '
                               f'{p.stderr.decode()}')
        return p

    def out(self, *, tag=None):
        self.n += 1
        return f'out{tag or self.n}.rsf'

    def read(self, name):
        return self.rsf.open(self.work / name).array


def fixture(rng, ncomp, nwin=5, nr=4, ntime=10):
    nfreq = ntime // 2 + 1
    return [(rng.standard_normal((nwin, nr, nfreq)) +
             1j * rng.standard_normal((nwin, nr, nfreq))
             ).astype(np.complex64) for _ in range(ncomp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build')
    ap.add_argument('--core', default='build-core')
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix='gb-xcorr-'))
    try:
        return body(harness(args.build, args.core, work))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def body(h):
    rng   = np.random.default_rng(7)
    ntime = 10
    df    = 0.1
    recs  = np.array([[0.0, 30.0, 55.0, 10.0],
                      [0.0, 40.0,  5.0, 90.0]], dtype=np.float32)
    rpath = h.write('recs.rsf', recs[::-1].T.astype(np.float32))
    ## recs on disk is n1=2 (x, y), n2=nr: numpy order (nr, 2).
    rpath = h.write('recs.rsf', recs.T.copy())

    ## ---- A1: numpy exactness over the grid -----------------------
    for ncomp in (1, 3, 4):
        X     = fixture(rng, ncomp, ntime=ntime)
        paths = [h.write(f'c{ncomp}{c}.rsf', X[c], d1=df,
                         keys={'fft1_n': ntime}) for c in range(ncomp)]
        grid  = [dict()]
        grid += [dict(decon=True)]
        if ncomp >= 3:
            grid += [dict(rotate=True), dict(rotate=True, decon=True),
                     dict(rotate=True, dtheta=15.0)]
        for g in grid:
            argv = list(paths)
            o    = h.out()
            argv.append(f'out={o}')
            if g.get('rotate'):
                argv += ['rotate=y', f'recs={rpath}']
            if g.get('dtheta'):
                argv += [f'dtheta={g["dtheta"]}']
            if g.get('decon'):
                argv += ['decon=y', 'eps=1e-3']
            h.run(argv)
            want = reference(X, recs=recs, eps=1e-3, **g)
            close(f'A1 ncomp={ncomp} {g or "plain"}', h.read(o), want)

            ## domain=time on the same cell.
            ot = h.out()
            h.run([a if a != f'out={o}' else f'out={ot}'
                   for a in argv] + ['domain=time'])
            lmax = (ntime - 1) // 2
            close(f'A1 time ncomp={ncomp} {g or "plain"}',
                  h.read(ot), reference_time(want, ntime, lmax))

    ## masters= subset, single component.
    X  = fixture(rng, 1, ntime=ntime)
    p  = h.write('sub.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    ms = np.array([2, 0], dtype=np.int32)
    mp = h.write('masters.rsf', ms)
    o  = h.out()
    h.run([p, f'out={o}', f'masters={mp}'])
    close('A1 masters subset', h.read(o),
          reference(X, masters=[2, 0]))

    ## maxlag trims the lag axis.
    o = h.out()
    h.run([p, f'out={o}', 'domain=time', f'maxlag={2 / (ntime * df)}'])
    full = reference_time(reference(X), ntime, (ntime - 1) // 2)
    check('A1 maxlag trims', h.read(o).shape[-1] == 5,
          f'shape {h.read(o).shape}')
    close('A1 maxlag values', h.read(o), full[..., 4 - 2:4 + 3])

    ## ---- A2: the lag sign ----------------------------------------
    ## a wave moving +x: the master sits downstream, its record is
    ## later, and the peak must land at positive lag (spec sect. 3).
    nwin, nr = 6, 3
    xpos  = np.array([0.0, 8.0, 16.0])
    slow  = 0.25                              # [s/m] moveout
    nfreq = ntime // 2 + 1
    f     = np.arange(nfreq) * df
    S     = (rng.standard_normal((nwin, 1, nfreq)) +
             1j * rng.standard_normal((nwin, 1, nfreq)))
    Xpw   = (S * np.exp(-2j * np.pi * f * slow * xpos[None, :, None])
             ).astype(np.complex64)
    p = h.write('pw.rsf', Xpw, d1=df, keys={'fft1_n': ntime})
    o = h.out()
    h.run([p, f'out={o}', 'domain=time', 'sym=n'])
    ct   = h.read(o)                          # (1, nm, nr, nlag)
    lags = np.arange(ntime) - (ntime - 1) // 2
    m, r = 2, 0                               # master downstream
    peak = lags[np.argmax(np.abs(ct[0, m, r]))]
    dt   = 1.0 / (ntime * df)
    want = slow * (xpos[m] - xpos[r]) / dt
    check('A2 positive lag is the master later', peak == want,
          f'peak {peak} want {want}')
    peak = lags[np.argmax(np.abs(ct[0, r, m]))]
    check('A2 and the swap is the mirror', peak == -want,
          f'peak {peak} want {-want}')

    ## ---- A3: rotation --------------------------------------------
    ## radial motion along a line of stations: TT is empty, RR is
    ## not, and ZZ does not care about dtheta.
    line = np.zeros((2, nr), dtype=np.float32)
    line[0] = xpos
    lp   = h.write('line.rsf', line.T.copy())
    Z    = fixture(rng, 1, nwin=nwin, nr=nr, ntime=ntime)[0]
    Nc   = np.zeros_like(Xpw)
    p3   = [h.write('a3N.rsf', Nc, d1=df, keys={'fft1_n': ntime}),
            h.write('a3E.rsf', Xpw, d1=df, keys={'fft1_n': ntime}),
            h.write('a3Z.rsf', Z, d1=df, keys={'fft1_n': ntime})]
    o = h.out()
    h.run(p3 + [f'out={o}', 'rotate=y', f'recs={lp}'])
    C  = h.read(o)                            # (9, nm, nr, nfreq)
    rr = np.max(np.abs(C[0]))
    tt = np.max(np.abs(C[4]))
    check('A3 radial motion leaves TT empty',
          tt <= 1e-10 * rr, f'TT/RR {tt / rr:g}')
    o2 = h.out()
    h.run(p3 + [f'out={o2}', 'rotate=y', f'recs={lp}', 'dtheta=37'])
    close('A3 ZZ ignores dtheta', h.read(o2)[8], C[8])

    ## ---- A4: the involution and the shortcut ---------------------
    X3    = fixture(rng, 3, nwin=4, nr=4, ntime=ntime)
    paths = [h.write(f'a4{c}.rsf', X3[c], d1=df,
                     keys={'fft1_n': ntime}) for c in range(3)]
    o = h.out()
    h.run(paths + [f'out={o}', 'rotate=y', f'recs={rpath}', 'sym=n'])
    C  = h.read(o)
    ok = True
    nr4  = C.shape[1]
    off  = ~np.eye(nr4, dtype=bool)
    for i in range(3):
        for j in range(3):
            hcount = (i < 2) + (j < 2)
            sg     = 1.0 if hcount % 2 == 0 else -1.0
            lhs    = C[i * 3 + j]
            sw     = np.conj(np.swapaxes(C[j * 3 + i], 0, 1))
            ## the sign flips with the pair azimuth, so a station
            ## paired with itself carries + whatever the block: the
            ## swap is the identity there and nothing turns.
            want   = np.where(off[:, :, None], sg * sw, sw)
            if np.max(np.abs(lhs - want)) > RTOL * np.max(np.abs(lhs)):
                ok = False
    check('A4 the involution holds on the brute force', ok)
    o2 = h.out()
    h.run(paths + [f'out={o2}', 'rotate=y', f'recs={rpath}', 'sym=y'])
    close('A4 sym=y equals the brute force', h.read(o2), C)

    ## and the shortcut stands down where it is not exact.
    o3 = h.out()
    h.run(paths + [f'out={o3}', 'rotate=y', f'recs={rpath}',
                   'sym=y', 'decon=y'])
    close('A4 sym stands down under decon', h.read(o3),
          reference(X3, recs=recs, rotate=True, decon=True))

    ## ---- A6: the RMS curve ---------------------------------------
    X  = fixture(rng, 1, nwin=48, nr=3, ntime=ntime)
    p  = h.write('a6.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    o  = h.out()
    h.run([p, f'out={o}', 'rms=y', 'rmsout=a6rms.rsf'])
    got = h.read('a6rms.rsf')
    close('A6 the curve equals numpy', got, reference_rms(X))
    ## with the self-pairs in the norm, uncorrelated noise falls
    ## toward the autocorrelation floor and flattens there; the
    ## decay lives in the early curve, the flatness in the tail.
    tail = got[24:]
    n    = np.arange(24, 48) + 1.0
    fit  = np.polyfit(np.log(n), np.log(tail), 1)[0]
    check('A6 the tail sits on the flat autocorrelation floor',
          abs(fit) < 0.15, f'slope {fit:.3f}')
    check('A6 the curve falls toward the floor',
          got[0] > 1.5 * got[-1], f'{got[0]:g} vs {got[-1]:g}')

    ## sym on: the curve counts the mirrored half too.
    o = h.out()
    h.run([p, f'out={o}', 'rms=y', 'rmsout=a6b.rsf', 'sym=y'])
    close('A6 sym does not change the curve', h.read('a6b.rsf'),
          reference_rms(X))

    ## ---- refusals and the device story ----------------------------
    p = h.write('ref.rsf', X[0], d1=df)
    r = h.run([p, f'out={h.out()}', 'rotate=y'], expect_fail=True)
    check('rotate without three components is refused',
          r.returncode != 0 and b'three-component' in r.stderr,
          r.stderr.decode())
    r = h.run([p, f'out={h.out()}', 'rms=y'], expect_fail=True)
    check('rms without rmsout is refused',
          r.returncode != 0 and b'rmsout' in r.stderr)
    r = h.run([p, f'out={h.out()}', 'device=cuda'], expect_fail=True)
    check('device=cuda refuses on a cpu-only build',
          r.returncode != 0 and b'not a cuda build' in r.stderr)
    r = h.run([p, f'out={h.out(tag="dev")}'])
    check('device=auto says it fell back, once',
          r.stderr.decode().count('device=cpu (not a cuda build)') == 1,
          r.stderr.decode())
    r = h.run([p, f'out={h.out(tag="devq")}', 'device=cpu'])
    check('device=cpu is silent', b'device=' not in r.stderr,
          r.stderr.decode())

    print(f'xcorr anchors: {checks} checks, {len(fails)} failed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
