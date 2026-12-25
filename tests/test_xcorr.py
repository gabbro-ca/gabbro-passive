#!/usr/bin/env python3
# the xcorr anchors: docs/specs/xcorr-v1.md sect. 6, A1 through A7.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
# Updated December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the xcorr anchors: docs/specs/xcorr-v1.md sect. 6, A1 through A7.

A1 holds the cpu backend to an independent numpy construction of the
spec's sect. 3 math over the parameter grid; A2 pins the lag sign
with a plane wave; A3 the rotation; A4 the involution and the sym
shortcut; A5 rides A1's decon cells; A6 the RMS curve; A9 the
master batches; A10 per-window whitening; A11 the zero-power
rule of both estimators. A7 is the cpu/gpu
agreement gate: it runs when the build carries the cuda backend and
a card is visible, and says out loud when it skips, so the suite
passes on a cpu-only machine. A8 (the published figure) is a
maintainer-run check on real data and never sits in ci.

a run that fails after its output exists leaves none behind
(gabbro-ca/gabbro#175), the checks after A11.

a card the build holds no kernel image for (gabbro-ca/gabbro#177):
device=cuda refuses it before any output and device=auto takes the
cpu with its notice, with the device story's checks; whenever A7
skips, it gives the tool's own reason.

every anchor but A7 runs the tool with device=cpu explicitly, so a
cuda build on a card machine still measures the reference path.

    tests/test_xcorr.py --build build --core <core checkout>
    make agreement            # the cuda build, then this suite with
                              # --require-cuda: a skipped A7 fails
'''
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
skips  = []
checks = 0
RTOL   = 1e-6
AGREE  = 1e-4                   # cuda against cpu, spec sect. 6
FLOOR  = 1e-6                   # of max |C|: elements compared


def skip(name, why):
    skips.append(name)
    print(f'  SKIP {name}: {why}')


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


def agree(name, cuda, cpu, rtol=AGREE):
    '''the agreement gate's measure: the suite's relative error, over
    the elements above FLOOR of the maximum (spec sect. 6).'''
    scale = np.max(np.abs(cpu))
    mask  = np.abs(cpu) > FLOOR * scale
    err   = np.max(np.abs(cuda - cpu)[mask]) / (scale if scale > 0 else 1.0)
    check(name, err <= rtol, f'rel err {err:g}')


## ---- the reference: sect. 3 of the spec, straightforwardly -------

def rotated(X, c, theta, rotate):
    '''component c of a station's spectra under the pair rotation:
    R = E cos + N sin, T = E sin - N cos; Z and P pass through.'''
    if not rotate or c >= 2:
        return X[c]
    if c == 0:
        return X[1] * np.cos(theta) + X[0] * np.sin(theta)
    return X[1] * np.sin(theta) - X[0] * np.cos(theta)


def per_window(v, den):
    '''a window's normalized product: v over den where den is above
    zero; where it vanishes the window had no power at that bin in the
    master (and, under whitening, none in the receiver) and the
    reference power is zero too, so the window adds nothing there
    (spec sect. 3, the zero-power rule).'''
    live = den > 0
    return np.where(live, v / np.where(live, den, 1.0), 0.0)


def reference(X, recs=None, masters=None, rotate=False, dtheta=0.0,
              decon=False, eps=1e-4, norm=None, live=None):
    '''X: list of (nwin, nr, nfreq) complex arrays, one per
    component. returns (nblocks, nm, nr, nfreq) complex128. norm is
    none, decon, or whiten (spec sect. 3); decon=True is the
    older spelling of norm='decon'. live, (nwin, nr) bool, marks the
    station windows left in (sect. 3, input that is not finite): X is
    zero where it is False, and the reference power is the mean over
    the master windows it leaves.'''
    ncomp = len(X)
    nwin, nr, nfreq = X[0].shape
    norm  = norm or ('decon' if decon else 'none')
    if masters is None:
        masters = list(range(nr))
    if recs is not None:
        recs = np.asarray(recs, dtype=np.float64)
    nm  = len(masters)
    acc = np.zeros((ncomp * ncomp, nm, nr, nfreq), dtype=np.complex128)

    pref = None
    if norm != 'none':
        pref = [np.mean(np.abs(X[c][:, masters, :].astype(np.complex128))
                        ** 2, axis=(0, 1)) for c in range(ncomp)]
        if live is not None:
            k    = np.mean(live[:, masters])
            pref = [q / k if k > 0 else 0.0 * q for q in pref]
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
                    if norm == 'decon':
                        v = per_window(v, np.abs(Xm[i]) ** 2 + eps * pref[i])
                    elif norm == 'whiten':
                        v = per_window(v, np.abs(Xm[i]) * np.abs(Xr[j]) +
                                       eps * np.sqrt(pref[i] * pref[j]))
                    acc[i * ncomp + j, mi, r, :] = v.sum(axis=0)
    return acc


def reference_time(acc, ntime, lmax):
    ct  = np.fft.irfft(acc, n=ntime, axis=-1)
    lag = [(l + ntime) % ntime for l in range(-lmax, lmax + 1)]
    return ct[..., lag].astype(np.float64)


def reference_rms(X, masters=None, decon=False, eps=1e-4, norm=None,
                  live=None):
    '''the running curve on the single-component (or ZZ) block.'''
    ncomp = len(X)
    zc    = 0 if ncomp == 1 else 2
    norm  = norm or ('decon' if decon else 'none')
    nwin, nr, nfreq = X[0].shape
    if masters is None:
        masters = list(range(nr))
    Z   = X[zc].astype(np.complex128)
    out = np.zeros(nwin)
    S   = np.zeros((len(masters), nr, nfreq), dtype=np.complex128)
    pref = None
    if norm != 'none':
        pref = np.mean(np.abs(Z[:, masters, :]) ** 2, axis=(0, 1))
        if live is not None:
            pref = pref / np.mean(live[:, masters])
    for w in range(nwin):
        v = Z[w, masters, None, :] * np.conj(Z[w, None, :, :])
        if norm == 'decon':
            v = per_window(v, np.abs(Z[w, masters, None, :]) ** 2 +
                           eps * pref)
        elif norm == 'whiten':
            v = per_window(v, np.abs(Z[w, masters, None, :]) *
                           np.abs(Z[w, None, :, :]) + eps * pref)
        S += v
        out[w] = np.sqrt(np.sum(np.abs(S) ** 2)) / (w + 1)
    return out


def overflowing(path):
    '''a packed file's bytes with n1, n2, n3 declared 2^31 - 1 each: a
    shape of about 2^93 elements, which a pipe cannot be measured
    against (the 2026-09-25 external review, 4.10).'''
    d = open(path, 'rb').read()
    for k in (b'n1', b'n2', b'n3'):
        d = re.sub(rb'(?m)^' + k + rb'=\d+$', k + b'=2147483647', d, count=1)
    return d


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
        ## what this build and this machine can do: cuda_built from
        ## --describe, the cards from device=cuda runs on a speck, and
        ## when no card runs it, the tool's own words for why (a card
        ## the build holds no kernel image for is not "no card").
        d = subprocess.run([self.bin, '--describe'], capture_output=True,
                           env=self.env, cwd=self.work)
        self.cuda_built = json.loads(d.stdout)['device']['cuda_built']
        self.ncard      = 0
        self.why        = 'not a cuda build'
        if self.cuda_built:
            speck = np.ones((1, 1, 2), dtype=np.complex64)
            path  = self.write('speck.rsf', speck)
            for n in (1, 2):
                r = self.run([path, 'out=speck_out.rsf', 'device=cuda',
                              f'ngpu={n}'], expect_fail=True)
                if r.returncode == 0:
                    self.ncard = n
                elif n == 1:
                    err      = r.stderr.decode().strip().splitlines()
                    self.why = err[-1] if err else \
                        f'device=cuda exited {r.returncode}'

    def write(self, name, arr, d1=1.0, o1=0.0, keys=None):
        '''arr in numpy order (..., nfreq): axes reversed into rsf.'''
        path = self.work / name
        axes = [(arr.shape[-1], d1, o1)] + \
               [(n, 1.0, 0.0) for n in arr.shape[-2::-1]]
        with self.rsf.create(path, axes, dtype=str(arr.dtype),
                             pack=True, keys=keys) as g:
            g[:] = arr
        return str(path)

    def run(self, args, expect_fail=False, env=None):
        '''runs the tool; device=cpu unless the caller says which.'''
        if not any(a.startswith('device=') for a in args):
            args = args + ['device=cpu']
        p = subprocess.run([self.bin] + args, capture_output=True,
                           env=env or self.env, cwd=self.work)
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


def subnormal_cell(h, df, ntime):
    '''A11's zero-power cell with its denominator subnormal in float32
    (the ruling of 2026-09-26 on the device's denominator): station 0
    empty at one bin in every window, the others at a tiny amplitude
    there, so at a tiny eps the water level, eps P or eps sqrt(P_i P_j),
    is positive in double and subnormal in float32, where its
    reciprocal overflows. the host adds nothing for station 0, a zero
    over a positive denominator; a backend that multiplies by that
    reciprocal writes 0 times inf. returns the spectra, their path,
    the bin, and eps.'''
    rng  = np.random.default_rng(30)
    nwin = 20                       # windows, as A7's other zero cell
    kbin = 2                        # the bin station 0 is empty at
    amp  = 1e-11                    # the live stations' amplitude there
    eps  = 1e-20                    # so eps P is about 7.5e-43
    X    = fixture(rng, 1, nwin=nwin, ntime=ntime)
    X[0][:, 0, kbin]  = 0.0
    X[0][:, 1:, kbin] = amp * np.exp(2j * np.pi * rng.uniform(size=(nwin, 3)))
    p    = h.write('a11subn.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    return X, p, kbin, eps


def dead_adds_nothing(C, kbin):
    '''station 0, master or receiver, is exactly zero at the bin.'''
    return bool(np.all(C[:, 0, :, kbin] == 0) and
                np.all(C[:, :, 0, kbin] == 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build')
    ap.add_argument('--core', default='build-core')
    ap.add_argument('--require-cuda', action='store_true',
                    help='a skipped A7 is a failure (the agreement gate)')
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix='gb-xcorr-'))
    try:
        h  = harness(args.build, args.core, work)
        rc = body(h)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if args.require_cuda and 'A7' in skips:
        print(f'xcorr anchors: --require-cuda but A7 skipped: {h.why}')
        return 1
    return rc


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
        grid += [dict(decon=True), dict(norm='whiten')]
        if ncomp >= 3:
            grid += [dict(rotate=True), dict(rotate=True, decon=True),
                     dict(rotate=True, dtheta=15.0),
                     dict(rotate=True, norm='whiten')]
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
            if g.get('norm'):
                argv += [f'norm={g["norm"]}', 'eps=1e-3']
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

    ## the header records the window count, so the amplitude of a stack
    ## (a sum over windows) can be read from the file, in every mode.
    for argv, tag in (([], 'none'), (['norm=decon'], 'decon'),
                      (['norm=whiten'], 'whiten'),
                      (['domain=time'], 'time')):
        o = h.out()
        h.run([p, f'out={o}'] + argv)
        hdr = h.rsf.RsfFile(h.work / o).header
        check(f'A1 the header records the window count, {tag}',
              hdr.get('xcorr_nwin') == str(X[0].shape[0]), str(hdr))

    ## maxlag trims the lag axis.
    o = h.out()
    h.run([p, f'out={o}', 'domain=time', f'maxlag={2 / (ntime * df)}'])
    full = reference_time(reference(X), ntime, (ntime - 1) // 2)
    check('A1 maxlag trims', h.read(o).shape[-1] == 5,
          f'shape {h.read(o).shape}')
    close('A1 maxlag values', h.read(o), full[..., 4 - 2:4 + 3])
    ## maxlag= past the lags the window holds is capped, and said, with
    ## the value used; at or inside them it is silent. at fft1_n=10 the
    ## lags are -4..4 of dt=1 s, so maxlag=5 (the wrap) is a cap too.
    for ml, capped in ((100, True), (5, True), (4, False), (2, False),
                       ('1e300', True), ('inf', True)):
        o = h.out()
        r = h.run([p, f'out={o}', 'domain=time', f'maxlag={ml}'],
                  expect_fail=True)
        said = r.stderr.decode()
        if r.returncode != 0:
            check(f'A1 maxlag={ml} runs', False, f'rc {r.returncode} {said!r}')
            continue
        n = h.read(o).shape[-1]
        if capped:
            check(f'A1 maxlag={ml} is capped to the lags there are, said',
                  n == 9 and 'maxlag=4 ' in said, f'n1 {n}, stderr {said!r}')
        else:
            check(f'A1 maxlag={ml} inside the window is silent',
                  n == 2 * ml + 1 and 'maxlag' not in said,
                  f'n1 {n}, stderr {said!r}')
    ## a maxlag= past what an int holds saturates explicitly: the full
    ## axis, the same bytes on every architecture (the 2026-09-25
    ## external review, 4.6: 1e300 gave n1=5 on arm64, n1=1 on x86-64).
    of, oh = h.out(), h.out()
    h.run([p, f'out={of}', 'domain=time'])
    r = h.run([p, f'out={oh}', 'domain=time', 'maxlag=1e300'],
              expect_fail=True)
    ok = r.returncode == 0
    if ok:
        ax = h.rsf.RsfFile(h.work / oh).axes[0]
        ok = (np.array_equal(h.read(oh), h.read(of)) and ax.n == 9 and
              ax.o == -4.0)
    check('A1 maxlag=1e300 is the full axis, bit for bit', ok,
          f'rc {r.returncode}')
    ## a given maxlag= that is negative or nan names no lag range (spec
    ## sect. 2, lags in [-maxlag, +maxlag]); it is refused rather than
    ## read as the full axis an omitted one gives (the 2026-10-15
    ## review, N12)
    for ml in ('-1', '-0.5', 'nan'):
        o = h.out()
        r = h.run([p, f'out={o}', 'domain=time', f'maxlag={ml}'],
                  expect_fail=True)
        check(f'A1 maxlag={ml} is refused by name',
              r.returncode != 0 and b'maxlag=' in r.stderr and
              not (h.work / o).exists(), r.stderr.decode()[-160:])

    ## an odd transform length: the half spectrum cannot tell 2k from
    ## 2k + 1, so the lag axis comes from fft1_n, and without it the
    ## tool refuses rather than guess.
    Xo = fixture(rng, 1, ntime=9)
    p  = h.write('odd.rsf', Xo[0], d1=df, keys={'fft1_n': 9})
    o  = h.out()
    h.run([p, f'out={o}', 'domain=time'])
    got = h.read(o)
    check('A1 time odd fft1_n keeps all nine lags', got.shape[-1] == 9,
          f'shape {got.shape}')
    if got.shape[-1] == 9:
        close('A1 time odd fft1_n', got, reference_time(reference(Xo), 9, 4))
    p  = h.write('nolen.rsf', X[0], d1=df)
    r  = h.run([p, f'out={h.out()}', 'domain=time'], expect_fail=True)
    check('A1 time without fft1_n is refused',
          r.returncode != 0 and b'fft1_n' in r.stderr, r.stderr.decode())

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

    ## the correlation is circular, and the lag axis is what the spec
    ## and the tool.toml say: at fft1_n = n the lags -L..L of dt, with
    ## L = (n - 1) // 2, so an even n leaves out n/2, which is +n/2 and
    ## -n/2 at once on the circle; each written lag l holds the direct
    ## circular correlation sum_t x_m((t + l) mod n) x_r(t).
    rng2 = np.random.default_rng(18)
    for n in (7, 8, 9, 10):
        x_r = rng2.standard_normal(n)
        x_m = np.roll(x_r, 2)                     # the master 2 samples later
        Xl  = np.stack([np.fft.rfft(x_m), np.fft.rfft(x_r)])[None]
        pl  = h.write(f'a2circ{n}.rsf', Xl.astype(np.complex64), d1=1.0 / n,
                      keys={'fft1_n': n})
        o   = h.out()
        h.run([pl, f'out={o}', 'domain=time', 'sym=n'])
        got = h.rsf.RsfFile(h.work / o)
        ax  = got.axes[0]
        L   = (n - 1) // 2
        lag = np.arange(-L, L + 1)
        want = np.array([np.dot(np.roll(x_m, -l), x_r) for l in lag])
        check(f'A2 fft1_n={n}: the lags are -{L}..{L} of dt, zero exact',
              ax.n == 2 * L + 1 and ax.o == -L * 1.0 and ax.d == 1.0,
              f'n1 {ax.n} o1 {ax.o} d1 {ax.d}')
        if ax.n == 2 * L + 1:
            close(f'A2 fft1_n={n}: the direct circular correlation',
                  np.array(got.array)[0, 0, 1], want)
    desc = json.loads(subprocess.run([h.bin, '--describe'],
                                     capture_output=True, env=h.env,
                                     cwd=h.work).stdout)['description']
    desc = ' '.join(desc.split())
    check('A2 the description says the correlation is circular, and the '
          'remedy', 'circular' in desc and 'fft1 n1=' in desc, desc[:80])
    check('A2 the description says which lags exist',
          '(fft1_n - 1)/2' in desc and 'fft1_n/2' in desc, desc[:80])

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

    ## the transverse handedness, independently of the rotation formula:
    ## T = R x Z with Z up, R turned clockwise (spec sect. 3). every station moves along one
    ## fixed horizontal direction u in phase with its vertical, the same
    ## signal everywhere, so block ij at pair (m, r) is
    ## (u . i-hat)(u . j-hat) sum_w |s|^2 with R-hat along the pair and
    ## T-hat from numpy's cross product; a flipped T negates RT, TR, TZ
    ## and ZT, which A1 (the formula transcribed), A3's radial motion
    ## and A4's involution cannot see.
    rng3 = np.random.default_rng(33)
    phi  = np.deg2rad(20.0)                      # [rad] ccw from east
    u    = np.array([np.cos(phi), np.sin(phi), 0.0])
    zhat = np.array([0.0, 0.0, 1.0])
    nrh  = recs.shape[1]
    S    = (rng3.standard_normal((4, 1, nfreq)) +
            1j * rng3.standard_normal((4, 1, nfreq))).astype(np.complex64)
    S    = np.repeat(S, nrh, axis=1)
    ph   = [h.write(f'a3h{c}.rsf', (S * a).astype(np.complex64), d1=df,
                    keys={'fft1_n': ntime})
            for c, a in (('N', u[1]), ('E', u[0]), ('Z', 1.0))]
    pw   = np.sum(np.abs(S[:, 0, :].astype(np.complex128)) ** 2, axis=0)
    want = np.zeros((9, nrh, nrh, nfreq))
    for m in range(nrh):
        for r in range(nrh):
            th   = np.arctan2(recs[1, r] - recs[1, m], recs[0, r] - recs[0, m])
            rhat = np.array([np.cos(th), np.sin(th), 0.0])
            that = np.cross(rhat, zhat)
            a    = [u @ rhat, u @ that, 1.0]
            for i in range(3):
                for j in range(3):
                    want[i * 3 + j, m, r] = a[i] * a[j] * pw
    for sym in ('y', 'n'):
        o = h.out()
        h.run(ph + [f'out={o}', 'rotate=y', f'recs={rpath}', f'sym={sym}'])
        close(f'A3 the transverse is R x Z, sym={sym}', h.read(o), want)
        hdr = h.rsf.RsfFile(h.work / o).header
        check(f'A3 the header records the clockwise transverse, sym={sym}',
              hdr.get('xcorr_transverse', '').strip('"') == 'clockwise', str(hdr))
    o = h.out()
    h.run([p3[2], f'out={o}'])
    check('A3 no transverse key without rotate=y',
          'xcorr_transverse' not in h.rsf.RsfFile(h.work / o).header, '')

    ## two distinct receivers at one point have no pair azimuth
    ## (atan2 of zero gives east), and swapping them turns nothing, so
    ## the rotation and the involution's sign are both undefined there:
    ## refused before any output, naming the receivers and the point
    ## (the geometry of the 2026-09-26 internal review's n04 and n12).
    X3c = fixture(np.random.default_rng(31), 3, nwin=3, nr=3, ntime=ntime)
    pc  = [h.write(f'a3c{c}.rsf', X3c[c], d1=df, keys={'fft1_n': ntime})
           for c in range(3)]
    dup = np.array([[0.0, 0.0], [0.0, 0.0], [100.0, 50.0]], dtype=np.float32)
    dp  = h.write('a3dup.rsf', dup)
    for sym in ('y', 'n'):
        o = h.out()
        r = h.run(pc + [f'out={o}', 'rotate=y', f'recs={dp}', f'sym={sym}'],
                  expect_fail=True)
        check(f'A3 two receivers at one point are refused, sym={sym}',
              r.returncode != 0 and b'receivers 0 and 1' in r.stderr and
              b'(0, 0)' in r.stderr and not (h.work / o).exists(),
              r.stderr.decode())
    dup[2] = dup[0]
    dp = h.write('a3dup2.rsf', dup)
    r  = h.run(pc + [f'out={h.out()}', 'rotate=y', f'recs={dp}'],
               expect_fail=True)
    check('A3 three receivers at one point are refused',
          r.returncode != 0 and b'receivers 0 and 1' in r.stderr,
          r.stderr.decode())
    ## a metre apart they are distinct, and the volume is the reference's.
    apart = np.array([[0.0, 0.0], [1.0, 0.0], [100.0, 50.0]],
                     dtype=np.float32)
    ap = h.write('a3apart.rsf', apart)
    for sym in ('y', 'n'):
        o = h.out()
        h.run(pc + [f'out={o}', 'rotate=y', f'recs={ap}', f'sym={sym}'])
        close(f'A3 distinct receivers a metre apart, sym={sym}', h.read(o),
              reference(X3c, recs=apart.T, rotate=True))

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

    ## ---- A9: the batches -------------------------------------------
    ## a budget too small for one master's rows cuts the masters into
    ## batches of one, each a pass over the input, and too small for
    ## the product places every trace in the file by seek; the answer
    ## is the one-batch answer, bit for bit, on every path that
    ## changes the placing: the shortcut's fill, lags, a subset, the
    ## curve.
    X3 = fixture(rng, 3, nwin=7, ntime=ntime)
    p3 = [h.write(f'b3{c}.rsf', X3[c], d1=df, keys={'fft1_n': ntime})
          for c in range(3)]
    X1 = fixture(rng, 1, nwin=7, ntime=ntime)
    p1 = [h.write('b1.rsf', X1[0], d1=df, keys={'fft1_n': ntime})]
    for paths, argv, tag in [
            (p1, [], 'one'),
            (p1, ['domain=time'], 'one time'),
            (p1, [f'masters={mp}'], 'one subset'),
            (p3, ['rotate=y', f'recs={rpath}'], 'three rotate sym'),
            (p3, ['rotate=y', f'recs={rpath}', 'domain=time'],
             'three rotate sym time'),
            (p3, ['rotate=y', f'recs={rpath}', 'sym=n'], 'three no sym'),
            (p3, ['rotate=y', f'recs={rpath}', 'decon=y', 'eps=1e-3'],
             'three decon'),
            (p3, ['rotate=y', f'recs={rpath}', 'norm=whiten', 'eps=1e-3'],
             'three whiten'),
            (p3, ['domain=time', 'rms=y', 'rmsout=b_rms1.rsf'],
             'three time rms')]:
        o1 = h.out()
        o2 = h.out()
        h.run(paths + [f'out={o1}'] + argv)
        r = h.run(paths + [f'out={o2}', 'mem=1e-7'] +
                  [a.replace('b_rms1', 'b_rms2') for a in argv])
        check(f'A9 batches said so: {tag}', b'batches' in r.stderr,
              r.stderr.decode())
        check(f'A9 batches equal one batch: {tag}',
              np.array_equal(h.read(o1), h.read(o2)))
        if 'rms=y' in argv:
            check('A9 batches sum the rms partials',
                  np.array_equal(h.read('b_rms1.rsf'), h.read('b_rms2.rsf')))
    ## a second pass needs a file; a product out of order needs a file.
    pk = open(h.work / 'b1.rsf', 'rb').read()
    r = subprocess.run([h.bin, '-', f'out={h.out()}', 'mem=1e-7',
                        'device=cpu'], input=pk, capture_output=True,
                       env=h.env, cwd=h.work)
    check('A9 a pipe cannot feed two batches',
          r.returncode != 0 and b'read twice' in r.stderr, r.stderr.decode())
    ## norm= takes a reference pass before the stack, a second read a
    ## pipe cannot give (the review of 2026-10-10, G21): refused in the
    ## tool's own words, not a seek error
    for norm in ('decon', 'whiten'):
        r = subprocess.run([h.bin, '-', f'out={h.out()}', f'norm={norm}',
                            'device=cpu'], input=pk, capture_output=True,
                           env=h.env, cwd=h.work)
        check(f'A9 a pipe cannot feed the reference pass of norm={norm}',
              r.returncode != 0 and b'read twice' in r.stderr and
              b'name the inputs as files' in r.stderr, r.stderr.decode())
    r = subprocess.run([h.bin, str(h.work / 'b1.rsf'), 'mem=1e-7',
                        'device=cpu'], capture_output=True, env=h.env,
                       cwd=h.work)
    check('A9 stdout cannot take the product out of order',
          r.returncode != 0 and b'name out= a file' in r.stderr,
          r.stderr.decode())

    ## ---- A10: whitening ------------------------------------------
    ## windows of known amplitude and phase, the amplitudes over
    ## three decades: the stack is the sum of the unit-magnitude
    ## cross-phases, whatever the amplitudes were, at a water level
    ## small against every amplitude product (spec sect. 3).
    nwin, nr = 6, 3
    amp = 10.0 ** rng.uniform(-1.5, 1.5, (nwin, nr, nfreq))
    phs = rng.uniform(-np.pi, np.pi, (nwin, nr, nfreq))
    Xc  = (amp * np.exp(1j * phs)).astype(np.complex64)
    ph  = np.angle(Xc.astype(np.complex128))
    p   = h.write('a10.rsf', Xc, d1=df, keys={'fft1_n': ntime})
    o   = h.out()
    h.run([p, f'out={o}', 'norm=whiten', 'eps=1e-12'])
    want = np.sum(np.exp(1j * (ph[:, :, None, :] - ph[:, None, :, :])),
                  axis=0)[None]
    close('A10 the stack is the sum of unit cross-phases', h.read(o), want)
    close('A10 and equals the numpy reference', h.read(o),
          reference([Xc], norm='whiten', eps=1e-12))
    ## a station 2^10 times louder (exact in float32) changes nothing.
    ## the water level is a fraction of the mean level, which the
    ## loud station raises by 2^20 / 3, so eps sits far below the
    ## quietest product's share of it; at the default it would bite,
    ## which is the water level working as defined.
    Xl = Xc.copy()
    Xl[:, 1, :] *= 1024.0
    p2 = h.write('a10loud.rsf', Xl, d1=df, keys={'fft1_n': ntime})
    o2 = h.out()
    h.run([p2, f'out={o2}', 'norm=whiten', 'eps=1e-20'])
    close('A10 amplitude is removed', h.read(o2), want)
    close('A10 and the loud run equals the numpy reference', h.read(o2),
          reference([Xl], norm='whiten', eps=1e-20))
    ## one window: unit magnitude at every frequency and pair.
    p1 = h.write('a10one.rsf', Xc[:1], d1=df, keys={'fft1_n': ntime})
    o1 = h.out()
    h.run([p1, f'out={o1}', 'norm=whiten', 'eps=1e-12'])
    close('A10 one window stacks to unit magnitude',
          np.abs(h.read(o1)), np.ones((1, nr, nr, nfreq)))

    ## the involution holds under whitening (the denominator is
    ## symmetric in the pair), so the shortcut runs and equals the
    ## brute force; the header says it ran.
    X3    = fixture(rng, 3, nwin=4, nr=4, ntime=ntime)
    paths = [h.write(f'a10r{c}.rsf', X3[c], d1=df,
                     keys={'fft1_n': ntime}) for c in range(3)]
    on  = h.out()
    oy  = h.out()
    h.run(paths + [f'out={on}', 'rotate=y', f'recs={rpath}',
                   'norm=whiten', 'eps=1e-3', 'sym=n'])
    h.run(paths + [f'out={oy}', 'rotate=y', f'recs={rpath}',
                   'norm=whiten', 'eps=1e-3', 'sym=y'])
    close('A10 sym=y equals the brute force under whitening',
          h.read(oy), h.read(on))
    hdr = h.rsf.RsfFile(h.work / oy).header
    check('A10 the shortcut ran under whitening',
          hdr.get('xcorr_sym') == '1' and hdr.get('xcorr_norm') == 'whiten'
          and hdr.get('xcorr_decon') == '0', str(hdr))
    close('A10 sym=n equals the numpy reference', h.read(on),
          reference(X3, recs=recs, rotate=True, norm='whiten', eps=1e-3))

    ## the RMS curve under whitening.
    X  = fixture(rng, 1, nwin=12, nr=3, ntime=ntime)
    p  = h.write('a10rms.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    o  = h.out()
    h.run([p, f'out={o}', 'norm=whiten', 'eps=1e-3', 'rms=y',
           'rmsout=a10rms_out.rsf'])
    close('A10 the RMS curve equals numpy', h.read('a10rms_out.rsf'),
          reference_rms(X, norm='whiten', eps=1e-3))

    ## the synonym: decon=y and norm=decon write the same volume.
    od = h.out()
    on = h.out()
    h.run([p, f'out={od}', 'decon=y', 'eps=1e-3'])
    h.run([p, f'out={on}', 'norm=decon', 'eps=1e-3'])
    check('A10 decon=y equals norm=decon bit for bit',
          np.array_equal(h.read(od), h.read(on)))
    r = h.run([p, f'out={h.out()}', 'decon=y', 'norm=whiten'],
              expect_fail=True)
    check('A10 decon=y beside norm=whiten is refused',
          r.returncode != 0 and b'norm=' in r.stderr, r.stderr.decode())
    r = h.run([p, f'out={h.out()}', 'norm=whitened'], expect_fail=True)
    check('A10 an unknown norm= is refused',
          r.returncode != 0 and b'none, decon, or whiten' in r.stderr,
          r.stderr.decode())
    ## the ruling of 2026-09-26 renamed norm=coherency, not aliased it:
    ## the old name is refused with the new one, before any output, and
    ## norm=prieto, reserved for the ensemble estimator, is not built.
    o = h.out()
    r = h.run([p, f'out={o}', 'norm=coherency'], expect_fail=True)
    check('A10 the old name is refused by name, giving norm=whiten',
          r.returncode != 0 and b'norm=coherency' in r.stderr and
          b'norm=whiten' in r.stderr and not (h.work / o).exists(),
          r.stderr.decode())
    o = h.out()
    r = h.run([p, f'out={o}', 'norm=prieto'], expect_fail=True)
    check('A10 norm=prieto is reserved, not built',
          r.returncode != 0 and not (h.work / o).exists(), r.stderr.decode())
    r = h.run([p, f'out={h.out()}', 'norm=whiten', 'eps=0'],
              expect_fail=True)
    check('A10 norm=whiten needs eps above zero',
          r.returncode != 0 and b'eps' in r.stderr, r.stderr.decode())

    ## ---- A11: zero power -----------------------------------------
    a11_zero_power(h, rng, df, ntime)

    ## ---- A12: input that is not finite ---------------------------
    a12_nonfinite(h, rng, df, ntime, rpath, recs)

    ## ---- a failed run leaves no output ----------------------------
    discards(h, rng, df, ntime)

    ## ---- refusals and the device story ----------------------------
    p = h.write('ref.rsf', X[0], d1=df)
    r = h.run([p, f'out={h.out()}', 'rotate=y'], expect_fail=True)
    check('rotate without three components is refused',
          r.returncode != 0 and b'three-component' in r.stderr,
          r.stderr.decode())
    r = h.run([p, f'out={h.out()}', 'rms=y'], expect_fail=True)
    check('rms without rmsout is refused',
          r.returncode != 0 and b'rmsout' in r.stderr)
    o = h.out()
    r = subprocess.run([h.bin, '-', f'out={o}', 'device=cpu'],
                       input=overflowing(p), capture_output=True,
                       env=h.env, cwd=h.work)
    check('a pipe declaring more elements than int64 counts is refused',
          r.returncode != 0 and b'int64' in r.stderr and
          not (h.work / o).exists(), r.stderr.decode())
    ## the device story, as this build and this machine allow. a
    ## cuda build sees no card when CUDA_VISIBLE_DEVICES is empty,
    ## which is also how the pool's leases reach the tool.
    if not h.cuda_built:
        r = h.run([p, f'out={h.out()}', 'device=cuda'], expect_fail=True)
        check('device=cuda refuses on a cpu-only build',
              r.returncode != 0 and b'not a cuda build' in r.stderr)
        r = h.run([p, f'out={h.out(tag="dev")}', 'device=auto'])
        check('device=auto says it fell back, once',
              r.stderr.decode().count('device=cpu (not a cuda build)') == 1,
              r.stderr.decode())
    else:
        nocard = dict(h.env, CUDA_VISIBLE_DEVICES='')
        r = h.run([p, f'out={h.out()}', 'device=cuda'], expect_fail=True,
                  env=nocard)
        check('device=cuda refuses with no card visible',
              r.returncode != 0 and b'no cuda device found' in r.stderr,
              r.stderr.decode())
        r = h.run([p, f'out={h.out(tag="dev")}', 'device=auto'], env=nocard)
        check('device=auto says it fell back, once',
              r.stderr.decode().count('device=cpu (no cuda device found)') == 1,
              r.stderr.decode())
        if h.ncard:
            r = h.run([p, f'out={h.out(tag="devc")}', 'device=auto'])
            check('device=auto takes the card silently',
                  b'device=' not in r.stderr, r.stderr.decode())
        elif 'kernel image' in h.why:
            no_image(h, p)
    r = h.run([p, f'out={h.out(tag="devq")}', 'device=cpu'])
    check('device=cpu is silent', b'device=' not in r.stderr,
          r.stderr.decode())

    ## ---- A7: cpu/gpu agreement ------------------------------------
    if not h.ncard:
        skip('A7', h.why)
    else:
        agreement(h, rng, ntime, df, rpath)

    print(f'xcorr anchors: {checks} checks, {len(fails)} failed'
          + (f', skipped {" ".join(skips)}' if skips else ''))
    return 1 if fails else 0


def no_image(h, p):
    '''a card is visible but this build holds no kernel image it runs
    (gabbro-ca/gabbro#177, a build for newer cards alone): device=cuda
    refuses before any output exists, saying why, and device=auto takes
    the cpu with one notice naming the cause and writes what device=cpu
    writes.'''
    def gone(name):
        return not (h.work / name).exists() and \
               not list((h.work / 'datapath').rglob(name + '@'))

    o = h.out()
    r = h.run([p, f'out={o}', 'device=cuda'], expect_fail=True)
    check('device=cuda refuses a card the build has no kernel image for, '
          'before any output',
          r.returncode != 0 and b'device=cuda but' in r.stderr and
          b'kernel image' in r.stderr and gone(o), r.stderr.decode())
    oa, oc = h.out(tag='img_auto'), h.out(tag='img_cpu')
    r = h.run([p, f'out={oa}', 'device=auto'], expect_fail=True)
    h.run([p, f'out={oc}', 'device=cpu'])
    err = r.stderr.decode()
    check('device=auto takes the cpu on a card the build has no kernel '
          'image for, and says so once',
          r.returncode == 0 and err.count('device=cpu (') == 1 and
          'kernel image' in err, err)
    if r.returncode == 0:
        check('device=auto on that card writes what device=cpu writes',
              np.array_equal(h.read(oa), h.read(oc)))


def a11_zero_power(h, rng, df, ntime):
    '''A11: a bin whose normalizing denominator vanishes, no power in
    the window and none in the reference, adds nothing to the stack
    (spec sect. 3, the zero-power rule, as ellipticity writes zero
    where its own denominator vanishes). the masters dead in the only
    window; the masters dead in one window of four and empty at one
    bin in all of them; E1's synthetic, whose DC and Nyquist bins are
    empty: each under both estimators and in both domains, exit 0, no
    NaN anywhere, the values the rule states. then A7's subnormal cell
    on the host.'''
    def cell(tag, paths, argv, want, zero=None, rms=None):
        o = h.out()
        r = h.run(paths + [f'out={o}'] + argv, expect_fail=True)
        check(f'A11 {tag} exits 0', r.returncode == 0, r.stderr.decode())
        if r.returncode != 0:
            return
        got = h.read(o)
        check(f'A11 {tag} writes no NaN', np.all(np.isfinite(got)),
              f'{np.count_nonzero(~np.isfinite(got))} non-finite')
        if np.all(np.isfinite(got)):
            close(f'A11 {tag} is the rule', got, want)
        if zero is not None:
            check(f'A11 {tag} the empty bins are zero',
                  np.all(got[..., zero] == 0),
                  f'{np.count_nonzero(got[..., zero])} nonzero')
        if rms is not None:
            curve = h.read(rms[0])
            check(f'A11 {tag} the RMS curve is finite',
                  np.all(np.isfinite(curve)), f'{curve}')
            if np.all(np.isfinite(curve)):
                close(f'A11 {tag} the RMS curve is the rule', curve, rms[1])
        return got

    ## the masters dead in the only window: the reference power is zero
    ## at every bin, so every window's denominator vanishes everywhere.
    X    = fixture(rng, 1, nwin=1, ntime=ntime)
    X[0][:, [0, 2], :] = 0.0
    p    = [h.write('a11one.rsf', X[0], d1=df, keys={'fft1_n': ntime})]
    mp   = h.write('a11m.rsf', np.array([0, 2], dtype=np.int32))
    lmax = (ntime - 1) // 2
    for norm in ('decon', 'whiten'):
        want = reference(X, masters=[0, 2], norm=norm)
        check(f'A11 dead masters {norm}: the rule gives zero',
              np.all(want == 0))
        cell(f'dead masters {norm}', p, [f'masters={mp}', f'norm={norm}'],
             want)
        cell(f'dead masters {norm} time', p,
             [f'masters={mp}', f'norm={norm}', 'domain=time'],
             reference_time(want, ntime, lmax))

    ## the masters dead in window 1 of 4 and empty at bin 2 in every
    ## window: the reference power vanishes at bin 2 alone.
    X = fixture(rng, 1, nwin=4, ntime=ntime)
    X[0][1, [0, 2], :] = 0.0
    X[0][:, [0, 2], 2] = 0.0
    p = [h.write('a11mask.rsf', X[0], d1=df, keys={'fft1_n': ntime})]
    for norm in ('decon', 'whiten'):
        want = reference(X, masters=[0, 2], norm=norm)
        cell(f'masked bin {norm}', p, [f'masters={mp}', f'norm={norm}'],
             want, zero=2)
        cell(f'masked bin {norm} time', p,
             [f'masters={mp}', f'norm={norm}', 'domain=time'],
             reference_time(want, ntime, lmax))
        cell(f'masked bin {norm} rms', p,
             [f'masters={mp}', f'norm={norm}', 'rms=y',
              f'rmsout=a11rms{norm}.rsf'], want, zero=2,
             rms=(f'a11rms{norm}.rsf',
                  reference_rms(X, masters=[0, 2], norm=norm)))

    ## E1's synthetic (tests/test_ellipticity.py), its empty DC and
    ## Nyquist bins zeroed as a bin the input never filled, through
    ## rotate=y.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_ellipticity import line_of, synthetic
    nt1, nwin = 64, 12
    nf1   = nt1 // 2 + 1
    psi   = np.deg2rad(30.0)
    xs    = [0.0, 40.0, 95.0, 150.0]                    # [m]
    fr    = np.arange(nf1) / nf1
    eta   = (0.4 + 1.2 * fr)[None, :] * (1.0 + 0.1 * np.arange(4))[:, None]
    amp   = rng.uniform(0.5, 1.5, (nwin, nf1))
    Xe, _ = synthetic(rng, psi, xs, eta, amp, nwin, nt1, vel=7.0)
    recs  = line_of(xs, psi)
    rp    = h.write('a11recs.rsf', recs)
    pe    = [h.write(f'a11e{c}.rsf', Xe[i], d1=1.0 / nt1,
                     keys={'fft1_n': nt1}) for i, c in enumerate('NEZ')]
    for norm in ('decon', 'whiten'):
        want = reference(list(Xe), recs=recs.T, rotate=True, norm=norm)
        argv = ['rotate=y', f'recs={rp}', f'norm={norm}']
        cell(f'E1 synthetic {norm}', pe, argv, want, zero=[0, nf1 - 1])
        cell(f'E1 synthetic {norm} time', pe, argv + ['domain=time'],
             reference_time(want, nt1, (nt1 - 1) // 2))

    ## the same cell with its water level subnormal in float32 (A7 holds
    ## the device to it): positive in double, so the host divides and
    ## adds zero for the empty station; the premise is checked first, so
    ## the cell cannot go trivial unseen.
    X, p, k, eps = subnormal_cell(h, df, ntime)
    f32  = np.float32
    pref = f32(np.mean(np.abs(X[0][:, :, k].astype(np.complex128)) ** 2))
    with np.errstate(over='ignore', under='ignore'):
        wls = [f32(eps) * pref, f32(eps) * np.sqrt(pref * pref)]
        ok  = all(0 < wl < np.finfo(f32).tiny and np.isinf(f32(1) / wl)
                  for wl in wls)
    check('A11 subnormal: the water level is subnormal in float32 and its '
          'reciprocal overflows', ok, f'{wls}')
    for norm in ('decon', 'whiten'):
        want = reference(X, norm=norm, eps=eps)
        check(f'A11 subnormal {norm}: the rule gives the empty station zero',
              dead_adds_nothing(want, k))
        got = cell(f'subnormal {norm}', [p], [f'norm={norm}', f'eps={eps}'],
                   want)
        if got is not None:
            check(f'A11 subnormal {norm}: the empty station adds nothing',
                  dead_adds_nothing(got, k))
        cell(f'subnormal {norm} time', [p],
             [f'norm={norm}', f'eps={eps}', 'domain=time'],
             reference_time(want, ntime, (ntime - 1) // 2))


def a12_nonfinite(h, rng, df, ntime, rpath, recs):
    '''A12: a station whose spectra hold a sample that is not finite in
    a window is left out of that window, every component, and of the
    reference power, and stderr counts it (spec sect. 3, input that is
    not finite; gabbro-ca/gabbro-passive#25). one nan and one inf, in
    two windows of two stations: exit 0, no NaN, the reference with
    those station windows zeroed and left out of the mean power, in
    both domains and with the RMS curve; under norm=none the pairs
    without those stations equal the clean run bit for bit.'''
    nwin, nr = 5, 4
    lmax     = (ntime - 1) // 2
    said     = b'2 station window(s) held a sample that is not finite'

    def spoil(X):
        '''the nan and the inf, the live mask, and the spectra zeroed
        where the mask is False.'''
        Y = [x.copy() for x in X]
        Y[0][1, 2, 3]  = np.nan
        Y[-1][3, 0, 1] = np.inf
        live = np.ones((nwin, nr), bool)
        live[1, 2] = live[3, 0] = False
        Z = [np.where(live[:, :, None], y, 0).astype(np.complex64)
             for y in Y]
        return Y, Z, live

    def cell(tag, paths, argv, want, rms=None):
        o = h.out()
        r = h.run(paths + [f'out={o}'] + argv, expect_fail=True)
        check(f'A12 {tag} exits 0', r.returncode == 0, r.stderr.decode())
        if r.returncode != 0:
            return None
        check(f'A12 {tag} stderr counts the station windows',
              said in r.stderr, r.stderr.decode())
        got = h.read(o)
        check(f'A12 {tag} writes no NaN', np.all(np.isfinite(got)),
              f'{np.count_nonzero(~np.isfinite(got))} non-finite')
        if np.all(np.isfinite(got)):
            close(f'A12 {tag} is the reference', got, want)
        if rms is not None:
            curve = h.read(rms[0])
            check(f'A12 {tag} the RMS curve is finite',
                  np.all(np.isfinite(curve)), f'{curve}')
            if np.all(np.isfinite(curve)):
                close(f'A12 {tag} the RMS curve is the reference', curve,
                      rms[1])
        return got

    for ncomp in (1, 3):
        X       = fixture(rng, ncomp, nwin=nwin, nr=nr, ntime=ntime)
        Y, Z, live = spoil(X)
        pc      = [h.write(f'a12c{ncomp}{c}.rsf', X[c], d1=df,
                           keys={'fft1_n': ntime}) for c in range(ncomp)]
        pb      = [h.write(f'a12b{ncomp}{c}.rsf', Y[c], d1=df,
                           keys={'fft1_n': ntime}) for c in range(ncomp)]
        grid    = [dict()]
        if ncomp == 3:
            grid += [dict(rotate=True)]
        for g in grid:
            rot  = ['rotate=y', f'recs={rpath}'] if g else []
            name = f'{ncomp}c' + (' rotate' if g else '')
            for norm in ('none', 'decon', 'whiten'):
                kw   = dict(norm=norm, live=live, rotate=bool(g),
                            recs=recs if g else None)
                want = reference(Z, **kw)
                argv = rot + [f'norm={norm}']
                got  = cell(f'{name} {norm}', pb, argv, want)
                cell(f'{name} {norm} time', pb, argv + ['domain=time'],
                     reference_time(want, ntime, lmax))
                if norm == 'none' and got is not None:
                    o = h.out()
                    h.run(pc + [f'out={o}'] + argv)
                    clean = h.read(o)
                    keep  = [k for k in range(nr) if k not in (0, 2)]
                    check(f'A12 {name} none: the pairs without the bad '
                          'stations equal the clean run bit for bit',
                          np.array_equal(got[:, keep][:, :, keep],
                                         clean[:, keep][:, :, keep]))
            if ncomp == 1 and not g:
                for norm in ('decon', 'whiten'):
                    cell(f'{name} {norm} rms', pb,
                         [f'norm={norm}', 'rms=y',
                          f'rmsout=a12rms{norm}.rsf'],
                         reference(Z, norm=norm, live=live),
                         rms=(f'a12rms{norm}.rsf',
                              reference_rms(Z, norm=norm, live=live)))

    ## the bad stations not masters: the reference power is untouched,
    ## and their pairs are left out all the same.
    X       = fixture(rng, 1, nwin=nwin, nr=nr, ntime=ntime)
    Y, Z, live = spoil(X)
    pb      = [h.write('a12nm.rsf', Y[0], d1=df, keys={'fft1_n': ntime})]
    mp      = h.write('a12m.rsf', np.array([1, 3], dtype=np.int32))
    for norm in ('none', 'decon', 'whiten'):
        cell(f'not masters {norm}', pb, [f'masters={mp}', f'norm={norm}'],
             reference(Z, masters=[1, 3], norm=norm, live=live))


def discards(h, rng, df, ntime):
    '''a run that fails after its output exists leaves none behind
    (gabbro-ca/gabbro#175): rmsout= cannot be created once the stack is
    written, with the product held in memory and with it placed in the
    output by seek, and a piped input ends before the stack does.
    neither the header nor its binary under GB_DATAPATH is left; a run
    that succeeds still writes the stack and the curve.'''
    def gone(name):
        return not (h.work / name).exists() and \
               not list((h.work / 'datapath').rglob(name + '@'))

    X   = fixture(rng, 1, nwin=6, nr=3, ntime=ntime)
    p   = h.write('dis.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    bad = str(h.work / 'absent' / 'rms.rsf')
    for argv, tag in (([], 'held in memory'),
                      (['mem=1e-7'], 'placed by seek')):
        o = h.out()
        r = h.run([p, f'out={o}', 'rms=y', f'rmsout={bad}'] + argv,
                  expect_fail=True)
        check(f'a failed rmsout= leaves no output, the product {tag}',
              r.returncode != 0 and b'absent' in r.stderr and
              (b'batches' in r.stderr) == bool(argv) and gone(o),
              f'rc {r.returncode}: {r.stderr.decode()}')
    pk = open(p, 'rb').read()
    o  = h.out()
    r  = subprocess.run([h.bin, '-', f'out={o}', 'device=cpu'],
                        input=pk[:-16], capture_output=True, env=h.env,
                        cwd=h.work)
    check('an input that ends early leaves no output',
          r.returncode != 0 and b'ended early' in r.stderr and gone(o),
          f'rc {r.returncode}: {r.stderr.decode()}')
    o = h.out()
    h.run([p, f'out={o}', 'rms=y', 'rmsout=dis_rms.rsf'])
    close('a run that succeeds still writes the stack', h.read(o),
          reference(X))
    close('a run that succeeds still writes the curve',
          h.read('dis_rms.rsf'), reference_rms(X))


def agreement(h, rng, ntime, df, rpath):
    '''A7: the cuda backend against the cpu backend over A1's grid,
    domain=time on every cell, the decon case named, masters=, the
    zero-power cell and its float32 subnormal twin, a weak input of
    amplitude 1e-12 (gabbro-ca/gabbro#178), and the RMS curve, then
    ngpu=1 against ngpu=2 (spec sect. 6). the
    window counts straddle the backend's batch so the double buffer
    turns over.'''
    def both(argv, tag, extra=()):
        oc = h.out(tag=f'{tag}cpu')
        og = h.out(tag=f'{tag}gpu')
        h.run(argv + [f'out={oc}', 'device=cpu'] + list(extra))
        h.run(argv + [f'out={og}', 'device=cuda'] + list(extra))
        return h.read(og), h.read(oc)

    n = 0
    for ncomp in (1, 3, 4):
        nwin  = 40 if ncomp == 3 else 5
        X     = fixture(rng, ncomp, nwin=nwin, ntime=ntime)
        paths = [h.write(f'a7c{ncomp}{c}.rsf', X[c], d1=df,
                         keys={'fft1_n': ntime}) for c in range(ncomp)]
        grid  = [dict(), dict(decon=True), dict(sym=False),
                 dict(norm='whiten')]
        if ncomp >= 3:
            grid += [dict(rotate=True), dict(rotate=True, decon=True),
                     dict(rotate=True, dtheta=15.0),
                     dict(rotate=True, norm='whiten')]
        for g in grid:
            argv = list(paths)
            if g.get('rotate'):
                argv += ['rotate=y', f'recs={rpath}']
            if g.get('dtheta'):
                argv += [f'dtheta={g["dtheta"]}']
            if g.get('decon'):
                argv += ['decon=y', 'eps=1e-3']
            if g.get('norm'):
                argv += [f'norm={g["norm"]}', 'eps=1e-3']
            if g.get('sym') is False:
                argv += ['sym=n']
            n += 1
            name = f'A7 ncomp={ncomp} nwin={nwin} {g or "plain"}'
            agree(name, *both(argv, f'a7{n}'))
            agree(name + ' time', *both(argv, f'a7t{n}', ['domain=time']))

    ## A1's odd transform length on the device. both backends share the
    ## lag axis, so agreement alone cannot see a short one: count it.
    Xo   = fixture(rng, 1, ntime=9)
    p    = h.write('a7o.rsf', Xo[0], d1=df, keys={'fft1_n': 9})
    g, c = both([p, 'domain=time'], 'a7o')
    check('A7 time odd fft1_n keeps all nine lags', g.shape[-1] == 9,
          f'shape {g.shape}')
    if g.shape[-1] == 9:
        agree('A7 time odd fft1_n', g, c)

    ## the decon case, named: no shortcut, every pair on the device.
    X  = fixture(rng, 1, nwin=20, ntime=ntime)
    p  = h.write('a7d.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    agree('A7 decon-on', *both([p, 'decon=y', 'eps=1e-3'], 'a7d'))

    ## a masters= subset lands on the right slots.
    ms = h.write('a7m.rsf', np.array([2, 0], dtype=np.int32))
    agree('A7 masters subset', *both([p, f'masters={ms}'], 'a7m'))

    ## A11's masked bin on the device: the same zero-power rule.
    Xz = fixture(rng, 1, nwin=20, ntime=ntime)
    Xz[0][:, [0, 2], 2] = 0.0
    pz = h.write('a7z.rsf', Xz[0], d1=df, keys={'fft1_n': ntime})
    mz = h.write('a7zm.rsf', np.array([0, 2], dtype=np.int32))
    for norm in ('decon', 'whiten'):
        g, c = both([pz, f'masters={mz}', f'norm={norm}'], f'a7z{norm}')
        check(f'A7 zero power {norm}: the device writes no NaN',
              np.all(np.isfinite(g)) and np.all(g[..., 2] == 0))
        if np.all(np.isfinite(g)):
            agree(f'A7 zero power {norm}', g, c)

    ## the same cell with the water level subnormal in float32 (the
    ## ruling of 2026-09-26): where the host divides a zero by a
    ## positive double, the device must add nothing too, not 0 times the
    ## overflowed reciprocal of its float32 denominator.
    X, p, k, eps = subnormal_cell(h, df, ntime)
    for norm in ('decon', 'whiten'):
        argv = [p, f'norm={norm}', f'eps={eps}']
        g, c = both(argv, f'a7s{norm}')
        check(f'A7 subnormal {norm}: the device writes no NaN',
              np.all(np.isfinite(g)),
              f'{np.count_nonzero(~np.isfinite(g))} non-finite')
        check(f'A7 subnormal {norm}: the empty station adds nothing, on '
              'the device as on the host',
              dead_adds_nothing(g, k) and dead_adds_nothing(c, k))
        if np.all(np.isfinite(g)):
            agree(f'A7 subnormal {norm}', g, c)
        g, c = both(argv + ['domain=time'], f'a7st{norm}')
        check(f'A7 subnormal {norm} time: the device writes no NaN',
              np.all(np.isfinite(g)),
              f'{np.count_nonzero(~np.isfinite(g))} non-finite')
        if np.all(np.isfinite(g)):
            agree(f'A7 subnormal {norm} time', g, c)

    ## a weak input (gabbro-ca/gabbro#178): spectra of amplitude 1e-12,
    ## the scale of displacement in metres, so the mean master power P
    ## is about 1e-24 and P_i P_j about 1e-48, below float32's least
    ## subnormal, where the host forms eps sqrt(P_i P_j) in double. the
    ## premises first: that product vanishes in float32, and at eps=0.1
    ## the water level moves the whitened stack far past the gate's
    ## tolerance, so a device that loses it fails. decon's water level,
    ## eps P, stays in float32's range here, and its cells are the
    ## control: they pass with or without the fix.
    Xw = [x * np.float32(1e-12) for x in
          fixture(np.random.default_rng(178), 3, nwin=20, ntime=ntime)]
    pw = [h.write(f'a7w{c}.rsf', Xw[c], d1=df, keys={'fft1_n': ntime})
          for c in range(3)]
    P  = [np.float32(np.mean(np.abs(x.astype(np.complex128)) ** 2,
                             axis=(0, 1))) for x in Xw]
    with np.errstate(under='ignore'):
        lost = all(np.all(P[i] * P[j] == 0) for i in range(3) for j in range(3))
    check('A7 weak: the product of two reference powers vanishes in float32',
          lost, f'{[float(p.max()) for p in P]}')
    held  = reference(Xw, norm='whiten', eps=0.1)
    moved = np.max(np.abs(held - reference(Xw, norm='whiten', eps=1e-30))) \
        / np.max(np.abs(held))
    check('A7 weak: the water level moves the whitened stack past the gate',
          moved > 100 * AGREE, f'{moved:g}')
    for argv, tag in (([], ''), (['rotate=y', f'recs={rpath}'], ' rotated')):
        for norm in ('whiten', 'decon'):
            for extra in ([], ['domain=time']):
                name = f'A7 weak 1e-12 {norm}{tag}{" time" if extra else ""}'
                g, c = both(pw + [f'norm={norm}', 'eps=0.1'] + argv,
                            f'a7w{norm}{len(argv)}{len(extra)}', extra)
                agree(name, g, c)

    ## the RMS curve, reduced per device and summed on the host.
    X  = fixture(rng, 1, nwin=48, nr=3, ntime=ntime)
    p  = h.write('a7r.rsf', X[0], d1=df, keys={'fft1_n': ntime})
    h.run([p, 'out=a7r_cpu.rsf', 'rms=y', 'rmsout=a7rms_cpu.rsf',
           'device=cpu'])
    h.run([p, 'out=a7r_gpu.rsf', 'rms=y', 'rmsout=a7rms_gpu.rsf',
           'device=cuda'])
    agree('A7 rms curve', h.read('a7rms_gpu.rsf'), h.read('a7rms_cpu.rsf'))
    agree('A7 rms stack', h.read('a7r_gpu.rsf'), h.read('a7r_cpu.rsf'))

    ## the curve's reduction runs in a fixed order (the review of
    ## 2026-10-10, G8): two runs on one card give the same bytes.
    h.run([p, 'out=a7r_gpu2.rsf', 'rms=y', 'rmsout=a7rms_gpu2.rsf',
           'device=cuda', 'ngpu=1'])
    h.run([p, 'out=a7r_gpu3.rsf', 'rms=y', 'rmsout=a7rms_gpu3.rsf',
           'device=cuda', 'ngpu=1'])
    check('A7 rms curve is bit for bit across two runs on one card',
          np.array_equal(h.read('a7rms_gpu2.rsf'), h.read('a7rms_gpu3.rsf')))
    check('A7 rms stack is bit for bit across two runs on one card',
          np.array_equal(h.read('a7r_gpu2.rsf'), h.read('a7r_gpu3.rsf')))

    ## the master batches on the card (the review of 2026-10-10, G3):
    ## GB_XCORR_CUDA_CAP=2 caps what a device holds, so nr=5 masters
    ## run as three batches (2, 2, 1) on one card and as two batches
    ## (4, 1) on two, the tail batch with fewer masters than cards and
    ## so one card idle. the per-element arithmetic is the same on
    ## every path, so the capped card equals the uncapped card bit for
    ## bit; the rms partials sum in another order, so the curve is
    ## held to the suite's rtol.
    capenv = dict(h.env, GB_XCORR_CUDA_CAP='2')
    X5     = fixture(rng, 1, nwin=20, nr=5, ntime=ntime)
    p5     = h.write('a7cap.rsf', X5[0], d1=df, keys={'fft1_n': ntime})
    for n in range(1, min(h.ncard, 2) + 1):
        for i, g in enumerate(([], ['decon=y', 'eps=1e-3'], ['sym=n'],
                               ['rms=y'])):
            name = f'A7 cap=2 ngpu={n} {" ".join(g) or "plain"}'
            outs = {t: h.out(tag=f'a7cap{n}{i}{t}') for t in ('cpu', 'gpu', 'unc')}
            rmso = lambda t: [f'rmsout=a7caprms_{t}.rsf'] if 'rms=y' in g else []
            h.run([p5, f'out={outs["cpu"]}', 'device=cpu'] + g + rmso('cpu'))
            r = h.run([p5, f'out={outs["gpu"]}', 'device=cuda', f'ngpu={n}']
                      + g + rmso('gpu'), env=capenv)
            h.run([p5, f'out={outs["unc"]}', 'device=cuda', f'ngpu={n}']
                  + g + rmso('unc'))
            want = f'5 masters in {3 if n == 1 else 2} batches'.encode()
            check(name + ': the cap made the batches', want in r.stderr,
                  r.stderr.decode())
            agree(name, h.read(outs['gpu']), h.read(outs['cpu']))
            check(name + ' equals the uncapped card bit for bit',
                  np.array_equal(h.read(outs['gpu']), h.read(outs['unc'])))
            if 'rms=y' in g:
                agree(name + ' rms curve', h.read('a7caprms_gpu.rsf'),
                      h.read('a7caprms_cpu.rsf'))
                close(name + ' rms curve equals the uncapped card',
                      h.read('a7caprms_gpu.rsf'), h.read('a7caprms_unc.rsf'))

    ## ngpu=1 against ngpu=2: the same arithmetic, another partition.
    if h.ncard < 2:
        skip('A7 ngpu', 'fewer than two cuda devices visible')
        return
    X3    = fixture(rng, 3, nwin=40, nr=5, ntime=ntime)
    paths = [h.write(f'a7g{c}.rsf', X3[c], d1=df,
                     keys={'fft1_n': ntime}) for c in range(3)]
    recs5 = np.array([[0.0, 30.0, 55.0, 10.0, 70.0],
                      [0.0, 40.0,  5.0, 90.0, 20.0]], dtype=np.float32)
    r5    = h.write('recs5.rsf', recs5.T.copy())
    for g in ([], ['rotate=y', f'recs={r5}'], ['decon=y'], ['sym=n'],
              ['norm=whiten'], ['rms=y', 'rmsout=a7g_rms1.rsf']):
        o1 = h.out(tag='a7g1')
        o2 = h.out(tag='a7g2')
        g2 = [a.replace('rms1', 'rms2') for a in g]
        h.run(paths + [f'out={o1}', 'device=cuda', 'ngpu=1'] + g)
        h.run(paths + [f'out={o2}', 'device=cuda', 'ngpu=2'] + g2)
        close(f'A7 ngpu=1 equals ngpu=2 {" ".join(g) or "plain"}',
              h.read(o2), h.read(o1))
        if g and g[0] == 'rms=y':
            close('A7 ngpu=1 equals ngpu=2 rms curve',
                  h.read('a7g_rms2.rsf'), h.read('a7g_rms1.rsf'))


if __name__ == '__main__':
    sys.exit(main())
