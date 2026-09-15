#!/usr/bin/env python3
# the xcorr roofline baseline: docs/specs/xcorr-v1.md sect. 6.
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
the xcorr roofline baseline (spec sect. 6, ADR 0015): Nsight Compute
over the stack kernel at three shapes, pair-poor (many frequencies,
few stations), pair-rich (a few hundred stations), and
window-streaming (input larger than device memory), on one device.

the fixtures are the core's own tools (spike, noise, fft1) into a
work directory, generated once and kept; the kernel is profiled at a
few launches past the first, with ncu's replay. the roofline
fraction is derived from measured counters alone: flop from the
fma, fadd, and fmul thread-instruction counts, bytes from dram
traffic, peaks from ncu's own peak-sustained percentages and the
device's sm count and clock. the raw ncu csv and the table land in
--out for the record.

    make core-tools           # spike, noise, fft1 linked into build/
    benchmarks/xcorr_roofline.py --build build-cuda --tools build \\
        --work /scratch/x --out docs/roofline --tag v100
    benchmarks/xcorr_roofline.py ... --tag rtx4000 \\
        --shapes pair-poor,pair-rich,streaming-small     # an 8 GB card
'''
import argparse
import csv
import io
import os
import subprocess
import sys
import time
from pathlib import Path

## the three shapes of the spec. streaming is sized for a 32 GB card
## (39 GB of input across three components, a 12 GB host accumulator);
## streaming-small is the same shape for an 8 GB card and a desktop's
## ram (10 GB of input, a 3 GB host accumulator). the default set
## runs the large one; pass --shapes to pick.
SHAPES = {
    'pair-poor':       dict(ncomp=1, ntime=131072, nr=8,   nwin=64),
    'pair-rich':       dict(ncomp=1, ntime=1024,   nr=400, nwin=64),
    'streaming':       dict(ncomp=3, ntime=4096,   nr=200, nwin=4000),
    'streaming-small': dict(ncomp=3, ntime=4096,   nr=100, nwin=2000),
}
DEFAULT_SHAPES = ['pair-poor', 'pair-rich', 'streaming']

METRICS = [
    'gpu__time_duration.sum',
    'dram__bytes.sum',
    'dram__bytes.sum.per_second',
    'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'lts__t_bytes.sum',
    'gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed',
    'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'sm__cycles_elapsed.avg.per_second',
    'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum',
    'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum',
    'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum',
    'device__attribute_multiprocessor_count',
]

FLOP_PER_SM_CYCLE = 128         # fp32: 64 fma lanes, two flop each
BATCH_WINDOWS     = 16          # the backend's, tools/xcorr/xcorr_cuda.cu


def data_bytes(paths):
    '''the binaries the headers point at, not the header stubs.'''
    total = 0
    for path in paths:
        for line in Path(path).read_text(errors='replace').splitlines():
            if line.startswith('in='):
                total += os.path.getsize(line.split('"')[1])
    return total


def sh(cmd, env, cwd, **kw):
    '''runs and returns; on failure raises with both streams, since
    ncu writes its own errors to stdout.'''
    p = subprocess.run(cmd, shell=isinstance(cmd, str), env=env, cwd=cwd,
                       capture_output=True, **kw)
    if p.returncode != 0:
        raise RuntimeError(f'{cmd}\n--- stdout:\n{p.stdout.decode()}'
                           f'\n--- stderr:\n{p.stderr.decode()}')
    return p


def generate(tools, work, env, name, s):
    '''one complex cube per component, kept between runs.'''
    paths = []
    for c in range(s['ncomp']):
        path = work / f'{name}_{c}.rsf'
        paths.append(str(path))
        if path.exists():
            continue
        t0 = time.time()
        try:
            sh(f'{tools}/gbspike n1={s["ntime"]} d1=0.004 n2={s["nr"]} '
               f'n3={s["nwin"]} | {tools}/gbnoise rep=y seed={c + 1} | '
               f'{tools}/gbfft1 > {path}', env, work)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        print(f'  generated {path.name} in {time.time() - t0:.0f} s')
    return paths


def unit_scale(unit):
    '''ncu's unit strings to si; the raw page prints bare units.'''
    base = {'second': 1.0, 's': 1.0, 'byte': 1.0, 'byte/second': 1.0,
            'byte/s': 1.0, 'hz': 1.0, 'cycle/second': 1.0, 'inst': 1.0,
            '%': 1.0, '': 1.0}
    if unit in base:
        return base[unit]
    pre = {'n': 1e-9, 'u': 1e-6, 'm': 1e-3, 'K': 1e3, 'M': 1e6, 'G': 1e9,
           'T': 1e12}
    if unit[:1] in pre and unit[1:] in base:
        return pre[unit[:1]] * base[unit[1:]]
    return None


def profile(build, work, env, paths, ncu_extra, launches):
    '''ncu over the stack kernel; returns the per-launch metric rows
    and the raw csv text.'''
    cmd = ['ncu', '--csv', '--page', 'raw', '-k', 'regex:stack_kernel',
           '--launch-skip', '1', '--launch-count', str(launches),
           '--metrics', ','.join(METRICS)] + ncu_extra + \
          [f'{build}/gbxcorr'] + paths + ['out=roof_out.rsf',
                                          'device=cuda', 'ngpu=1']
    p   = sh(cmd, env, work)
    txt = p.stdout.decode()
    ## ncu prints banners before the table; the table starts at "ID".
    body = txt[txt.index('"ID"'):]
    rows = list(csv.reader(io.StringIO(body)))
    head, units, data = rows[0], rows[1], rows[2:]
    out = []
    for r in data:
        d = {}
        for k, u, v in zip(head, units, r):
            if k in METRICS:
                scale = unit_scale(u)
                if scale is None:
                    raise RuntimeError(f'unknown unit {u!r} for {k}')
                d[k] = float(v.replace(',', '')) * scale
        out.append(d)
    return out, txt


def derive(rows):
    '''sum over the profiled launches, then the roofline arithmetic.'''
    t     = sum(r['gpu__time_duration.sum'] for r in rows)
    byt   = sum(r['dram__bytes.sum'] for r in rows)
    l2    = sum(r['lts__t_bytes.sum'] for r in rows)
    flop  = sum(2 * r['smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']
                + r['smsp__sass_thread_inst_executed_op_fadd_pred_on.sum']
                + r['smsp__sass_thread_inst_executed_op_fmul_pred_on.sum']
                for r in rows)
    n     = len(rows)
    dram_pct = sum(r['dram__throughput.avg.pct_of_peak_sustained_elapsed']
                   for r in rows) / n
    mem_pct  = sum(r['gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed']
                   for r in rows) / n
    sm_pct   = sum(r['sm__throughput.avg.pct_of_peak_sustained_elapsed']
                   for r in rows) / n
    clock    = sum(r['sm__cycles_elapsed.avg.per_second'] for r in rows) / n
    nsm      = rows[0]['device__attribute_multiprocessor_count']

    bw       = byt / t                                  # [B/s] achieved dram
    peak_bw  = bw / (dram_pct / 100.0)                  # [B/s] ncu's peak
    flops    = flop / t                                 # [flop/s] achieved
    peak_fl  = nsm * FLOP_PER_SM_CYCLE * clock          # [flop/s] fp32 peak
    ai       = flop / byt                               # [flop/B] vs dram
    roof     = min(peak_fl, ai * peak_bw)               # [flop/s] the roofline
    return dict(time_s=t, dram_bytes=byt, l2_bytes=l2, flop=flop,
                dram_gbs=bw / 1e9, peak_dram_gbs=peak_bw / 1e9,
                gflops=flops / 1e9, peak_gflops=peak_fl / 1e9,
                ai=ai, roof_gflops=roof / 1e9, frac=flops / roof,
                bound='memory' if ai * peak_bw < peak_fl else 'compute',
                dram_pct=dram_pct, mem_pct=mem_pct, sm_pct=sm_pct,
                nsm=int(nsm), clock_ghz=clock / 1e9, launches=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build-cuda')
    ap.add_argument('--tools', default='build',
                    help='where make core-tools linked spike, noise, fft1')
    ap.add_argument('--work',  required=True,
                    help='fixtures and outputs; large')
    ap.add_argument('--out',   default='docs/roofline')
    ap.add_argument('--tag',   required=True, help='the card, e.g. v100')
    ap.add_argument('--shapes', default=','.join(DEFAULT_SHAPES),
                    help='comma list from ' + ', '.join(SHAPES))
    ap.add_argument('--launches', type=int, default=3)
    ap.add_argument('--ncu-extra', default='',
                    help='extra ncu arguments, space separated')
    args  = ap.parse_args()
    build = Path(args.build).resolve()
    tools = Path(args.tools).resolve()
    work  = Path(args.work)
    out   = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env   = dict(os.environ, GB_DATAPATH=str(work) + '/')
    day   = time.strftime('%Y-%m-%d')
    card  = subprocess.run(['nvidia-smi', '--query-gpu=name',
                            '--format=csv,noheader', '-i', '0'],
                           capture_output=True).stdout.decode().strip()

    results = {}
    raw     = []
    for name in args.shapes.split(','):
        s = SHAPES[name]
        print(f'{name}: {s}')
        paths = generate(tools, work, env, name, s)
        gb    = data_bytes(paths) / 1e9
        t0    = time.time()
        sh([f'{build}/gbxcorr'] + paths + ['out=wall_out.rsf',
                                           'device=cuda', 'ngpu=1'],
           env, work)
        wall  = time.time() - t0
        rows, txt = profile(build, work, env, paths,
                            args.ncu_extra.split(), args.launches)
        r = derive(rows)
        ## the kernel's share of the wall: one launch per batch.
        launches = -(-s['nwin'] // BATCH_WINDOWS)
        kernel_s = r['time_s'] / r['launches'] * launches
        r.update(input_gb=gb, wall_s=wall, kernel_s=kernel_s, **s)
        results[name] = r
        raw.append(f'## {name}\n{txt}')
        print(f'  {r["frac"] * 100:.1f} % of the {r["bound"]} roof, '
              f'{r["gflops"]:.0f} Gflop/s, {r["dram_gbs"]:.0f} GB/s dram, '
              f'ai {r["ai"]:.2f} flop/B, kernel {kernel_s:.3g} s of '
              f'wall {wall:.3g} s')

    stem = out / f'xcorr-{args.tag}-{day}'
    stem.with_suffix('.ncu.txt').write_text('\n'.join(raw))
    lines = [
        f'# xcorr roofline baseline: {card}, {day}',
        '',
        f'Card {card}, {results[next(iter(results))]["nsm"]} SMs at '
        f'{results[next(iter(results))]["clock_ghz"]:.2f} GHz during the '
        f'kernel, one device (`ngpu=1`). Nsight Compute over the stack '
        f'kernel, {args.launches} launches past the first, kernel replay. '
        f'Produced by `benchmarks/xcorr_roofline.py`; the raw ncu output '
        f'is beside this file.',
        '',
        '| shape | ncomp | ntime | nr | nwin | input GB | bound | roofline % | Gflop/s | dram GB/s | ai flop/B | sol mem % | sol sm % | kernel s | wall s |',
        '|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, r in results.items():
        lines.append(
            f'| {name} | {r["ncomp"]} | {r["ntime"]} | {r["nr"]} | {r["nwin"]} '
            f'| {r["input_gb"]:.2f} | {r["bound"]} | {r["frac"] * 100:.1f} '
            f'| {r["gflops"]:.0f} | {r["dram_gbs"]:.0f} | {r["ai"]:.2f} '
            f'| {r["mem_pct"]:.1f} | {r["sm_pct"]:.1f} | {r["kernel_s"]:.3g} '
            f'| {r["wall_s"]:.3g} |')
    r0 = results[next(iter(results))]
    lines += [
        '',
        f'Peaks as measured: dram {r0["peak_dram_gbs"]:.0f} GB/s (ncu\'s '
        f'peak-sustained, from the achieved rate over its percentage), '
        f'fp32 {r0["peak_gflops"]:.0f} Gflop/s (SM count times '
        f'{FLOP_PER_SM_CYCLE} flop per cycle times the clock ncu saw). '
        f'The roofline at a shape is the lesser of the fp32 peak and the '
        f'arithmetic intensity times the dram peak; "roofline %" is the '
        f'achieved flop rate over that. "sol" columns are ncu\'s '
        f'speed-of-light percentages (memory: the busiest of L1, L2, '
        f'dram; sm: the busiest sm pipe). "kernel" is the profiled '
        f'launch time times the launch count (one per batch of '
        f'{BATCH_WINDOWS} windows); "wall" is the whole tool, unprofiled, '
        f'reading the fixture from disk.',
    ]
    stem.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {stem}.md and {stem}.ncu.txt')
    return 0


if __name__ == '__main__':
    sys.exit(main())
