# the wa_dnr example: the python steps of the flow, actions the engine runs in-process.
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
# Algorithm:  the teleseism metric of the WA DNR Phase I report,
#             m = Mw - 1.66 log10(delta) - 3.3, from its README; the
#             fold-aware stack of docs/specs/chain-tools-v1.md sect. 4.
'''
Four actions, each `action(inputs, output, params)` as the engine
calls them (PLAN sect. 6.3): the earthquake window list from a
catalog, the complement of a survivor list, the fold-aware stack
over receivers of an offset gather, and a picked panel curve
rewritten as the reference pickdisp takes. numpy only where a
volume is read; the index steps are stdlib.
'''
import csv
import math
from pathlib import Path

from gabbro.io import rsf


def _write_ints(path, vals):
    '''one int axis, packed, so the file needs no datapath.'''
    vals = list(vals)
    n    = max(len(vals), 1)
    with rsf.create(path, axes=[rsf.Axis(n, 1.0, 0.0, 'Index', None)],
                    dtype='int32', data_format='native_int',
                    pack=True) as w:
        w.array[:] = [int(v) for v in vals] if vals else [-1]


def _read_ints(path):
    arr = rsf.RsfFile(path).array
    return [int(v) for v in arr.reshape(-1) if int(v) >= 0]


def eq_windows(inputs, output, params):
    '''
    The windows a catalog takes out: every event whose metric
    m = mw - 1.66 log10(delta_deg) - 3.3 exceeds thr claims the
    window holding its origin time and the coda windows after it.

    Args:
        inputs  (list): [catalog.csv] with columns mw, epoch, delta_deg
        output  (str) : the int file of window indices, relative to
                        params['first'] and within params['count']
        params  (dict): win0 (epoch of window 0), wlen (s), first,
                        count, thr, coda
    '''
    win0  = float(params['win0'])
    wlen  = float(params['wlen'])
    first = int(params['first'])
    count = int(params['count'])
    thr   = float(params.get('thr', 0.0))
    coda  = int(params.get('coda', 3))
    hit   = set()
    with open(inputs[0], newline='') as fh:
        for row in csv.DictReader(fh):
            m = (float(row['mw']) - 1.66 * math.log10(float(row['delta_deg']))
                 - 3.3)
            if m <= thr:
                continue
            w0 = int(math.floor((float(row['epoch']) - win0) / wlen))
            for w in range(w0, w0 + coda + 1):
                if first <= w < first + count:
                    hit.add(w - first)
    _write_ints(output, sorted(hit))


def complement(inputs, output, params):
    '''
    The windows a survivor list leaves out, so a selection made on
    one component applies to the others through winselect drop=.

    Args:
        inputs  (list): [sel.rsf], the selection whose keepout= is read
        output  (str) : the int file of the other indices
        params  (dict): count, the window count of the volume; keep,
                        the keepout= file the selection wrote
    '''
    keep  = set(_read_ints(params['keep']))
    count = int(params['count'])
    _write_ints(output, [w for w in range(count) if w not in keep])


def fold_stack(inputs, output, params):
    '''
    The fold-aware mean over receivers of an offset gather: each
    (lag, bin, block) is the mean over the receivers whose fold in
    that bin is nonzero, the stackout= rule of offgather.

    Args:
        inputs  (list): [gather.rsf], lag by receivers by bins by blocks
        output  (str) : lag by bins by blocks
        params  (dict): fold, the foldout= file (receivers by bins)
    '''
    import numpy as np

    g    = rsf.RsfFile(inputs[0])
    fold = np.array(rsf.RsfFile(params['fold']).array)        # [bins][recs]
    arr  = np.array(g.array)                                    # [blk][bins][recs][lag]
    if arr.ndim == 3:
        arr = arr[None]
    live = (fold > 0).astype('=f8')                             # [bins][recs]
    cnt  = live.sum(1)                                          # [bins]
    stk  = np.einsum('kbrl,br->kbl', arr.astype('=f8'), live)
    stk  = np.where(cnt[None, :, None] > 0, stk / np.maximum(cnt, 1)[None, :, None], 0.0)
    ax   = g.axes
    axes = [ax[0], ax[2], ax[3] if len(ax) > 3 else rsf.Axis(1, 1.0, 0.0, 'Block', None)]
    with rsf.create(output, axes=axes, dtype='float32',
                    data_format='native_float', pack=True) as w:
        w.array[:] = stk.astype('=f4')


def curve_to_ref(inputs, output, params):
    '''
    pickpanel's curve (one velocity per frequency bin, zero outside
    the pick) as the reference curve pickdisp takes: n1 = 2
    (frequency in Hz, phase velocity in m/s), n2 = picked points.

    Args:
        inputs  (list): [curve.rsf] from pickpanel
        output  (str) : ref.rsf
        params  (dict): unused
    '''
    import numpy as np

    f   = rsf.RsfFile(inputs[0])
    v   = np.array(f.array).reshape(-1)[: f.axes[0].n].astype('=f8')
    fr  = f.axes[0].o + f.axes[0].d * np.arange(f.axes[0].n)
    keep = v > 0
    if keep.sum() < 2:
        raise RuntimeError('curve_to_ref: fewer than two picked points')
    ref = np.stack([fr[keep], v[keep]]).T.astype('=f4')          # [npts][2]
    with rsf.create(output, axes=[rsf.Axis(2, 1.0, 0.0, None, None),
                                  rsf.Axis(int(keep.sum()), 1.0, 0.0, 'Point', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = ref
