# the kilauea_beams example: the python steps of the flow, actions the engine runs in-process.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, October 2026.
# Updated December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
Six actions, each `action(inputs, output, params)` as the engine
calls them: the receiver table and the phase-velocity table of the
real data read into their rsf forms, the hours a frame drops as the
int list winselect takes, the reference grid of the local beams
over the array, the list of frames a band holds, and the gathering
of one band's per-frame outputs (the panels, or a side output every
frame wrote) onto a frame axis.
'''
import numpy as np

from gabbro.io import rsf


def _pairs(path, rows, label):
    '''an n1 = 2 table, packed, so the file needs no datapath.'''
    rows = np.asarray(rows, np.float32)
    with rsf.create(path, axes=[rsf.Axis(2, 1.0, 0.0, label, None),
                                rsf.Axis(len(rows), 1.0, 0.0, 'point', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = rows


def _ints(path, vals):
    '''one int axis, packed.'''
    vals = [int(v) for v in vals]
    with rsf.create(path, axes=[rsf.Axis(max(len(vals), 1), 1.0, 0.0, 'index', None)],
                    dtype='int32', data_format='native_int', pack=True) as w:
        w.array[:] = vals if vals else [-1]


def recs_from_table(inputs, output, params):
    '''
    The receiver coordinates from a whitespace table: the columns
    params names, in metres, in the cube's receiver order.

    Args:
        inputs  (list): [table.txt]
        output  (str) : recs.rsf, n1 = 2 (x east, y north), n2 = receivers
        params  (dict): xcol, ycol (zero-based columns), comments (prefixes skipped)
    '''
    rows = []
    for line in open(inputs[0]):
        w = line.split()
        if not w or any(line.lstrip().startswith(c) for c in params['comments']):
            continue
        rows.append((float(w[params['xcol']]), float(w[params['ycol']])))
    _pairs(output, rows, 'coordinate')


def vels_from_table(inputs, output, params):
    '''
    The phase-velocity law from a table with a header line naming
    its columns: f in Hz (the first column) and the column params
    names, in m/s; rows whose velocity is not a number are skipped.

    Args:
        inputs  (list): [table.txt]
        output  (str) : vels.rsf, n1 = 2 (f, c), n2 = points, rising in f
        params  (dict): col (the velocity column's name), header (the first word of the header line)
    '''
    lines = [l for l in open(inputs[0]) if l.strip()]
    hdr   = [l.split() for l in lines if l.split()[0] == params['header']][0]
    j     = hdr.index(params['col'])
    rows  = []
    for l in lines:
        w = l.split()
        if l.startswith('#') or w[0] == params['header']:
            continue
        c = float(w[j])
        if np.isfinite(c):
            rows.append((float(w[0]), c))
    rows.sort()
    _pairs(output, rows, 'f then c')


def drop_list(inputs, output, params):
    '''
    The hours of one frame the mask drops, as indices within the
    frame, for winselect drop=.

    Args:
        inputs  (list): [mask.rsf], one float per hour, above 0.5 keeps
        output  (str) : the int file
        params  (dict): first (the frame's first hour), count (its hours)
    '''
    mask = np.asarray(rsf.RsfFile(inputs[0]).array).reshape(-1)
    f, n = int(params['first']), int(params['count'])
    _ints(output, [h for h in range(n) if mask[f + h] <= 0.5])


def refs_grid(inputs, output, params):
    '''
    Reference points on a square grid over the receivers, keeping
    those with at least nmin receivers within radius.

    Args:
        inputs  (list): [recs.rsf]
        output  (str) : refs.rsf, n1 = 2, n2 = points
        params  (dict): step, radius [m], nmin
    '''
    xy  = np.asarray(rsf.RsfFile(inputs[0]).array).reshape(-1, 2).astype(np.float64)
    d   = float(params['step'])
    gx  = np.arange(np.floor(xy[:, 0].min() / d) * d, xy[:, 0].max() + d, d)
    gy  = np.arange(np.floor(xy[:, 1].min() / d) * d, xy[:, 1].max() + d, d)
    pts = []
    for y in gy:
        for x in gx:
            n = int((np.hypot(xy[:, 0] - x, xy[:, 1] - y) <= params['radius']).sum())
            if n >= int(params['nmin']):
                pts.append((x, y))
    if not pts:
        raise RuntimeError('refs_grid: no grid point has %d receivers within %g m' % (params['nmin'], params['radius']))
    _pairs(output, pts, 'coordinate')


def frame_list(inputs, output, params):
    '''
    The frame indices a band's gathered files hold, in order, since
    a frame with no kept hour is left out.

    Args:
        inputs  (list): unused
        output  (str) : the int file
        params  (dict): frames
    '''
    _ints(output, params['frames'])


def gather(inputs, output, params):
    '''
    One band's per-frame files onto a frame axis: either the inputs
    themselves (the panels) or a side output beside each (params
    names its pattern). Each file's window axis has length one under
    stack=y; the files are joined along it and it becomes the frame
    axis, spaced by the frame length, starting at the first frame.
    The window axis is axis 3 of the panels, the peaks and the source
    map alike, and is taken by its place: it carries the label of the
    input's axis 3, Segment here.

    Args:
        inputs  (list): the per-frame outputs, in frame order
        output  (str) : the gathered file
        params  (dict): frames (the frame indices, in the same order),
                        side (a pattern with {frame}, or none for the inputs),
                        hours (the frame length)
    '''
    files = ([params['side'].format(frame=k) for k in params['frames']]
             if params.get('side') else list(inputs))
    arrs, axes = [], None
    for fn in files:
        f    = rsf.RsfFile(fn)
        axes = axes or f.axes
        arrs.append(np.asarray(f.array).reshape([x.n for x in f.axes[::-1]]))
    wi    = 2                                            # the window axis, file order
    arr   = np.concatenate(arrs, axis=len(axes) - 1 - wi)
    k0    = params['frames'][0]
    hrs   = float(params['hours'])
    out_axes = [x if i != wi else rsf.Axis(len(files), hrs, k0 * hrs, 'frame', 'h')
                for i, x in enumerate(axes)]
    with rsf.create(output, axes=out_axes, dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = arr.astype(np.float32)
