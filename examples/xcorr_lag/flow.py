# the xcorr_lag example: two stations one delay apart, and the sign of the lag between them.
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
the correlation of two stations that record one noise field a known
delay apart: where the peak sits, and which sign it takes.

The field is seeded white noise, one window after another. Station A
records it as it is and station B records it delay seconds later, a
spike filter convolved with the field; each station adds its own
seeded noise. cat puts the two side by side as receivers, fft1 pads
each window and takes it to its spectrum, and xcorr stacks the
correlation of every pair over the windows and returns it to lags. A
python action draws the two cross-correlations.

    gb plan --tree
    gb run
    python3 check.py
'''
from gabbro import tools as T
from gabbro.flow import Task

## every number the example depends on; check.py reads them here
CFG = {
    'nt'    : 1024,                   # samples per window
    'dt'    : 0.01,                   # [s] sample interval
    'nwin'  : 16,                     # windows
    'delay' : 0.5,                    # [s] how much later B records the field than A
    'var'   : 1.0,                    # each station's own noise variance; the field's is 1
    'seed'  : [1, 2, 3],              # noise seeds of the field, of A, of B
    'npad'  : 2048,                   # samples each window is padded to for fft1
    'maxlag': 2.0,                    # [s] lags kept either side of zero
    'size'  : [8.0, 4.0],             # [in] figure width and height
    'dpi'   : 100,                    # [dots/in] figure resolution
}


def draw(inputs, output, params):
    '''the two cross-correlations, master B and master A.

    Args:
        inputs : [the xcorr output]
        output : the png to write
        params : delay [s], size, dpi

    Returns:
        None; the png is written at output
    '''
    import numpy as np
    import gabbro
    from matplotlib.figure import Figure

    xc  = gabbro.open(inputs[0])
    ax1 = xc.axes[0]
    lag = ax1.o + ax1.d * np.arange(ax1.n)
    cc  = np.asarray(xc.array).reshape(2, 2, ax1.n)        # [master][receiver][lag]
    fig = Figure(figsize=params['size'], dpi=params['dpi'])
    ax  = fig.subplots()
    ax.plot(lag, cc[1, 0], linewidth=1.0, label='master B, receiver A')
    ax.plot(lag, cc[0, 1], linewidth=1.0, label='master A, receiver B')
    for t in (-params['delay'], params['delay']):
        ax.axvline(t, color='k', linestyle=':', linewidth=1.0)
    ax.set_xlabel('lag (s)')
    ax.set_ylabel('stacked correlation')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(output, format='png')


def build(f):
    '''declare the two stations, their spectra, the correlation, and
    the figure.

    Args:
        f : the flow

    Returns:
        None
    '''
    c     = CFG
    kd    = round(c['delay'] / c['dt'])
    field = f.run('field.rsf', pipeline=[
        T.math(result='0', n1=c['nt'], d1=c['dt'], n2=1, n3=c['nwin'],
               d2=1, label2='Receiver', unit2='index', d3=1, label3='Window'),
        T.noise(seed=c['seed'][0])])

    ## a spike at lag kd, convolved, delays the field by kd samples
    shift = f.run('shift.rsf', pipeline=[
        T.spike(n1=kd + 1, d1=c['dt'], k1=kd + 1)])
    late  = f.run('field-late.rsf', inputs=[field, shift],
                  pipeline=[T.convolve()])
    sta_a = f.run('a.rsf', inputs=[field],
                  pipeline=[T.noise(seed=c['seed'][1], var=c['var'])])
    sta_b = f.run('b.rsf', inputs=[late],
                  pipeline=[T.noise(seed=c['seed'][2], var=c['var'])])

    ## receivers A and B on axis 2, each window padded before its
    ## transform so the lags xcorr keeps are linear, not circular
    spec  = f.run('spec.rsf', inputs=[sta_a, sta_b], pipeline=[
        T.cat(axis=2), T.fft1(n1=c['npad'])])

    ## xcorr is this repository's tool, so the core's tools module has
    ## no wrapper for it: the stage names it, and the engine finds it
    ## on PATH
    xc    = f.run('xc.rsf', inputs=[spec], pipeline=[
        ('xcorr', dict(domain='time', maxlag=c['maxlag']))])
    png   = f.add(Task(name='draw', tool='py', inputs=[xc.output],
                       output='xcorr.png', action=draw,
                       params={'delay': c['delay'], 'size': c['size'],
                               'dpi': c['dpi']}))
    f.result('xcorr', [xc, png])
