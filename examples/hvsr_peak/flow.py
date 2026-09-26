# the hvsr_peak example: the H/V ratio of a synthetic site with a known resonance.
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
# Algorithm:  the Konno and Ohmachi (1998) window as docs/specs/hvsr-v1.md
#             sect. 1 item 5 states it, applied to the known curve.
'''
the H/V spectral ratio of a synthetic site whose horizontals carry a
known resonance, and the STA/LTA gate dropping the one window a
transient spoils.

Three windowed components are made inside the flow, time on axis 1,
receivers on axis 2, windows on axis 3. The vertical is seeded white
noise with a tone burst added to one window of one receiver. Each
horizontal is its own seeded white noise convolved with the impulse
response of a damped oscillator of natural frequency f0 and damping
ratio zeta, so its amplitude spectrum is the vertical's times
|G(f)| = 1 / sqrt((1 - (f/f0)^2)^2 + (2 zeta f/f0)^2). hvsr takes the
three to each receiver's ratio, and a python action draws it over the
known curve.

    gb plan --tree
    gb run
    python3 check.py
'''
import math

from gabbro import tools as T
from gabbro.flow import Task

## every number the example depends on; check.py reads them here
CFG = {
    'nt'    : 2048,                   # samples per window
    'dt'    : 0.01,                   # [s] sample interval
    'nrec'  : 4,                      # receivers
    'nwin'  : 20,                     # windows
    'seed'  : [1, 2, 3],              # noise seeds of Z, N, E
    'f0'    : 2.0,                    # [Hz] the oscillator's natural frequency
    'zeta'  : 0.1,                    # the oscillator's damping ratio
    'tosc'  : 4.0,                    # [s] impulse response kept
    'brec'  : 2,                      # receiver of the burst, from 0
    'bwin'  : 5,                      # window of the burst, from 0
    'bt0'   : 10.0,                   # [s] start of the burst in its window
    'bamp'  : 20.0,                   # burst peak, in noise standard deviations
    'bfreq' : 5.0,                    # [Hz] burst tone
    'blen'  : 1.0,                    # [s] burst length
    'fmin'  : 0.5,                    # [Hz] lowest ratio frequency
    'fmax'  : 10.0,                   # [Hz] highest ratio frequency
    'sta'   : 1.0,                    # [s] short-term average
    'lta'   : 10.0,                   # [s] long-term average
    'sthr'  : 4.0,                    # sta/lta above which a window is dropped
    'kob'   : 40.0,                   # Konno-Ohmachi bandwidth
    'size'  : [8.0, 4.5],             # [in] figure width and height
    'dpi'   : 100,                    # [dots/in] figure resolution
}


def response(freq, f0, zeta):
    '''|G(f)| of the damped oscillator, unity at zero frequency.

    Args:
        freq : [Hz] frequencies, a numpy array
        f0   : [Hz] natural frequency
        zeta : damping ratio

    Returns:
        the amplitude response at freq
    '''
    import numpy as np

    r = np.asarray(freq, dtype=np.float64) / f0
    return 1.0 / np.sqrt((1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2)


def ko_smooth(y, df, b):
    '''Konno-Ohmachi smoothing over every bin above zero frequency.

    Args:
        y  : values on the bins j df, j = 0 .. len(y) - 1
        df : [Hz] bin width
        b  : bandwidth

    Returns:
        the smoothed values on the same bins; bin 0 keeps its value
    '''
    import numpy as np

    f   = df * np.arange(len(y))
    out = np.array(y, dtype=np.float64)
    m   = f > 0
    for j in np.nonzero(m)[0]:
        x      = b * np.log10(f[m] / f[j])
        tiny   = np.abs(x) < 1e-6
        w      = np.where(tiny, 1.0, np.sin(x) / np.where(tiny, 1.0, x)) ** 4
        out[j] = np.sum(w * y[m]) / np.sum(w)
    return out


def truth(axis):
    '''the combined ratio the flow should give: sqrt(2) |G|, each
    horizontal's |G| smoothed as hvsr smooths it, cut to the band.

    Args:
        axis : the ratio's frequency axis (n, d, o)

    Returns:
        (the smoothed curve, the unsmoothed curve) on the axis's bins
    '''
    import numpy as np

    c       = CFG
    n, _, o = axis
    nf      = c['nt'] // 2 + 1
    df      = 1.0 / (c['nt'] * c['dt'])
    g       = response(df * np.arange(nf), c['f0'], c['zeta'])
    lo      = round(o / df)
    ko      = ko_smooth(g, df, c['kob'])
    return (math.sqrt(2) * ko[lo:lo + n], math.sqrt(2) * g[lo:lo + n])


def draw(inputs, output, params):
    '''each receiver's combined ratio over the known curve.

    Args:
        inputs : [the hvsr output]
        output : the png to write
        params : size, dpi

    Returns:
        None; the png is written at output
    '''
    import numpy as np
    import gabbro
    from matplotlib.figure import Figure

    hv          = gabbro.open(inputs[0])
    ax1         = hv.axes[0]
    nrec        = hv.axes[1].n
    freq        = ax1.o + ax1.d * np.arange(ax1.n)
    rows        = np.asarray(hv.array).reshape(-1, nrec, ax1.n)
    smooth, raw = truth((ax1.n, ax1.d, ax1.o))
    fig         = Figure(figsize=params['size'], dpi=params['dpi'])
    ax          = fig.subplots()
    for r in range(nrec):
        ax.loglog(freq, rows[0, r], linewidth=1.0, label=f'receiver {r}')
    ax.loglog(freq, smooth, 'k--', linewidth=1.5, label='known, smoothed')
    ax.loglog(freq, raw, 'k:', linewidth=1.0, label='known, unsmoothed')
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('H/V, combined')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(output, format='png')


def build(f):
    '''declare the three components, the ratio, and the figure.

    Args:
        f : the flow

    Returns:
        None
    '''
    c     = CFG
    cube  = dict(n1=c['nt'], d1=c['dt'], n2=c['nrec'], n3=c['nwin'],
                 d2=1, label2='Receiver', unit2='index', d3=1, label3='Window')
    w0    = 2 * math.pi * c['f0']
    wd    = w0 * math.sqrt(1 - c['zeta'] ** 2)
    nosc  = round(c['tosc'] / c['dt'])
    nb    = round(c['blen'] / c['dt'])

    ## the vertical: noise, and a tone burst at one (time, receiver,
    ## window), a spike convolved with the burst's waveform
    quiet = f.run('z-quiet.rsf', pipeline=[
        T.math(result='0', **cube), T.noise(seed=c['seed'][0])])
    spike = f.run('spike.rsf', pipeline=[
        T.spike(k1=round(c['bt0'] / c['dt']) + 1, k2=c['brec'] + 1,
                k3=c['bwin'] + 1, **cube)])
    wave  = f.run('burst-wave.rsf', pipeline=[
        T.math(n1=nb, d1=c['dt'], result=f"{c['bamp']}*sin(2*pi*{c['bfreq']}*x1)"
                                         f"*sin(pi*x1/{c['blen']})^2")])
    burst = f.run('burst.rsf', inputs=[spike, wave], pipeline=[T.convolve()])
    z     = f.run('z.rsf', inputs=[quiet, burst], pipeline=[T.add()])

    ## the horizontals: noise through the site's oscillator, whose
    ## impulse response is scaled so that |G(0)| = 1
    osc   = f.run('oscillator.rsf', pipeline=[
        T.math(n1=nosc, d1=c['dt'],
               result=f"{w0 ** 2 / wd}*exp(-{c['zeta'] * w0}*x1)"
                      f"*sin({wd}*x1)*{c['dt']}")])
    horiz = []
    for name, seed in zip(('n', 'e'), c['seed'][1:]):
        rock = f.run(f'{name}-rock.rsf', pipeline=[
            T.math(result='0', **cube), T.noise(seed=seed)])
        horiz.append(f.run(f'{name}.rsf', inputs=[rock, osc],
                           pipeline=[T.convolve()]))

    ## hvsr is this repository's tool, so it has no wrapper in the
    ## core's tools module: the stage names it, and the engine finds
    ## it on PATH. h1= and h2= name inputs, kept off its positionals.
    hv    = f.run('hv.rsf', inputs=[z] + horiz, pipeline=[
        ('hvsr', dict(h1=horiz[0].output, h2=horiz[1].output,
                      fmin=c['fmin'], fmax=c['fmax'], sta=c['sta'],
                      lta=c['lta'], sthr=c['sthr'], kob=c['kob'],
                      keptout='kept.rsf'))])
    png   = f.add(Task(name='draw', tool='py', inputs=[hv.output],
                       output='hvsr.png', action=draw,
                       params={'size': c['size'], 'dpi': c['dpi']}))
    f.result('hvsr', [hv, png])
