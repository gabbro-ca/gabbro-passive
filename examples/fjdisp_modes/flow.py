# the fjdisp_modes example: two Rayleigh modes of known dispersion recovered from one master's correlations on a scattered cloud.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, November 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
# Algorithm:  docs/specs/fjdisp-v1.md sect. 2; the synthetic is a
#             band-limited sum of J0 over frequency, as tests/test_fjdisp.py
#             makes it.
'''
One master's correlations with every receiver of an irregular cloud,
two Rayleigh modes of known phase velocity in them, and the
frequency-Bessel panels that recover the two curves.

A python action makes the gather: receivers scattered over a disk,
the master at its centre, and for each receiver the two-sided series
sum over modes of a(w) J0(w r / c(w)) cos(w t) over a band, the
fundamental c0(f) and a first higher mode 1.45 c0(f). gbfjdisp then
writes three panels of it, the adjoint (the frequency-Bessel panel of
the raw cloud), damped least squares, and the Cauchy-sparse solve,
with the array's alias and aperture limits and the solve's
diagnostics beside the damped one. A second action draws the three
with the true curves and the aperture curve over them.

    gb plan --tree
    gb run
    python3 check.py
'''
from gabbro.flow import Task

## every number the example depends on; check.py reads them here
CFG = {
    'nrec'  : 150,                 # receivers, the master among them
    'radius': 3000.0,              # [m] the disk they are scattered over
    'seed'  : 21,                  # positions
    'nt'    : 801,                 # lags, zero at the centre
    'dt'    : 0.05,                # [s] lag interval
    'band'  : [0.15, 2.6],         # [Hz] the band the modes carry
    'nw'    : 600,                 # frequencies in the band's sum
    'c0'    : [500.0, 1500.0, 0.5],  # c0(f) = a + b / (1 + (f / f0)^2): a, b [m/s], f0 [Hz]
    'ratio' : 1.45,                # the higher mode over the fundamental
    'amp'   : [1.0, 0.7],          # the two modes' amplitudes
    'fmin'  : 0.3,                 # [Hz] the panels' band
    'fmax'  : 2.2,                 # [Hz]
    'vmin'  : 300.0,               # [m/s] the trial velocities
    'vmax'  : 3000.0,              # [m/s]
    'dv'    : 10.0,                # [m/s]
    'niter' : 8,                   # reweighted iterations of the sparse panel
    'sigf'  : 2.0,                 # its Cauchy scale over the start's rms
    'size'  : [12.0, 4.0],         # [in] figure width and height
    'dpi'   : 100,                 # [dots/in] figure resolution
}


def c_fund(f, c=CFG):
    '''the fundamental's phase velocity, m/s, at f Hz.'''
    a, b, f0 = c['c0']
    return a + b / (1.0 + (f / f0) ** 2)


def c_high(f, c=CFG):
    '''the first higher mode's phase velocity, m/s, at f Hz.'''
    return c['ratio'] * c_fund(f, c)


def positions(c=CFG):
    '''the receivers, [n][2] metres, x east and y north, the master first at the origin.'''
    import numpy as np

    rng = np.random.default_rng(c['seed'])
    r   = c['radius'] * np.sqrt(rng.uniform(0.0, 1.0, c['nrec']))
    a   = rng.uniform(0.0, 2.0 * np.pi, c['nrec'])
    xy  = np.stack([r * np.sin(a), r * np.cos(a)], axis=1)
    xy[0] = 0.0
    return xy


def j0(z):
    '''J0 by Gauss-Legendre quadrature of (1/pi) int_0^pi cos(z sin t) dt.'''
    import numpy as np

    x, w = np.polynomial.legendre.leggauss(160)
    th   = 0.5 * np.pi * (x + 1.0)
    return (np.cos(np.multiply.outer(np.asarray(z, float), np.sin(th))) @ (0.5 * np.pi * w)) / np.pi


def make_recs(inputs, output, params):
    '''the receiver table: float, n1 = 2 (x, y in metres), n2 = receivers.'''
    from gabbro.io import rsf

    xy = positions(params)
    with rsf.create(output, axes=[rsf.Axis(2, 1.0, 0.0, 'x y', 'm'),
                                  rsf.Axis(len(xy), 1.0, 0.0, 'Receiver', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w[:] = xy.astype('=f4')


def make_gather(inputs, output, params):
    '''the master's correlations: lags, receivers, then one master and a
    one-component tensor, the layout gbfjdisp reads.'''
    import numpy as np
    from gabbro.io import rsf

    c   = params
    xy  = positions(c)
    r   = np.hypot(xy[:, 0], xy[:, 1])
    t   = (np.arange(c['nt']) - c['nt'] // 2) * c['dt']
    f   = np.linspace(c['band'][0], c['band'][1], c['nw'])
    win = np.sin(np.pi * (f - f[0]) / (f[-1] - f[0])) ** 2
    cw  = np.cos(np.outer(2 * np.pi * f, t))
    tr  = np.zeros((len(r), c['nt']))
    for law, amp in zip((c_fund, c_high), c['amp']):
        tr += (amp * win[None, :] * j0(np.outer(r, 2 * np.pi * f / law(f, c)))) @ cw
    tr *= f[1] - f[0]
    with rsf.create(output, axes=[rsf.Axis(c['nt'], c['dt'], -(c['nt'] // 2) * c['dt'], 'Lag', 's'),
                                  rsf.Axis(len(r), 1.0, 0.0, 'Receiver', None),
                                  rsf.Axis(1, 1.0, 0.0, 'Master', None),
                                  rsf.Axis(1, 1.0, 0.0, 'Component a', None),
                                  rsf.Axis(1, 1.0, 0.0, 'Component b', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w[:] = tr.reshape(1, 1, 1, len(r), c['nt']).astype('=f4')


def draw(inputs, output, params):
    '''the three panels with the true curves and the aperture curve.

    Args:
        inputs : [adjoint, damped, sparse panels]
        output : the png to write
        params : CFG, and fal, the damped task's side output

    Returns:
        None; the png is written at output
    '''
    import numpy as np
    import gabbro
    from matplotlib.figure import Figure

    ## fal= is a side output of the damped task, made with it, so the
    ## damped panel as an input orders and invalidates this task
    fal = np.asarray(gabbro.open(params['fal']).array).reshape(2, -1)
    kap = fal[1].max()                                       # [rad/m] aperture limit
    fig = Figure(figsize=params['size'], dpi=params['dpi'])
    axs = fig.subplots(1, 3, sharey=True)
    for ax, path, name in zip(axs, inputs[:3], ('adjoint', 'damped least squares', 'Cauchy-sparse')):
        p  = gabbro.open(path)
        a1, a2 = p.axes[0], p.axes[1]
        c  = a1.o + a1.d * np.arange(a1.n)
        fr = a2.o + a2.d * np.arange(a2.n)
        ax.pcolormesh(fr, c, np.asarray(p.array).reshape(a2.n, a1.n).T, shading='nearest',
                      cmap='viridis', vmin=0.0, vmax=1.0)
        ax.plot(fr, c_fund(fr, params), 'w--', linewidth=1.0)
        ax.plot(fr, c_high(fr, params), 'w:', linewidth=1.0)
        ax.plot(fr, 2 * np.pi * fr / (4 * kap), color='tab:orange', linewidth=1.0)
        ax.set_ylim(c[0], c[-1])
        ax.set_title(name)
        ax.set_xlabel('frequency (Hz)')
    axs[0].set_ylabel('phase velocity (m/s)')
    fig.tight_layout()
    fig.savefig(output, format='png')


def build(f):
    '''declare the receivers, the gather, the three panels and the figure.

    Args:
        f : the flow

    Returns:
        None
    '''
    c      = CFG
    recs   = f.add(Task(name='recs', tool='py', inputs=[], output='recs.rsf',
                        action=make_recs, params=c))
    gather = f.add(Task(name='gather', tool='py', inputs=[], output='gather.rsf',
                        action=make_gather, params=c))
    band   = dict(recs=recs.output, fmin=c['fmin'], fmax=c['fmax'], vmin=c['vmin'],
                  vmax=c['vmax'], dv=c['dv'])

    ## fjdisp is this repository's tool, so the core's tools module has
    ## no wrapper for it: the stage names it, and the engine finds it
    ## on PATH. the damped panel also writes the limits and the
    ## diagnostics, as side outputs a parameter names
    adj    = f.run('adjoint.rsf', inputs=[gather, recs],
                   pipeline=[('fjdisp', dict(band, method='adj'))])
    damp   = f.run('damped.rsf', inputs=[gather, recs],
                   pipeline=[('fjdisp', dict(band, niter=0, fal='fal.rsf', diag='diag.rsf'))])
    sparse = f.run('sparse.rsf', inputs=[gather, recs],
                   pipeline=[('fjdisp', dict(band, niter=c['niter'], sig_frac=c['sigf']))])
    png    = f.add(Task(name='draw', tool='py', inputs=[adj.output, damp.output, sparse.output],
                        output='panels.png', action=draw, params=dict(c, fal='fal.rsf')))
    f.result('panels', [adj, damp, sparse, png])
