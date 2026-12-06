# the first_dispersion example: continuous records of one component to a dispersion curve.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
# Algorithm:  the input layout of docs/specs/xcorr-v1.md sect. 2.
'''
continuous records of one vertical component, taken to a dispersion
curve in six pipelines.

Twelve stations in a square record half an hour of an ambient field
whose phase velocity is known, c(f) = c0 + c1 exp(-f / fc). segment
cuts every record into windows and transp puts the stations ahead of
the windows, fft1 pads each window and takes it to its spectrum, xcorr
stacks the correlation of every pair of stations over the windows,
offgather sorts the correlations by the distance between the stations
and stack takes their mean over the stations, dispersion takes the
lags from zero on to a frequency by phase-velocity panel, and
pickpanel picks the curve. Three python actions draw the gather, the
panel, and the picked curve over the known one.

    gb plan --tree
    gb run
    python3 check.py
'''
from gabbro import tools as T
from gabbro.flow import Task

## every number the example depends on; check.py reads them here
CFG = {
    'dt'    : 0.04,                   # [s] sample interval of the records
    'trec'  : 1800.0,                 # [s] length of the records
    'nsta'  : 12,                     # stations
    'box'   : 2000.0,                 # [m] side of the square the stations lie in
    'seed'  : [1, 2],                 # seeds of the station positions, of the field
    'c0'    : 800.0,                  # [m/s] phase velocity at high frequency
    'c1'    : 1200.0,                 # [m/s] what it gains toward zero frequency
    'fc'    : 2.0,                    # [Hz] the scale of that gain's decay
    'band'  : [0.2, 6.0],             # [Hz] band of the field
    'nwave' : 24,                     # plane waves in the field at a time
    'tfade' : 20.0,                   # [s] from one set of waves to the next
    'noise' : 0.3,                    # each station's own noise, in the field's rms
    'twin'  : 30.0,                   # [s] window length
    'npad'  : 1000,                   # samples each window is padded to for fft1
    'maxlag': 6.0,                    # [s] lags kept either side of zero
    'doff'  : 25.0,                   # [m] width of an offset bin
    'vmin'  : 500.0,                  # [m/s] lowest phase velocity of the panel
    'vmax'  : 2000.0,                 # [m/s] highest phase velocity of the panel
    'nv'    : 301,                    # phase velocities of the panel
    'fmin'  : 0.8,                    # [Hz] lowest frequency of the panel
    'fmax'  : 6.0,                    # [Hz] highest frequency of the panel
    'pad'   : 500,                    # samples the gather is padded to for the panel
    'qmin'  : 0.3,                    # share of the panel's maximum that ends the curve
    'gain'  : 2.0,                    # peak of a drawn trace, in offset bins
    'size'  : [8.0, 4.5],             # [in] figure width and height
    'dpi'   : 100,                    # [dots/in] figure resolution
}


def velocity(freq, p):
    '''[m/s] the field's phase velocity, c(f) = c0 + c1 exp(-f / fc).

    Args:
        freq : [Hz] frequencies, a numpy array
        p    : c0, c1, fc

    Returns:
        the phase velocity at freq
    '''
    import numpy as np

    return p['c0'] + p['c1'] * np.exp(-np.asarray(freq, dtype=np.float64) / p['fc'])


def stations(p):
    '''[m] station x and y, uniform over the box.

    Args:
        p : nsta, box, seed

    Returns:
        array (2, nsta), x then y
    '''
    import numpy as np

    return np.random.default_rng(p['seed'][0]).uniform(0.0, p['box'], (2, p['nsta']))


def write_coords(inputs, output, params):
    '''the station coordinates as xcorr and offgather read them:
    n1 = 2 (x, y in metres), n2 = stations, in the records' order.

    Args:
        inputs : unused, the positions are made from params
        output : the rsf file to write
        params : nsta, box, seed

    Returns:
        None; the file is written at output
    '''
    from gabbro.io import rsf

    with rsf.create(output, axes=[
            rsf.Axis(2, 1.0, 0.0, 'Coordinate', 'm'),
            rsf.Axis(params['nsta'], 1.0, 0.0, 'Station', 'index')],
            dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = stations(params).T.astype('=f4')


def write_records(inputs, output, params):
    '''the continuous records: n1 = time, n2 = stations.

    The field is nwave plane waves from random azimuths, each with its
    own white spectrum inside band, and a station records a wave
    delayed by its distance along the wave's direction over c(f). A
    set of waves lasts 2 tfade under a sine fade and the next set
    starts tfade later, so the sets cross-fade at constant power and
    the azimuths keep changing. The field is scaled to unit rms and
    each station adds its own white noise.

    Args:
        inputs : unused, the records are made from params
        output : the rsf file to write
        params : the synthetic's entries of CFG

    Returns:
        None; the file is written at output
    '''
    import numpy as np
    from gabbro.io import rsf

    p    = params
    xy   = stations(p)
    rng  = np.random.default_rng(p['seed'][1])
    hop  = round(p['tfade'] / p['dt'])                      # samples between sets
    nt   = 2 * hop                                          # samples of a set
    ns   = round(p['trec'] / p['dt'])                       # samples of a record
    fr   = np.fft.rfftfreq(nt, p['dt'])
    slow = 1.0 / velocity(fr, p)                            # [s/m]
    band = (fr >= p['band'][0]) & (fr <= p['band'][1])
    fade = np.sin(np.pi * (np.arange(nt) + 0.5) / nt)
    nset = -(-ns // hop) + 1                                # sets that cover a record twice
    rec  = np.zeros((p['nsta'], (nset + 1) * hop))
    for k in range(nset):
        th   = rng.uniform(0.0, 2.0 * np.pi, p['nwave'])
        src  = (rng.standard_normal((p['nwave'], fr.size))
                + 1j * rng.standard_normal((p['nwave'], fr.size))) * band
        dist = np.outer(np.cos(th), xy[0]) + np.outer(np.sin(th), xy[1])     # [m] wave by station
        spec = (src[:, None, :] * np.exp(-2j * np.pi * fr * slow * dist[:, :, None])).sum(axis=0)
        rec[:, k * hop:k * hop + nt] += fade * np.fft.irfft(spec, n=nt)

    ## the stretch every sample of which two sets cover
    rec  = rec[:, hop:hop + ns]
    rec /= np.sqrt(np.mean(rec ** 2))
    rec += p['noise'] * rng.standard_normal(rec.shape)
    with rsf.create(output, axes=[
            rsf.Axis(ns, p['dt'], 0.0, 'Time', 's'),
            rsf.Axis(p['nsta'], 1.0, 0.0, 'Station', 'index')],
            dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = rec.astype('=f4')


def draw_gather(inputs, output, params):
    '''the stacked correlations against distance, one trace per offset
    bin that holds one, each scaled to its own peak.

    Args:
        inputs : [the gather: lag, one station, offset bins]
        output : the png to write
        params : vmin, vmax [m/s], gain, size, dpi

    Returns:
        None; the png is written at output
    '''
    import numpy as np
    import gabbro
    from matplotlib.figure import Figure

    g    = gabbro.open(inputs[0])
    a, b = g.axes[0], g.axes[2]
    lag  = a.o + a.d * np.arange(a.n)
    off  = b.o + b.d * np.arange(b.n)
    tr   = np.asarray(g.array, dtype=np.float64).reshape(b.n, a.n)
    peak = np.abs(tr).max(axis=1)
    fig  = Figure(figsize=params['size'], dpi=params['dpi'])
    ax   = fig.subplots()
    for k in np.nonzero(peak > 0)[0]:
        ax.plot(lag, off[k] + params['gain'] * b.d * tr[k] / peak[k], color='k', linewidth=0.5)
    for v, style in ((params['vmax'], '--'), (params['vmin'], ':')):
        ax.plot(np.concatenate([-off[::-1], off]) / v, np.concatenate([off[::-1], off]),
                color='C0', linestyle=style, linewidth=1.5,
                label=f'distance over {v:g} m/s')
    ax.set_xlim(lag[0], lag[-1])
    ax.set_xlabel('lag (s)')
    ax.set_ylabel('distance between the stations (m)')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(output, format='png')


def draw_panel(inputs, output, params):
    '''the dispersion panel, frequency across and phase velocity up.

    Args:
        inputs : [the panel: frequency, phase velocity]
        output : the png to write
        params : size, dpi

    Returns:
        None; the png is written at output
    '''
    import numpy as np
    import gabbro
    from matplotlib.figure import Figure

    pan  = gabbro.open(inputs[0])
    a, b = pan.axes[0], pan.axes[1]
    img  = np.asarray(pan.array, dtype=np.float64).reshape(b.n, a.n)
    fig  = Figure(figsize=params['size'], dpi=params['dpi'])
    ax   = fig.subplots()
    im   = ax.imshow(img, origin='lower', aspect='auto', cmap='Greys', vmin=0.0, vmax=1.0,
                     extent=(a.o - a.d / 2, a.o + (a.n - 0.5) * a.d,
                             b.o - b.d / 2, b.o + (b.n - 0.5) * b.d))
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('phase velocity (m/s)')
    fig.colorbar(im, ax=ax, label='panel value')
    fig.tight_layout()
    fig.savefig(output, format='png')


def draw_curve(inputs, output, params):
    '''the picked curve over the curve the records were made with.

    Args:
        inputs : [the picked curve: one phase velocity per frequency]
        output : the png to write
        params : c0, c1, fc, size, dpi

    Returns:
        None; the png is written at output
    '''
    import numpy as np
    import gabbro
    from matplotlib.figure import Figure

    cur  = gabbro.open(inputs[0])
    a    = cur.axes[0]
    freq = a.o + a.d * np.arange(a.n)
    pick = np.asarray(cur.array, dtype=np.float64).reshape(-1)[:a.n]
    live = pick > 0
    fig  = Figure(figsize=params['size'], dpi=params['dpi'])
    ax   = fig.subplots()
    ax.plot(freq, velocity(freq, params), color='k', linewidth=1.5, label='c(f) of the records')
    ax.plot(freq[live], pick[live], linestyle='none', marker='o', markersize=3.0,
            color='C0', label='picked from the panel')
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel('phase velocity (m/s)')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(output, format='png')


def build(f):
    '''declare the records and the coordinates, the six pipelines from
    the windows to the curve, and the three figures.

    Args:
        f : the flow

    Returns:
        None
    '''
    c    = CFG
    nw   = round(c['twin'] / c['dt'])
    syn  = {k: c[k] for k in ('dt', 'trec', 'nsta', 'box', 'seed', 'c0', 'c1', 'fc',
                               'band', 'nwave', 'tfade', 'noise')}
    fig  = {'size': c['size'], 'dpi': c['dpi']}
    rec  = f.add(Task(name='records', tool='py', inputs=[], output='records.rsf',
                      action=write_records, params=syn))
    xy   = f.add(Task(name='coords', tool='py', inputs=[], output='coords.rsf',
                      action=write_coords, params=syn))

    ## disjoint windows on a new axis 2, then the stations ahead of
    ## them: time, station, window, the layout xcorr reads
    win  = f.run('windows.rsf', inputs=[rec], pipeline=[
        T.segment(len=nw, hop=nw), T.transp(plane=23)])

    ## each window padded before its transform, so the lags xcorr
    ## keeps are linear, not circular
    spec = f.run('spec.rsf', inputs=[win], pipeline=[T.fft1(n1=c['npad'])])

    ## xcorr is this repository's tool, so the core's tools module has
    ## no wrapper for it: the stage names it, and the engine finds it
    ## on PATH
    xc   = f.run('xc.rsf', inputs=[spec], pipeline=[
        ('xcorr', dict(domain='time', maxlag=c['maxlag']))])

    ## every pair into the bin of its distance, then the mean over the
    ## stations that hold a trace there. recs= names the coordinates,
    ## which keeps them off offgather's positionals
    gat  = f.run('gather.rsf', inputs=[xc, xy], pipeline=[
        T.offgather(recs=xy.output, doff=c['doff']),
        T.stack(axis=2, count='live')])

    ## dispersion reads time from the source, so the lags from zero on
    pan  = f.run('panel.rsf', inputs=[gat], pipeline=[
        T.window(min1=0),
        T.dispersion(vmin=c['vmin'], vmax=c['vmax'], nv=c['nv'],
                     fmin=c['fmin'], fmax=c['fmax'], pad=c['pad'])])
    cur  = f.run('curve.rsf', inputs=[pan], pipeline=[T.pickpanel(qmin=c['qmin'])])

    pngs = [
        f.add(Task(name='draw_gather', tool='py', inputs=[gat.output],
                   output='gather.png', action=draw_gather,
                   params=dict(fig, vmin=c['vmin'], vmax=c['vmax'], gain=c['gain']))),
        f.add(Task(name='draw_panel', tool='py', inputs=[pan.output],
                   output='panel.png', action=draw_panel, params=fig)),
        f.add(Task(name='draw_curve', tool='py', inputs=[cur.output],
                   output='curve.png', action=draw_curve,
                   params=dict(fig, c0=c['c0'], c1=c['c1'], fc=c['fc']))),
    ]
    f.result('curve', [cur] + pngs)
