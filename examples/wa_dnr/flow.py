# the wa_dnr example: the ambient-noise chain of the WA DNR Phase I deliverable as one flow.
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
# Algorithm:  docs/specs/chain-tools-v1.md sect. 7, the chain's layout;
#             the stages of docs/design/wa-dnr-reproduction.md sect. 2.
'''
The nine-component ambient-noise chain: raw hourly cubes in, per
component the anti-alias decimation, the spline detrend over each
station's whole record, the transpose to the QC layout, the window
selection (RMS gate and earthquake list, decided on Z and applied
to all three), the trace balance, the spectra; then the correlator
across the three, the offset gathers, the symmetrized stacks, the
band panels, the dispersion panels, and the SEG-Y export.

Everything is read from one configuration beside this file:
WA_DNR_CONFIG when it is set; else wa_dnr.json, the deliverable's,
when WA_DNR_ROOT names the raw data directory; else ci.json, whose
synthetic block makes make_synthetic.py's input set inside the flow,
so a plain gb run here needs nothing outside this directory.
stations.count and windows.count of 0 mean all; a subset is the
first run on real data.

    export WA_DNR_ROOT=/path/to/inputs   # N.rsf E.rsf Z.rsf coords.rsf teleseisms.csv
    gb plan
    gb run                               # the node's cores less two; --jobs N bounds it;
                                         # WA_DNR_GPUS=0 on a machine without a card
'''
import importlib.util
import json
import os
from pathlib import Path

from gabbro.flow import Resources, Task
from gabbro.io import rsf

HERE = Path(__file__).resolve().parent


def _load(name, file):
    '''a module beside this file, loaded by path so the flow file
    needs no package on sys.path.'''
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _steps():
    '''the actions beside this file.'''
    return _load('wa_dnr_steps', 'steps.py')


def config_path():
    '''the configuration a run reads: WA_DNR_CONFIG when it is set;
    else wa_dnr.json, the deliverable's, when WA_DNR_ROOT is set; else
    ci.json, the synthetic run.'''
    if os.environ.get('WA_DNR_CONFIG'):
        return Path(os.environ['WA_DNR_CONFIG'])
    return HERE / ('wa_dnr.json' if os.environ.get('WA_DNR_ROOT') else 'ci.json')


def load_config(path=None):
    '''
    The flow's parameters, with ${VAR} in string values expanded
    from the environment.

    Args:
        path    (str): the json file; default config_path()

    Returns:
        dict: the configuration.
    '''
    path = path or config_path()
    cfg  = json.loads(Path(path).read_text())

    def expand(v):
        if isinstance(v, str):
            return os.path.expandvars(v)
        if isinstance(v, dict):
            return {k: expand(u) for k, u in v.items()}
        return v
    cfg = expand(cfg)
    if cfg['root'].startswith('${') or not cfg['root']:
        raise ValueError('set WA_DNR_ROOT (or the root key of wa_dnr.json) '
                         'to the directory of the raw cubes')
    return cfg


def raw_axes(path):
    '''(n1, d1, o1), (n2, d2, o2, label, unit), (n3, ...) of a raw cube.'''
    f = rsf.RsfFile(path)
    return f.axes


def synthetic(f, cfg, res):
    '''
    The raw inputs made inside the flow from the synthetic block, one
    task per file under the root directory, relative to the flow's,
    so gb repro reruns them with everything else.

    Args:
        f       (Flow)     : the flow
        cfg     (dict)     : the configuration, with a synthetic block
        res     (Resources): what each task takes

    Returns:
        (raw, coords, catalog, axes): the paths of the component cubes
        by name, of the coordinates and of the catalog, as f.fetch
        gives them for real data, and the cubes' axes.
    '''
    syn   = _load('wa_dnr_synthetic', 'make_synthetic.py')
    p     = syn.params_of(cfg)
    root  = Path(cfg['root'])
    files = {c: f'{c}.rsf' for c in cfg['comps']}
    files.update(coords=cfg['coords'], catalog=cfg['catalog'])
    made  = {part: f.add(Task(name=f'syn_{part}', tool='make_synthetic', inputs=[],
                              output=str(root / name), action=syn.write_part,
                              resources=res, params=dict(p, part=part)))
             for part, name in files.items()}
    raw   = {c: made[c].output for c in cfg['comps']}
    return raw, made['coords'].output, made['catalog'].output, syn.cube_axes(p)


def build(f):
    steps = _steps()
    cfg  = load_config()
    root = Path(cfg['root'])
    res  = cfg['resources']
    f.resources = Resources(cpus=res['cpus'], mem=res['mem'], time=res['time'])
    ## the per-component pipelines run their tools on cpus threads
    ## (the engine exports OMP_NUM_THREADS from a task's cpus); the
    ## small and single-threaded tasks take one core of the budget.
    ## no task takes all of it (Resources(cpus=0), core ADR 0020):
    ## the correlator's host side, pickdisp, and raytomo run on one
    ## thread as they stand, so the whole budget would idle the node
    one = Resources(cpus=1, mem=res['mem'], time=res['time'])

    comps  = cfg['comps']
    if 'synthetic' in cfg:
        raw, coords, cat, ax = synthetic(f, cfg, one)
    else:
        raw    = {c: f.fetch(str(root / f'{c}.rsf')) for c in comps}
        coords = f.fetch(str(root / cfg['coords']))
        cat    = f.fetch(str(root / cfg['catalog']))
        ax     = raw_axes(raw[comps[0]])
    nt, dt = ax[0].n, ax[0].d
    nwin   = ax[1].n
    nsta   = ax[2].n
    wlen   = ax[1].d                                    # [s] window length

    s0 = cfg['stations']['first']
    ns = cfg['stations']['count'] or nsta - s0
    w0 = cfg['windows']['first']
    nw = cfg['windows']['count'] or nwin - w0
    j1 = cfg['decimate']['j1']
    ntd = (nt - 1) // j1 + 1
    dtd = dt * j1

    ## the station coordinates of the subset (n1 = 2, n2 = stations)
    recs = f.run('recs.rsf', inputs=[coords], resources=one,
                 pipeline=[('window', dict(f2=s0, n2=ns))])

    ## per component: decimate, detrend each station whole, transpose
    dec, det, tr = {}, {}, {}
    for c in comps:
        dec[c] = f.run(f'dec_{c}.rsf', inputs=[raw[c]], pipeline=[
            ('window',   dict(f2=w0, n2=nw, f3=s0, n3=ns)),
            ('bandpass', dict(fhi=cfg['decimate']['fhi'])),
            ('window',   dict(j1=j1))])
        d = cfg['detrend']
        det[c] = f.run(f'det_{c}.rsf', inputs=[dec[c]], pipeline=[
            ('put',     dict(n1=ntd * nw, n2=ns, n3=1)),
            ('detrend', dict(type='spline', knot=d['knot'], smooth=d['smooth'],
                             npass=d['npass'], conv=d['conv'])),
            ('put',     dict(n1=ntd, n2=nw, n3=ns, d2=wlen, o2=ax[1].o + w0 * wlen,
                             label2='Window', unit2='s',
                             d3=1, o3=ax[2].o + s0, label3='Station'))])
        tr[c] = f.run(f'tr_{c}.rsf', inputs=[det[c]],
                      pipeline=[('transp', dict(plane=23))])

    ## the earthquake list, then the selection on Z, applied to all
    sel = cfg['select']
    eq = f.add(Task(name='eq', tool='eq_windows', inputs=[cat],
                    output='eq.rsf', action=steps.eq_windows, resources=one,
                    params=dict(win0=cfg['win0'], wlen=wlen, first=w0, count=nw,
                                thr=sel['eq_thr'], coda=sel['eq_coda'])))
    zc = comps[-1]
    keep = 'keep.rsf'
    selz = f.run(f'sel_{zc}.rsf', inputs=[tr[zc], eq], pipeline=[
        ('winselect', dict(keep=sel['keep'], drop='eq.rsf', keepout=keep,
                           rmsout=f'rms_{zc}.rsf'))])
    drop = f.add(Task(name='drop', tool='complement', inputs=[selz.output],
                      output='drop.rsf', action=steps.complement, resources=one,
                      params=dict(count=nw, keep=keep)))
    selected = {zc: selz}
    for c in comps[:-1]:
        selected[c] = f.run(f'sel_{c}.rsf', inputs=[tr[c], drop], pipeline=[
            ('winselect', dict(keep=100, drop='drop.rsf'))])

    ## balance and spectra; the psd of the selected Z windows is the QC
    spec = {}
    for c in comps:
        bal = f.run(f'bal_{c}.rsf', inputs=[selected[c]],
                    pipeline=[('scale', dict(axis=1))])
        spec[c] = f.run(f'spec_{c}.rsf', inputs=[bal], pipeline=[('fft1', {})])
        if c == zc:
            f.run(f'psd_{c}.rsf', inputs=[bal], pipeline=[('psd', {})])

    ## the correlator: nine blocks, rotated, at lags, under the
    ## estimator the config names (norm: decon is the deliverable's,
    ## whiten the per-window whitening, named coherency until 2026-09-26)
    xc = cfg['xcorr']
    c9 = f.run('c9.rsf', inputs=[spec[c] for c in comps] + [recs], pipeline=[
        ('xcorr', dict(rotate=True, norm=xc.get('norm', 'decon'), eps=xc['eps'],
                       domain='time', maxlag=xc['maxlag'], recs='recs.rsf'))],
        resources=Resources(cpus=res['cpus'], mem=res['mem'], time=res['time'],
                            gpus=int(os.environ.get('WA_DNR_GPUS', res['xcorr_gpus']))))

    ## offset gathers with fold, the fold-aware stack, symmetrized
    off = cfg['offsets']
    g9 = f.run('off9.rsf', inputs=[c9, recs], resources=one, pipeline=[
        ('offgather', dict(recs='recs.rsf', doff=off['doff'], maxoff=off['maxoff'],
                           maxgap=off['maxgap'], minfold=off['minfold'],
                           foldout='fold9.rsf'))])
    stk = f.add(Task(name='stk9', tool='fold_stack', inputs=[g9.output],
                     output='stk9.rsf', action=steps.fold_stack, resources=one,
                     params=dict(fold='fold9.rsf')))
    ## the fold: the lags flipped on the stack's own grid (opt=n), so
    ## add sums lag t with lag -t on one axis, which it now requires
    rev = f.run('rev9.rsf', inputs=[stk], resources=one,
                pipeline=[('reverse', dict(which=1, opt=False))])
    sym = f.run('sym9.rsf', inputs=[stk, rev], resources=one,
                pipeline=[('add', dict(scale='0.5,0.5'))])

    ## band panels of the symmetrized stack, and the dispersion of
    ## the causal half of each block in each band
    blocks = [a + b for a in 'RTZ' for b in 'RTZ']
    dp = cfg['dispersion']
    nv   = int((dp['vmax'] - dp['vmin']) / dp['dv'])                # the deliverable's 316
    vmax = dp['vmin'] + (nv - 1) * dp['dv']
    panels = []                                          # broadband first
    for band, (flo, fhi) in cfg['bands'].items():
        bp = f.run(f'sym9_{band}.rsf', inputs=[sym], resources=one,
                   pipeline=[('bandpass', dict(flo=flo, fhi=fhi))])
        for b, name in enumerate(blocks):
            panels.append(f.run(f'disp_{name}_{band}.rsf', inputs=[bp],
                                resources=one, pipeline=[
                ('window',     dict(min1=0, f3=b, n3=1)),
                ('dispersion', dict(vmin=dp['vmin'], vmax=vmax, nv=nv,
                                    fmin=dp['fmin'], fmax=dp['fmax']))]))
    f.result('dispersion', panels)

    ## the virtual-shot gathers as SEG-Y, one file per block; convert
    ## takes named files, not a pipe, so it is a task of its own. the
    ## lag origin of -maxlag does not fit the two-byte delay field, so
    ## the export starts its time axis at zero: zero lag sits at
    ## sample round(maxlag / dt). the 40 ms interval does not fit the
    ## two-byte microsecond field either; convert writes it to the
    ## rev 2 extended interval and says so once per file.
    if 'convert' not in f.tools:
        f.tool(f.resolver('convert'))
    sgy = []
    for b, name in enumerate(blocks):
        blk = f.run(f'vsg_{name}.rsf', inputs=[c9], resources=one,
                    pipeline=[('window', dict(f4=b, n4=1)),
                              ('put',    dict(o1=0))])
        sgy.append(f.add(Task(name=f'sgy_{name}', tool='convert',
                              inputs=[blk.output], output=f'vsg_{name}.sgy',
                              params={'from': 'rsf', 'to': 'segy'},
                              resources=one)))
    f.result('segy', sgy)
    f.result('gathers', [g9, stk, sym])

    ## the velocity map: reference curve from the broadband ZZ panel,
    ## two-station picks of the ZZ block against it, the tomography.
    ## pickdisp and raytomo write named outputs, so they are plain
    ## tasks; the coordinates and the reference are inputs the
    ## parameters name, kept off the positional list by the engine
    pk, tm = cfg['pick'], cfg['tomo']
    for t in ('pickdisp', 'raytomo'):
        if t not in f.tools:
            f.tool(f.resolver(t))
    zz = blocks.index('ZZ')
    curve = f.run('ref_curve.rsf', inputs=[panels[zz]], resources=one, pipeline=[
        ('window',    dict(max1=pk['fmax'])),
        ('pickpanel', dict(corr=pk['corr'], qmin=pk['qmin'],
                           vmin=pk['vmin'], vmax=pk['vmax']))])
    ref = f.add(Task(name='ref', tool='curve_to_ref', inputs=[curve.output],
                     output='ref.rsf', action=steps.curve_to_ref,
                     resources=one))
    picks = f.add(Task(name='picks', tool='pickdisp',
                       inputs=[c9.output, recs.output, ref.output],
                       output='curves.rsf',
                       params=dict(recs=recs.output, ref=ref.output,
                                   fmin=pk['fmin'], fmax=pk['fmax'], df=pk['df'],
                                   vmin=pk['vmin'], vmax=pk['vmax'],
                                   dmin=pk['dmin'], tier=pk['tier'],
                                   repick=pk.get('repick', 'n'),
                                   minlam=pk.get('minlam', 0.0),
                                   block='ZZ', pairout='pairs.rsf')))
    vmap = f.add(Task(name='map', tool='raytomo', inputs=[picks.output],
                      output='map.rsf',
                      params=dict(pairs='pairs.rsf', nx=tm['nx'], ny=tm['ny'],
                                  epsmode=tm['epsmode'], minrays=tm['minrays'],
                                  epsmin=tm['epsmin'], epsmax=tm['epsmax'],
                                  neps=tm['neps'], epsout='eps.rsf',
                                  hitsout='hits.rsf', resout='res.rsf')))
    f.result('map', [vmap])
