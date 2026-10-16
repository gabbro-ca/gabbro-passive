# the kilauea_beams example: array beams per frame of a hourly cube, two bands, as one flow.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, October 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
# Algorithm:  docs/specs/array-beams-v1.md; the frame and segment layout of
#             docs/design/kilauea-arraybeam-inputs.md sect. 2 and 10.
'''
Where the ambient noise comes from, frame by frame: a cube of hourly
windows (time on axis 1, hours on axis 2, receivers on axis 3, the
Kilauea delivery's layout) is cut into frames of a few hours, the
hours a mask drops are left out, each kept hour is cut into
half-overlapping tapered segments, and gbarraybeam forms, per frame
and band, the whole-array slowness panel with its peak, the
point-source map under a phase-velocity law, and the local peak
vectors at reference points over the array. Each band's per-frame
outputs are gathered onto a frame axis.

Everything is read from one configuration: KILAUEA_CONFIG when it is
set (the real run's par file, kept outside the tree, with absolute
paths); else ci.json beside this file, whose synthetic block makes
make_synthetic.py's input set inside the flow, so a plain gb run here
needs nothing outside this directory. frame.count of 0 means every
frame.

    export KILAUEA_CONFIG=/path/to/kilauea.json
    gb plan --tree
    gb run --executor slurm        # one job per task, a gpu per beam task
'''
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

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


def config_path():
    '''KILAUEA_CONFIG when it is set, else ci.json.'''
    if os.environ.get('KILAUEA_CONFIG'):
        return Path(os.environ['KILAUEA_CONFIG'])
    return HERE / 'ci.json'


def load_config(path=None):
    '''
    The flow's parameters, with ${VAR} in string values expanded
    from the environment.

    Args:
        path    (str): the json file; default config_path()

    Returns:
        dict: the configuration.
    '''
    cfg = json.loads(Path(path or config_path()).read_text())

    def expand(v):
        if isinstance(v, str):
            return os.path.expandvars(v)
        if isinstance(v, dict):
            return {k: expand(u) for k, u in v.items()}
        return v
    return expand(cfg)


def cuts(nt, nseg, hop):
    '''
    The two disjoint cuts that together tile a record with segments
    of nseg samples every hop samples (hop = nseg / 2): cut A starts
    at sample 0, cut B at hop, each holding whole segments only.

    Args:
        nt   (int): samples in the record
        nseg (int): samples per segment
        hop  (int): samples between segment starts

    Returns:
        list: [(first sample, segments)] of the two cuts
    '''
    if 2 * hop != nseg:
        raise ValueError('segment.hop must be half of segment.len for the two-cut tiling')
    ka = (nt - nseg) // nseg + 1
    kb = (nt - hop - nseg) // nseg + 1
    return [(0, ka), (hop, kb)]


def synthetic(f, cfg, res):
    '''
    The inputs made inside the flow from the synthetic block, one
    task per file under root, so gb repro reruns them with the rest.

    Returns:
        tuple: (cube, mask, recs, vels) tasks, and (nt, nwin, nrec, kept hours)
    '''
    syn  = _load('kilauea_synthetic', 'make_synthetic.py')
    p    = syn.params_of(cfg)
    root = Path(cfg['root'])
    made = {part: f.add(Task(name=f'syn_{part}', tool='make_synthetic', inputs=[],
                             output=str(root / cfg[part]), action=syn.write_part,
                             resources=res, params=dict(p, part=part)))
            for part in ('cube', 'mask', 'recs', 'vels')}
    kept = [h for h in range(p['nwin']) if h not in p['drop']]
    return made, (p['nt'], p['nwin'], p['nrec'], kept)


def real(f, cfg, res):
    '''
    The real inputs: the cube and the mask fetched (the cube by stat,
    it is too large to hash), the receiver and velocity tables read
    into rsf by two actions, or fetched when the config names rsf
    files already.

    Returns:
        tuple: as synthetic()
    '''
    steps = _load('kilauea_steps', 'steps.py')
    root  = Path(cfg['root'])
    cube  = f.fetch(str(root / cfg['cube']), trust='stat')
    mask  = f.fetch(str(root / cfg['mask']))
    made  = {'cube': cube, 'mask': mask}
    if cfg.get('station_table'):
        tab = f.fetch(cfg['station_table'])
        made['recs'] = f.add(Task(name='recs', tool='recs_from_table', inputs=[tab],
                                  output='recs.rsf', action=steps.recs_from_table, resources=res,
                                  params=dict(xcol=cfg['station_xcol'], ycol=cfg['station_ycol'],
                                              comments=cfg['station_comments'])))
    else:
        made['recs'] = f.fetch(str(root / cfg['recs']))
    if cfg.get('disp_table'):
        tab = f.fetch(cfg['disp_table'])
        made['vels'] = f.add(Task(name='vels', tool='vels_from_table', inputs=[tab],
                                  output='vels.rsf', action=steps.vels_from_table, resources=res,
                                  params=dict(col=cfg['disp_col'], header=cfg['disp_header'])))
    else:
        made['vels'] = f.fetch(str(root / cfg['vels']))
    ax   = rsf.RsfFile(cube).axes
    m    = np.asarray(rsf.RsfFile(mask).array).reshape(-1)
    kept = [h for h in range(ax[1].n) if m[h] > 0.5]
    return made, (ax[0].n, ax[1].n, ax[2].n, kept)


def _path(x):
    return x.output if isinstance(x, Task) else x


def build(f):
    steps = _load('kilauea_steps', 'steps.py')
    cfg   = load_config()
    res   = cfg['resources']
    ## partition and account are the site's, named in the par file
    ## only for a slurm run: the beam tasks may take a gpu partition
    ## of their own while the cutting tasks stay on the cpu one
    site  = dict(partition=res.get('partition'), account=res.get('account'))
    f.resources = Resources(cpus=res['cpus'], mem=res['mem'], time=res['time'], **site)
    one   = Resources(cpus=1, mem=res['mem'], time=res['time'], **site)
    beam  = Resources(cpus=res['cpus'], mem=res['mem'], time=res['time'],
                      gpus=int(os.environ.get('KILAUEA_GPUS', res['beam_gpus'])),
                      partition=res.get('beam_partition', res.get('partition')),
                      account=res.get('account'))

    if 'synthetic' in cfg:
        made, (nt, nwin, nrec, kept) = synthetic(f, cfg, one)
    else:
        made, (nt, nwin, nrec, kept) = real(f, cfg, one)
    cube, mask = made['cube'], made['mask']
    recs, vels = made['recs'], made['vels']
    kept = set(kept)

    nh   = cfg['frame']['hours']
    k0   = cfg['frame']['first']
    nk   = cfg['frame']['count'] or (nwin - k0 * nh) // nh
    seg  = cfg['segment']
    nseg, hop = seg['len'], seg['hop']
    ct   = cuts(nt, nseg, hop)
    src  = cfg['source']
    bands = cfg['bands']

    ## the reference grid of each band's local beams, from the receivers
    refs = {b: f.add(Task(name=f'refs_{b}', tool='refs_grid', inputs=[_path(recs)],
                          output=f'refs_{b}.rsf', action=steps.refs_grid, resources=one,
                          params=dict(step=bp['step'], radius=bp['radius'], nmin=bp['nmin'])))
            for b, bp in bands.items()}

    whole, local, frames = {b: [] for b in bands}, {b: [] for b in bands}, []
    for k in range(k0, k0 + nk):
        hours = [h for h in range(k * nh, min((k + 1) * nh, nwin))]
        keep  = [h for h in hours if h in kept]
        if not keep:
            continue
        frames.append(k)
        ## the frame's hours, receivers to axis 2: [time, receiver, hour]
        hrs = f.run(f'hours_{k}.rsf', inputs=[cube], resources=one, pipeline=[
            ('window', dict(f2=hours[0], n2=len(hours))),
            ('transp', dict(plane=23))])
        if len(keep) < len(hours):
            drop = f.add(Task(name=f'drop_{k}', tool='drop_list', inputs=[_path(mask)],
                              output=f'drop_{k}.rsf', action=steps.drop_list, resources=one,
                              params=dict(first=hours[0], count=len(hours))))
            hrs = f.run(f'kept_{k}.rsf', inputs=[hrs, drop], resources=one, pipeline=[
                ('winselect', dict(keep=100, drop=drop.output))])
        nkeep = len(keep)
        ## the two cuts: put splits the time axis into segments, transp
        ## brings the receivers back to axis 2, put joins segment and hour
        parts = []
        for name, (f1, ks) in zip('ab', ct):
            parts.append(f.run(f'cut_{name}_{k}.rsf', inputs=[hrs], resources=one, pipeline=[
                ('window', dict(f1=f1, n1=nseg * ks)),
                ('put',    dict(n1=nseg, n2=ks, n3=nrec, n4=nkeep)),
                ('transp', dict(plane=23)),
                ('put',    dict(n3=ks * nkeep, n4=1))]))
        win = f.run(f'win_{k}.rsf', inputs=parts, resources=one, pipeline=[
            ('cat',   dict(axis=3)),
            ('taper', dict(len1=nseg // 2, type='hann')),
            ('put',   dict(o1=0, o2=0, d2=1, label2='Receiver', unit2='',
                           o3=0, d3=1, label3='Segment', unit3=''))])
        for b, bp in bands.items():
            common = dict(recs=_path(recs), fmin=bp['fmin'], fmax=bp['fmax'], pmax=bp['pmax'],
                          np=cfg['np'], whiten=True, stack=True, dmax=bp['dmax'],
                          device=cfg['device'])
            whole[b].append(f.run(f'whole_{b}_{k}.rsf', inputs=[win, recs, vels], resources=beam,
                                  pipeline=[('arraybeam', dict(common, vels=_path(vels),
                                                               snx=src['nx'], sny=src['ny'],
                                                               sox=src['ox'], soy=src['oy'],
                                                               sdx=src['dx'], sdy=src['dy'],
                                                               srcout=f'src_{b}_{k}.rsf',
                                                               peakout=f'peak_{b}_{k}.rsf'))]))
            local[b].append(f.run(f'local_{b}_{k}.rsf', inputs=[win, recs, refs[b]], resources=beam,
                                  pipeline=[('arraybeam', dict(common, refs=refs[b].output,
                                                               radius=bp['radius'], nmin=bp['nmin'],
                                                               peakout=f'lpeak_{b}_{k}.rsf'))]))
    if not frames:
        raise ValueError('no frame has a kept hour')

    ## each band's per-frame outputs onto a frame axis
    for b in bands:
        fl = f.add(Task(name=f'frames_{b}', tool='frame_list', inputs=[], output=f'frames_{b}.rsf',
                        action=steps.frame_list, resources=one, params=dict(frames=frames)))
        outs = [fl]
        for name, ins, side in (('panels', whole[b], None), ('peaks', whole[b], 'peak_%s_{frame}.rsf' % b),
                                ('src', whole[b], 'src_%s_{frame}.rsf' % b),
                                ('lpanels', local[b], None), ('lpeaks', local[b], 'lpeak_%s_{frame}.rsf' % b)):
            outs.append(f.add(Task(name=f'{name}_{b}', tool='gather', inputs=[t.output for t in ins],
                                   output=f'{name}_{b}.rsf', action=steps.gather, resources=one,
                                   params=dict(frames=frames, side=side, hours=nh))))
        f.result(b, outs)
