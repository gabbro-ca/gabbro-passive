#!/usr/bin/env python3
# the ci contract: the core pin and what every job checks it against.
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
the ci contract of .github/workflows/ci.yml and nightly.yml, from the
rulings of the core's docs/design/critic-review-2026-09-26.md sect. 9a.

P1 to P4, the core pin (ruling 9, c04): meta/CORE_PIN is one line, the
tag and the sha it resolves to; every job that checks out the core
reads both, checks out the sha, and at once prints the sha it got and
runs make core-pin; make core-pin, run against a scratch core, passes
at the pin and fails naming both shas when the tag resolves elsewhere
or the checkout is elsewhere; and the pin's tag resolves to its sha in
the core checkout named by --core, when that checkout has the tag.

V1 and V2, a venv per job (ruling 10, c05): no step installs into the
runner's python; every job that installs packages first makes a fresh
venv in its workspace, installs there, and puts its bin/ first on
PATH before any step that runs make or python, so every python step
of the job is the venv's.

stdlib only: the workflows are read by their layout, not by a yaml
parser the runners may not carry.

    tests/test_ci.py [--root DIR] [--core <core checkout>]
'''
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

fails  = []
skips  = []
checks = 0

WORKFLOWS = ('.github/workflows/ci.yml', '.github/workflows/nightly.yml')
VENV      = 'build-venv'            # skipped by git (build*/) and the gates


def skip(name, why):
    skips.append(name)
    print(f'  SKIP {name}: {why}')


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'  FAIL {name}: {detail}')


def code(step):
    '''a step's text without its comment lines.'''
    return '\n'.join(ln for ln in step.splitlines()
                     if not ln.strip().startswith('#'))


def jobs_of(text):
    '''{job: [step text, ...]} of a workflow: jobs at two spaces under
    jobs:, steps at six behind a dash, their bodies deeper.'''
    jobs, cur, live = {}, None, False
    for ln in text.splitlines():
        if ln.startswith('jobs:'):
            live = True
            continue
        if not live:
            continue
        m = re.match(r'^  ([A-Za-z0-9_-]+):\s*$', ln)
        if m:
            cur = m.group(1)
            jobs[cur] = []
        elif cur is not None and ln.startswith('      - '):
            jobs[cur].append(ln + '\n')
        elif cur is not None and jobs[cur] and ln.startswith('       '):
            jobs[cur][-1] += ln + '\n'
    return jobs


def git(cwd, *argv):
    '''git in a scratch repository, with an identity and no signing.'''
    p = subprocess.run(['git', '-c', 'user.name=ci', '-c',
                        'user.email=ci@localhost', '-c',
                        'commit.gpgsign=false', '-c', 'tag.gpgsign=false',
                        '-c', 'advice.detachedHead=false'] + list(argv),
                       cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'git {" ".join(argv)}: {p.stderr}')
    return p.stdout.strip()


def core_pin(root, core, pin):
    '''make core-pin against a scratch core and a scratch pin file.'''
    pf = core.parent / 'CORE_PIN'
    pf.write_text(pin)
    env = {k: v for k, v in os.environ.items()
           if k not in ('MAKEFLAGS', 'MFLAGS', 'MAKELEVEL', 'MAKEOVERRIDES')}
    return subprocess.run(['make', '-s', '-C', str(root), 'core-pin',
                           f'CORE={core}', f'PIN_FILE={pf}'],
                          capture_output=True, text=True, env=env)


def pin_format(root):
    '''P1: one line, the tag, one space, the 40-hex sha.'''
    text  = (root / 'meta/CORE_PIN').read_text()
    lines = text.splitlines()
    m     = re.fullmatch(r'(\S+) ([0-9a-f]{40})', lines[0]) \
        if len(lines) == 1 else None
    check('P1 meta/CORE_PIN is one line, the tag and its sha', m is not None,
          repr(text))
    return m.groups() if m else (None, None)


def pin_in_jobs(root):
    '''P2: every job that checks out the core reads the pin, checks
    out its sha, and the next step prints the sha and runs core-pin.'''
    for wf in WORKFLOWS:
        jobs = jobs_of((root / wf).read_text())
        check(f'P2 {wf}: jobs found', len(jobs) > 0)
        ncore = 0
        for job, steps in jobs.items():
            steps = [code(s) for s in steps]
            at    = [i for i, s in enumerate(steps) if 'path: build-core' in s]
            if not at:
                continue
            ncore += 1
            i     = at[0]
            reads = [s for s in steps[:i] if 'id: pin' in s]
            check(f'P2 {wf} {job}: reads the tag and the sha',
                  len(reads) == 1 and
                  'read -r tag sha < meta/CORE_PIN' in reads[0] and
                  'echo "sha=$sha" >> "$GITHUB_OUTPUT"' in reads[0],
                  reads[0] if reads else 'no pin step')
            check(f'P2 {wf} {job}: checks out the core at the sha',
                  'ref: ${{ steps.pin.outputs.sha }}' in steps[i], steps[i])
            nxt = steps[i + 1] if i + 1 < len(steps) else ''
            check(f'P2 {wf} {job}: then prints the sha it got',
                  'git -C build-core rev-parse HEAD' in nxt, nxt)
            check(f'P2 {wf} {job}: then holds the tag to the sha',
                  'make core-pin' in nxt, nxt)
        check(f'P2 {wf}: a job checks out the core', ncore > 0)


def venv_per_job(root):
    '''V1, V2: packages go into a fresh venv in the workspace, first
    on PATH before the job's first python step.'''
    make    = f'python3 -m venv --clear {VENV}'
    install = f'{VENV}/bin/python -m pip install'
    path    = f'echo "$PWD/{VENV}/bin" >> "$GITHUB_PATH"'
    for wf in WORKFLOWS:
        for job, steps in jobs_of((root / wf).read_text()).items():
            steps = [code(s) for s in steps]
            pips  = [ln.strip().removeprefix('run:').strip()
                     for s in steps for ln in s.splitlines()
                     if 'pip install' in ln]
            if not pips:
                continue
            check(f'V1 {wf} {job}: no install into the runner\'s python',
                  all(ln.startswith(install) for ln in pips), str(pips))
            at = [i for i, s in enumerate(steps) if make in s]
            ok = len(at) == 1 and install in steps[at[0]] and \
                path in steps[at[0]] and \
                steps[at[0]].index(make) < steps[at[0]].index(install) < \
                steps[at[0]].index(path)
            check(f'V2 {wf} {job}: a fresh venv, installed into, on PATH',
                  ok, steps[at[0]] if at else 'no venv step')
            if not at:
                continue
            early = [s for s in steps[:at[0]]
                     if re.search(r'\bpython|\bmake\b', s) and
                     'make core-pin' not in s]
            check(f'V2 {wf} {job}: the venv comes before every python step',
                  not early, str(early))


def pin_mechanism(root, work):
    '''P3: make core-pin on a scratch core with an annotated tag.'''
    core = work / 'core'
    (core / 'meta').mkdir(parents=True)
    (core / 'meta/project.toml').write_text('name = "x"\ncli_prefix = "x"\n')
    git(core, 'init', '-q')
    git(core, 'add', '.')
    git(core, 'commit', '-q', '-m', 'one')
    one = git(core, 'rev-parse', 'HEAD')
    git(core, 'tag', '-a', 'pin-x', '-m', 'the pin')
    git(core, 'commit', '-q', '--allow-empty', '-m', 'two')
    two = git(core, 'rev-parse', 'HEAD')
    git(core, 'checkout', '-q', one)

    p = core_pin(root, core, f'pin-x {one}\n')
    check('P3 at the pin: passes and prints the sha',
          p.returncode == 0 and one in p.stdout, p.stdout + p.stderr)
    p = core_pin(root, core, f'pin-x {two}\n')
    check('P3 a pin whose tag names another commit fails, naming both',
          p.returncode != 0 and one in p.stderr and two in p.stderr,
          p.stdout + p.stderr)
    git(core, 'checkout', '-q', two)
    p = core_pin(root, core, f'pin-x {one}\n')
    check('P3 a checkout past the pin fails, naming both',
          p.returncode != 0 and one in p.stderr and two in p.stderr,
          p.stdout + p.stderr)
    git(core, 'tag', '-f', '-a', 'pin-x', '-m', 'moved', two)
    git(core, 'checkout', '-q', one)
    p = core_pin(root, core, f'pin-x {one}\n')
    check('P3 a moved tag fails, naming both',
          p.returncode != 0 and one in p.stderr and two in p.stderr,
          p.stdout + p.stderr)
    p = core_pin(root, core, 'pin-x\n')
    check('P3 a pin without its sha fails',
          p.returncode != 0 and 'sha' in p.stderr, p.stdout + p.stderr)
    p = core_pin(root, core, f'pin-y {one}\n')
    check('P3 a tag the core lacks fails, naming it',
          p.returncode != 0 and 'pin-y' in p.stderr, p.stdout + p.stderr)


def pin_resolves(core, tag, sha):
    '''P4: the pin's tag resolves to its sha in the core checkout.'''
    if tag is None:
        skip('P4', 'meta/CORE_PIN is not a tag and a sha')
        return
    p = subprocess.run(['git', '-C', str(core), 'rev-parse', '-q',
                        '--verify', f'refs/tags/{tag}^{{commit}}'],
                       capture_output=True, text=True)
    if p.returncode != 0:
        skip('P4', f'{core} is not a core checkout holding {tag}')
        return
    check(f'P4 {tag} resolves to the pinned sha in {core}',
          p.stdout.strip() == sha, f'{p.stdout.strip()} against {sha}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--core', default='build-core')
    args = ap.parse_args()
    root = Path(args.root).resolve()

    tag, sha = pin_format(root)
    pin_in_jobs(root)
    venv_per_job(root)
    work = Path(tempfile.mkdtemp(prefix='ci-contract-'))
    try:
        pin_mechanism(root, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pin_resolves(Path(args.core), tag, sha)

    print(f'ci contract: {checks} checks, {len(fails)} failed'
          + (f', skipped {" ".join(skips)}' if skips else ''))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
