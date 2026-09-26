#!/usr/bin/env python3
# the ci contract: the core pin, a venv per job, and the sign-off check.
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

D1 and D2, the sign-off and the authors (ruling 32): ci runs on pushes
to main and on pull requests, and its dco job on both; the job's check,
run as the workflow runs it (bash -eo pipefail) against scratch
histories, passes what a person signed off and fails, naming each
commit, on a commit the event adds without a Signed-off-by, merge
commits included, or with an AI assistant as its author, its committer
or a Co-Authored-By trailer, and never looks at the history before
the event.

L1, the tree the gates read: no file carries its licence header twice
(the Makefile did, once in the ## lines the core's header gate expects
of it and once in # lines).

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
import textwrap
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


def git(cwd, *argv, env=None):
    '''git in a scratch repository, with an identity and no signing.'''
    p = subprocess.run(['git', '-c', 'user.name=ci', '-c',
                        'user.email=ci@localhost', '-c',
                        'commit.gpgsign=false', '-c', 'tag.gpgsign=false',
                        '-c', 'advice.detachedHead=false'] + list(argv),
                       cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, **(env or {})))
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


def one_licence_header(root):
    '''L1: at most one SPDX licence line per file in the tree.'''
    lic   = re.compile(r'(?m)^\W*' + 'SPDX-' + 'License-Identifier:')
    twice = []
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root)
        if not p.is_file() or any(part.startswith(('build', '.git'))
                                  for part in rel.parts):
            continue
        if len(lic.findall(p.read_text(errors='ignore'))) > 1:
            twice.append(str(rel))
    check('L1 no file carries its licence header twice', not twice,
          str(twice))


def run_block(step):
    '''the script of a step's run: | block, dedented.'''
    lines = step.splitlines()
    at    = [i for i, ln in enumerate(lines)
             if re.match(r'^\s*run: \|\s*$', ln)]
    if not at:
        return ''
    ind  = len(lines[at[0]]) - len(lines[at[0]].lstrip())
    body = [ln for ln in lines[at[0] + 1:]
            if not ln.strip() or len(ln) - len(ln.lstrip()) > ind]
    return textwrap.dedent('\n'.join(body)) + '\n'


def dco_job(root, work):
    '''D1, D2: the dco job on pushes and pull requests, and its check.'''
    text = (root / '.github/workflows/ci.yml').read_text()
    on   = text.split('\njobs:')[0]
    check('D1 ci runs on pushes to main and on pull requests',
          re.search(r'\n  push:\n    branches: \[main\]', on) is not None and
          '\n  pull_request:' in on, on[-120:])
    m   = re.search(r'(?ms)^  dco:\n(.*?)(?=^  \S|\Z)', text)
    job = m.group(1) if m else ''
    check('D1 the dco job runs on every event, not on pull requests alone',
          m is not None and not re.search(r'(?m)^    if:', job), job[:200])
    step = [code(s) for s in jobs_of(text).get('dco', []) if 'BASE_SHA' in s]
    base = 'BASE_SHA: ${{ github.event.pull_request.base.sha || ' \
           'github.event.before }}'
    head = 'HEAD_SHA: ${{ github.event.pull_request.head.sha || ' \
           'github.event.after }}'
    check('D1 the dco check reads the range the event adds, in bash',
          len(step) == 1 and base in step[0] and head in step[0] and
          'shell: bash' in step[0], step[0] if step else 'no such step')
    if len(step) != 1:
        return
    script = work / 'dco.sh'
    script.write_text(run_block(step[0]))

    repo = work / 'dco'
    repo.mkdir()
    git(repo, 'init', '-q')
    signed = '\n\nSigned-off-by: A Person <a.person@example.org>'

    def commit(msg, env=None):
        git(repo, 'commit', '-q', '--allow-empty', '-m', msg, env=env)
        return git(repo, 'rev-parse', 'HEAD')

    def dco(frm, to):
        env = dict(os.environ, BASE_SHA=frm, HEAD_SHA=to)
        return subprocess.run(['bash', '--noprofile', '--norc', '-eo',
                               'pipefail', str(script)], cwd=repo, env=env,
                              capture_output=True, text=True)

    old  = commit('history before the event, unsigned')
    one  = commit('a person signs off' + signed)
    p    = dco(old, one)
    check('D2 a signed-off range passes, the history before it unread',
          p.returncode == 0 and old not in p.stderr, p.stderr)
    bare = commit('no sign-off')
    p    = dco(one, bare)
    check('D2 a commit without a sign-off fails, named',
          p.returncode != 0 and bare in p.stderr and one not in p.stderr,
          p.stderr)
    git(repo, 'checkout', '-q', '-b', 'side', one)
    side = commit('a side commit' + signed)
    git(repo, 'checkout', '-q', '-b', 'trunk', one)
    main = commit('a trunk commit' + signed)
    git(repo, 'merge', '-q', '--no-ff', '--no-signoff', '-m', 'a merge',
        'side')
    merge = git(repo, 'rev-parse', 'HEAD')
    p     = dco(one, merge)
    check('D2 a merge without a sign-off fails, named',
          p.returncode != 0 and merge in p.stderr and side not in p.stderr
          and main not in p.stderr, p.stderr)
    git(repo, 'reset', '-q', '--hard', main)
    git(repo, 'merge', '-q', '--no-ff', '--signoff', '-m', 'a merge',
        'side')
    merge = git(repo, 'rev-parse', 'HEAD')
    p     = dco(one, merge)
    check('D2 a signed-off merge passes', p.returncode == 0, p.stderr)
    for tag, msg, env in [
            ('a Co-Authored-By trailer',
             'help' + signed +
             '\nCo-Authored-By: Claude <noreply@anthropic.com>',
             None),
            ('the author', 'help' + signed,
             dict(GIT_AUTHOR_NAME='Claude', GIT_AUTHOR_EMAIL='c@example.org')),
            ('the committer', 'help' + signed,
             dict(GIT_COMMITTER_NAME='Bot',
                  GIT_COMMITTER_EMAIL='noreply@anthropic.com'))]:
        at  = git(repo, 'rev-parse', 'HEAD')
        bad = commit(msg, env)
        p   = dco(at, bad)
        check(f'D2 an AI assistant as {tag} fails, named',
              p.returncode != 0 and bad in p.stderr, p.stderr)
        git(repo, 'reset', '-q', '--hard', at)
    p = dco('0' * 40, one)
    check('D2 a new branch checks its head alone, signed: passes',
          p.returncode == 0, p.stderr)
    p = dco('0' * 40, bare)
    check('D2 a new branch checks its head alone, unsigned: fails, named',
          p.returncode != 0 and bare in p.stderr, p.stderr)
    p = dco('1' * 40, one)
    check('D2 a base the clone lacks fails, named',
          p.returncode != 0 and '1' * 40 in p.stderr, p.stderr)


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
    one_licence_header(root)
    work = Path(tempfile.mkdtemp(prefix='ci-contract-'))
    try:
        pin_mechanism(root, work)
        dco_job(root, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pin_resolves(Path(args.core), tag, sha)

    print(f'ci contract: {checks} checks, {len(fails)} failed'
          + (f', skipped {" ".join(skips)}' if skips else ''))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
