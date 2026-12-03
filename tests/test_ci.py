#!/usr/bin/env python3
# the ci contract: the core pin, a venv per job, and the sign-off check.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
# Updated December 2026.
#
# Copyright 2026 The gabbro authors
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
to main and on pull requests, and its dco job on both; the job checks
out the core at the pin and runs the core's scripts/check_commits.py,
its self-test first, then on the range the event adds. That script,
from the core checkout named by --core and run against scratch
histories as the job runs it, passes what a person signed off and
fails, naming each commit, on a commit the event adds without a
Signed-off-by, merge commits included, or with an AI assistant as its
author, its committer or a Co-Authored-By trailer, and never looks at
the history before the event.

P5, the pin a pip install takes: pyproject.toml's gabbro dependency
names the commit meta/CORE_PIN names, so the package and the gates build
against one core (the outside review of 2026-10-08 found it a pin
behind).

L1, the tree the gates read: no file carries its licence header twice
(the Makefile did, once in the ## lines the core's header gate expects
of it and once in # lines).

K1 to K3, the cuda build line the agreement job and gpu_nightly.sh
build with (gabbro-ca/gabbro#177), read from make -n so no nvcc is
needed: beside a cubin for each of CUDA_ARCH, the build carries PTX
for the highest of them by number, which a newer card compiles at
load; NVCCFLAGS= on the command line adds to the Makefile's flags,
-O2 and the gencode set kept; and the link takes the cuda library
directory from CUDA_LIBDIR, $(CUDA_HOME)/lib64 when it is not named.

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


def pin_in_pyproject(root, tag, sha):
    '''P5: the gabbro dependency in pyproject.toml is a git pin at the
    sha meta/CORE_PIN names beside its tag (the outside review of
    2026-10-10, G16: a tag can move, a sha cannot).'''
    text = (root / 'pyproject.toml').read_text()
    pins = re.findall(r'"gabbro @ git\+\S+?\.git@([^"]+)"', text)
    check('P5 pyproject.toml pins gabbro at the sha meta/CORE_PIN names',
          sha is not None and pins == [sha], f'{pins} vs {sha} ({tag})')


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


def dco_job(root, work, core):
    '''D1, D2: the dco job runs the core's check at the pin on pushes
    and pull requests, and that check holds on scratch histories.'''
    text = (root / '.github/workflows/ci.yml').read_text()
    on   = text.split('\njobs:')[0]
    check('D1 ci runs on pushes to main and on pull requests',
          re.search(r'\n  push:\n    branches: \[main\]', on) is not None and
          '\n  pull_request:' in on, on[-120:])
    m   = re.search(r'(?ms)^  dco:\n(.*?)(?=^  \S|\Z)', text)
    job = m.group(1) if m else ''
    check('D1 the dco job runs on every event, not on pull requests alone',
          m is not None and not re.search(r'(?m)^    if:', job), job[:200])
    steps = [' '.join(code(s).split())
             for s in jobs_of(text).get('dco', [])]
    cc    = 'python3 build-core/scripts/check_commits.py'
    check('D1 the dco job checks out the core at the pin',
          any('path: build-core' in s for s in steps), str(steps)[:200])
    check('D1 the dco job runs the check\'s self-test first',
          any(f'{cc} --self-test' in s for s in steps), str(steps)[:200])
    rng  = [s for s in steps if f'{cc} --pr' in s]
    want = [f'{cc} --pr \\ "${{{{ github.event.pull_request.base.sha }}}}" '
            f'\\ "${{{{ github.event.pull_request.head.sha }}}}"',
            f'{cc} --push \\ "${{{{ github.event.before }}}}" '
            f'"${{{{ github.sha }}}}" \\ --default-branch '
            f'"${{{{ github.event.repository.default_branch }}}}"',
            '"${{ github.event_name }}" = pull_request']
    check('D1 the dco check reads the range a pull request or a push adds',
          len(rng) == 1 and all(w in rng[0] for w in want),
          rng[0] if rng else 'no such step')

    script = (Path(core) / 'scripts' / 'check_commits.py').resolve()
    check('D2 the core at the pin carries scripts/check_commits.py',
          script.is_file(), str(script))
    if not script.is_file():
        return
    p = subprocess.run([sys.executable, '-B', str(script), '--self-test'],
                       capture_output=True, text=True)
    check('D2 the check\'s self-test passes', p.returncode == 0,
          p.stdout + p.stderr)

    repo = work / 'dco'
    repo.mkdir()
    git(repo, 'init', '-q', '-b', 'main')
    signed = '\n\nSigned-off-by: A Person <a.person@example.org>'

    def commit(msg, env=None):
        git(repo, 'commit', '-q', '--allow-empty', '-m', msg, env=env)
        return git(repo, 'rev-parse', 'HEAD')

    ## the check names a commit by its first twelve hex digits
    def dco(*argv):
        p = subprocess.run([sys.executable, '-B', str(script), *argv],
                           cwd=repo, capture_output=True, text=True)
        p.out = p.stdout + p.stderr
        return p

    old  = commit('history before the event, unsigned')
    one  = commit('a person signs off' + signed)
    p    = dco('--pr', old, one)
    check('D2 a signed-off range passes, the history before it unread',
          p.returncode == 0 and old[:12] not in p.out, p.out)
    bare = commit('no sign-off')
    p    = dco('--pr', one, bare)
    check('D2 a commit without a sign-off fails, named',
          p.returncode != 0 and bare[:12] in p.out and one[:12] not in p.out, p.out)
    git(repo, 'checkout', '-q', '-b', 'side', one)
    side = commit('a side commit' + signed)
    git(repo, 'checkout', '-q', '-b', 'trunk', one)
    main = commit('a trunk commit' + signed)
    git(repo, 'merge', '-q', '--no-ff', '--no-signoff', '-m', 'a merge',
        'side')
    merge = git(repo, 'rev-parse', 'HEAD')
    p     = dco('--pr', one, merge)
    check('D2 a merge without a sign-off fails, named',
          p.returncode != 0 and merge[:12] in p.out and side[:12] not in p.out
          and main[:12] not in p.out, p.out)
    git(repo, 'reset', '-q', '--hard', main)
    git(repo, 'merge', '-q', '--no-ff', '--signoff', '-m', 'a merge',
        'side')
    merge = git(repo, 'rev-parse', 'HEAD')
    p     = dco('--pr', one, merge)
    check('D2 a signed-off merge passes', p.returncode == 0, p.out)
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
        p   = dco('--push', at, bad)
        check(f'D2 an AI assistant as {tag} fails, named',
              p.returncode != 0 and bad[:12] in p.out, p.out)
        git(repo, 'reset', '-q', '--hard', at)
    git(repo, 'update-ref', 'refs/remotes/origin/main', one)
    git(repo, 'checkout', '-q', '-b', 'fresh', one)
    ok = commit('a new branch, signed' + signed)
    p  = dco('--push', '0' * 40, ok, '--default-branch', 'main')
    check('D2 a new branch checks what the default branch lacks: passes',
          p.returncode == 0 and one[:12] not in p.out, p.out)
    no = commit('a new branch, unsigned')
    p  = dco('--push', '0' * 40, no, '--default-branch', 'main')
    check('D2 a new branch checks what the default branch lacks: fails, '
          'named', p.returncode != 0 and no[:12] in p.out and one[:12] not in p.out,
          p.out)
    p = dco('--pr', '1' * 40, one)
    check('D2 a base the clone lacks fails, named',
          p.returncode != 0 and '1' * 40 in p.out, p.out)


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


def cuda_line(root, core, work):
    '''K1 to K3: the nvcc and link lines of a cuda build, as make -n
    prints them against a scratch build directory.'''
    if not (core / 'meta/project.toml').is_file():
        skip('K1 to K3', f'{core} is not a core checkout')
        return
    env = {k: v for k, v in os.environ.items()
           if k not in ('MAKEFLAGS', 'MFLAGS', 'MAKELEVEL', 'MAKEOVERRIDES')}
    ncu = len(list(root.glob('tools/*/*.cu'))) + 1     # and the probe

    def plan(*argv):
        p = subprocess.run(['make', '-n', '-C', str(root), 'all',
                            f'CORE={core}', 'GB_WITH_CUDA=1', 'NVCC=nvcc',
                            'CUDA_HOME=/opt/cuda', f'BUILD={work / "kb"}']
                           + list(argv), capture_output=True, text=True,
                           env=env)
        out  = p.stdout.replace('\\\n', ' ')
        nv   = [ln for ln in out.splitlines() if ln.startswith('nvcc ')]
        link = [ln for ln in out.splitlines() if ' -lcudart' in ln]
        return p, nv, link

    def gen(a, code):
        return f'-gencode arch=compute_{a},code={code}'

    for arch, ptx in (('70 75 80', '80'), ('90 70 100', '100')):
        p, nv, _ = plan(f'CUDA_ARCH={arch}')
        want = [gen(a, f'sm_{a}') for a in arch.split()] + \
               [gen(ptx, f'compute_{ptx}')]
        check(f'K1 CUDA_ARCH={arch}: a cubin each and PTX for {ptx}',
              p.returncode == 0 and len(nv) == ncu and
              all(all(w in ln for w in want) for ln in nv) and
              all(ln.count('code=compute_') == 1 for ln in nv),
              p.stderr + (nv[0] if nv else 'no nvcc line'))
    p, nv, _ = plan('NVCCFLAGS=-lineinfo')
    want = ['-O2', '-lineinfo', gen('70', 'sm_70'), gen('80', 'compute_80')]
    check('K2 NVCCFLAGS= on the command line adds to the flags',
          p.returncode == 0 and len(nv) == ncu and
          all(all(w in ln for w in want) for ln in nv),
          p.stderr + (nv[0] if nv else 'no nvcc line'))
    for argv, lib in (((), '/opt/cuda/lib64'),
                      (('CUDA_LIBDIR=/opt/env/lib',), '/opt/env/lib')):
        p, _, link = plan(*argv)
        check(f'K3 the link takes {lib}',
              p.returncode == 0 and len(link) == 1 and
              f'-L{lib} -Wl,-rpath,{lib} ' in link[0] and
              (lib.endswith('lib64') or 'lib64' not in link[0]),
              p.stderr + (link[0] if link else 'no link line'))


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
    pin_in_pyproject(root, tag, sha)
    pin_in_jobs(root)
    venv_per_job(root)
    one_licence_header(root)
    work = Path(tempfile.mkdtemp(prefix='ci-contract-'))
    try:
        pin_mechanism(root, work)
        dco_job(root, work, Path(args.core))
        cuda_line(root, Path(args.core).resolve(), work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pin_resolves(Path(args.core), tag, sha)

    print(f'ci contract: {checks} checks, {len(fails)} failed'
          + (f', skipped {" ".join(skips)}' if skips else ''))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
