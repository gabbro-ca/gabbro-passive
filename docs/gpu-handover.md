# GPU-machine handover: the xcorr cuda backend

The prompt for the session that runs on a machine with a card,
human or agent: paste or read this first. Written 2026-09-15,
when the cpu backend landed with its anchors green in ci. This
document is temporary, the `docs/phase-4-slurm-handover.md`
precedent: delete it in the PR that completes the work below.

The venue is a Wendian compute node (A100s for the roofline,
V100s likely present) or the `agirard-gpu` workstation (RTX
4000, 8 GB, compute 7.5, CUDA 12.9 on the runner path). Both
work for the kernel and the agreement gate; the roofline
baseline needs the A100, and the ci wiring of the agreement gate
happens on `agirard-gpu` afterward, since the cluster is not a
runner.

## 0. Read first, in this order

1. `docs/specs/xcorr-v1.md` here, **including its four dated
   corrections**; the spec is the contract and the anchors
   enforce it.
2. The core's `docs/design/gpu-device-story.md` (the `[device]`
   contract, the probe seam, the notice, the leases).
3. The core's `CLEANROOM.md`. It binds on the cluster exactly as
   at home: Madagascar is installed on Wendian and its source
   sits somewhere on that filesystem; never open it. The
   `~/CWP_CTEAM` tree may be reachable too; the audit's flagged
   files stay unread (the core's `docs/design/cwp-cteam-audit.md`
   lists them; when in doubt, read nothing there).
4. The core's `docs/phase-7-handoff.md` sect. 5, the standing
   rules (numbers through the formatter, refuse before writing,
   spec before code, DCO on every commit).

## 1. Getting set up on the node

```sh
## an interactive allocation with a card; adjust to the site.
salloc -N1 --gres=gpu:1 -t 04:00:00 -p <gpu partition>

module load cuda            # must be 12.x: the toolchain pin
                            # (core docs/design/cuda-toolchain-pin.md);
                            # cuda 13 cannot emit sm_70 for the V100s
nvcc --version && nvidia-smi -L

git clone git@github.com:gabbro-ca/gabbro-passive.git
cd gabbro-passive
git clone --branch $(cat meta/CORE_PIN) --depth 200 \
    git@github.com:gabbro-ca/gabbro.git build-core
## depth 200, not 1: the core's header module derives written and
## updated months from git log, and a shallow clone shifts them
## (the ci learned this the hard way; fetch-depth 0 is what it
## uses).

make check && make WERROR=1 && make test   # cpu: 43 anchors green
```

`make test` needs numpy; use the site's python module or a venv.
Work on a branch (`work-gpu` or similar), one branch per session,
push and merge to main after ci is green. Commit with `-s`: this
repo has no hooks, and the DCO gate checks pull requests.

## 2. The work, in order

### 2.1 Refactor to the two-backend shape, cpu anchors green

`tools/xcorr/main.c` is currently one file: parsing, validation,
the accumulation loop, the involution fill, and the output. Split
it per the device story before writing any cuda: the shared part
(parsing, validation, decon reference, the involution fill, the
output assembly and headers) stays; the accumulation becomes a
backend call. The cpu backend keeps today's exact semantics:
**`make test` must stay at 43 checks green after the refactor,
before any `.cu` exists.** The hvsr copy-paste twins are the
anti-pattern this shape exists to prevent.

### 2.2 The cuda backend

Build machinery: a `GB_WITH_CUDA=1` make path compiling the
`.cu` with nvcc and defining `GB_WITH_CUDA` for the C (which
flips `--describe`'s `cuda_built` to true; that is already
wired). Target architectures: `sm_70,sm_75,sm_80` covers the
V100, the RTX 4000, and the A100. Without `GB_WITH_CUDA` the
build must stay exactly what it is today.

The probe: implement the real `gb_device_probe` (a
`cudaGetDeviceCount` wrapper returning the count, reason "no
cuda device found" on zero) and install it into
`gbcli_device_probe` at startup under `GB_WITH_CUDA`, in the
launcher. The selection semantics, the notice, and the refusal
are already in `gbcli_device_select` and already tested; the
cuda build only supplies the probe. `CUDA_VISIBLE_DEVICES` is
respected by the runtime automatically, which is how the pool's
leases work; never enumerate around it.

The kernel, per spec sect. 7, the carried requirements from the
surviving variant: every window read once and broadcast to every
device (double-buffered host-to-device); accumulation in float32
on the device; `ngpu=0` means all visible; masters partitioned
by balanced pair count, upper triangle only when `sym` is
active, the involution fill staying on the host (it is already
host code, shared with the cpu path). Per-device inverse FFT for
`domain=time` can come via cuFFT; cuFFT is on the core PLAN's
approved list, **and a new dependency means a line appended to
the core's `docs/design/dependency-policy.md` in the same PR**.
The `pread` plus `POSIX_FADV_DONTNEED` streaming path matters
for the 150 GB case and can land after correctness; say so in
the commit if deferred.

The decon path has no symmetry shortcut and dispatches by block
role; do not "optimize" the asymmetry away. RT versus TR at one
pair is signal (spec sect. 4, and the sign rule's fixed-point
exception in correction 3).

### 2.3 A7: the agreement gate

Extend `tests/test_xcorr.py` (A7 was left as the placeholder):
over A1's fixture grid, `device=cpu` against `device=cuda` at
**rtol 1e-4 on elements with |C| above 1e-6 of the max**;
`ngpu=1` against `ngpu=2` at rtol 1e-6 (same arithmetic,
different partition); the decon-on case explicitly. Skip out
loud when no card is present (the suite must still pass on a
cpu-only machine). Wire a `make agreement` target; the ci job on
`agirard-gpu` (runner labels `[self-hosted, Linux, ...]` with
whatever label that runner carries; check the core's ci for the
label set) is wired when this merges, from the workstation if
need be.

### 2.4 The roofline baseline

On the A100, per spec sect. 6: Nsight Compute over three shapes
(pair-poor, pair-rich, window-streaming larger than device
memory). Record achieved fraction of the measured roofline per
shape **into the spec's sect. 6**, replacing the deliberately
blank target with a number chosen against the baseline, and
commit the measurement alongside. Run the same protocol on the
RTX 4000 later for the development floor. ADR 0015: this phase's
number is the correlator's own, never phase 11's 60 percent.

## 3. What not to do

- Do not touch the cpu semantics, the spec's conventions, or the
  anchors' tolerances to make agreement easier; a disagreement
  is a finding about the kernel.
- Do not read Madagascar source or the audit's flagged
  CWP_CTEAM files, anywhere, for any reason, including "just to
  check how the old kernel did it". The spec and the audit
  carry everything that was extracted; the literature route is
  the point.
- Do not add FFTW (banned) or obspy (banned); cuFFT and CUB are
  fine, with the dependency-policy line.
- Do not assume SLURM inside the tool: it runs plain on any
  machine with a card, through the local pool (the standing
  local-GPU directive). The allocation is your terminal's
  business, not the tool's.
- Known debt stays known: the core's phase 6 review sect. 6
  list, and anything here marked deferred.

## 4. When it lands

Squash-merge nothing; keep the commit story. After ci is green
on main: delete this file in the same PR or a follow-up, update
the spec's status line (cuda backend landed, A7 in ci,
baseline recorded), and leave the ellipticity tool (spec
sect. 8) as the next piece of work with its own session.
