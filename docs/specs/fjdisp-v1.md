# Frequency-Bessel dispersion panels on a scattered cloud: spec, v1

Updated 2026-11-16 20:49 MST

**Status: spec, written 2026-11-16 20:10 MST, before the code of the
same session**, per the spec-before-code rule; the cpu tool, its
anchors, the cuda backend and the manual follow in the same branch.
*Amended 2026-11-16 20:49 MST: the cpu anchors F1 to F7 pass on the Mac (clang,
one thread) and on Wendian (gcc 12, `WERROR=1`, eight threads), and
F8 on a V100 (g002, job 3798678): 257 checks, 0 failed, with the
other three suites' agreement gates passing beside it.* The tool is a translation, not a reimplementation: Jeffrey Shragge's
fjdisp v0.2.4 (`github.com/jshragge/fjdisp`, commit `d3e5e62`, MIT),
whose author agreed to the port (relayed by the maintainer,
2026-11-16), carried into this sibling under the core's ADR 0043 (a
permissively licensed program as the basis of a derived tool) with
`third_party/fjdisp/MANIFEST.toml` as its record. Sources: the
upstream's two sources, read in full (`src/fjdisp_core.c`,
`src/Mfjdisp.cu`), its README and CHANGELOG; the maintainer's Kilauea
chains that ran it (for the parameters used); and the papers of sect.
7, each checked against its DOI. Clean room: the upstream is a
program written against the madagascar api, and only its own files
were opened; no madagascar library, header, build framework or
selfdoc was, and every call into that api is replaced (sect. 5).

## 1. One tool, what it is, and where it sits

`fjdisp` makes a dispersion panel per master from the correlations of
one master with every receiver of an irregular array, the transform
of Wang and others (2019) of the wavefield of Forbriger (2003), solved
as an inverse problem rather than read off the adjoint. It is the
step the Kilauea papers ran for the array-scale dispersion of the
fundamental and first higher Rayleigh mode (the separated-mode
gathers of the part 2 paper, comps=Z, damped least squares; and the
three-component cloud of the 2023 array, comps=ZRT, with the
steering products). It belongs in the sibling, not the core, because
it carries a cuda backend (ADR 0014, ADR 0015, the core's
`docs/design/gpu-device-story.md`): one `tool.toml`, a cpu backend
that is the reference, the device's backend beside it, and the
agreement gate F8.

The core's `dispersion` (the phase shift of Park and others, 1998) is
a different transform of a different input (an offset-sorted line
gather, one velocity per column from a plane-wave stack); this tool
takes the master-receiver correlations of a two-dimensional cloud,
models the cylindrical wave, and solves for the panel.

## 2. The method, in equations

### 2.1 The lags and their spectra

For receiver $j$ of master $m$ and components $(a, b)$, the lag series
$C_j(t)$ (lags of both signs, $o_1 < 0$) is placed on a circular
buffer of $n_\text{fft}$ samples (the power of two at or above $n_1$
unless given): lag zero at sample 0, positive lags after it, negative
lags at the end. `side=sym` keeps both; `side=causal` the positive
lags and `side=acausal` the negative ones time-reversed, each with
the zero lag halved. A cosine taper of `taper=` seconds runs to zero
at the far end of the shorter side. The forward transform
($e^{-i\omega t}$) gives $d_j(\omega)$ at the bins
$\lceil f_\text{min}/\Delta f \rceil$ (at least 1) to
$\lfloor f_\text{max}/\Delta f \rfloor$ (at most Nyquist), every
`fstep`-th. Receivers nearer the master than `rmin` or farther than
`rmax` are dropped; receivers within `dtol` of an earlier kept one
are averaged into its row ($N$ rows). A row weight $w_j$ (`wts=`,
averaged over merged receivers, else 1) multiplies $d_j$.

### 2.2 The operator

With $r_j$ and $\theta_j$ the row's distance and azimuth from the
master (clockwise from north, folded modulo $\pi$ under `azfold`), the
trial velocities $c_k = v_\text{min} + k\,\Delta v$, and an azimuth
basis $B_\beta(\theta)$ (1 under `azim=none`; sector indicators under
`sector`; $1, \cos 2h\theta, \sin 2h\theta$ for $h \le$ `nharm`, with
$\cos\theta, \sin\theta$ under `odd`, under `joint`),

$$L_{j,(\beta,k)} = K\!\left(\frac{\omega r_j}{c_k}\right) B_\beta(\theta_j)\, w_j,$$

$K(x) = J_0(x)$ for `side=sym` and $H_0^{(2)}(x) = J_0(x) - i Y_0(x)$
for one side (the acausal side is time-reversed onto positive lags,
so it takes the same kernel); `kernel=plane` takes $\cos x$ and
$e^{-ix}$. Under `amodel=y` the columns with
$\omega / c_k > \text{amargin}\cdot\min_\theta k_\text{alias}(\theta)$
are zero and leave the solve.

### 2.3 The solves

`method=adj` writes the cosine similarity
$m_k = L_k^H d / \lVert L_k \rVert$ (dividing by
$\lVert L_k\rVert^2$ instead would lean ridges to low velocity, as
$\lVert L_k \rVert$ of a $J_0$ column falls as $k^{-1/2}$).

`method=irls` works on unit-column coefficients
$m'_k = \lVert L_k \rVert m_k$. With $p_k$ a positive weight per
column, the damped solve is

$$m = P L^H \left(L P L^H + \lambda I\right)^{-1} d
    = \left(L^H L + \lambda P^{-1}\right)^{-1} L^H d ,$$

$P = \text{diag}(p)$, $\lambda$ = `lam_frac`; the left form is the data
space ($N$ by $N$), the right the model space (live columns squared),
equal by the push-through identity, and `space=auto` takes model
space when the live columns are no more than $N$. The start is damped
least squares on unit columns, $p_k = 1/\lVert L_k\rVert^2$
(`niter=0` stops here). Its group energy
$g_k = \sum_{a,b,\beta} \lVert L_k \rVert^2 |m_{k}|^2$ (summed over
components and basis under `group=y`, per component otherwise) sets
the Cauchy scale $\sigma^2 = \text{sig\_frac}^2\,\bar g$, $\bar g$
the mean over live groups; then up to `niter` solves with

$$p_k = \frac{\sigma^2 + g_k}{\sigma^2 \lVert L_k \rVert^2},$$

the minimiser of $\lVert Lm - d\rVert^2 + \lambda\sigma^2 \sum_k
\ln(1 + g_k/\sigma^2)$ by reweighting (Sacchi and Ulrych 1995), stop
when $\lVert m - m_\text{old}\rVert / \lVert m \rVert <$ `tol`. The
displayed coefficient is $m'_k$ (`unitcol=y`) or $m_k$. `diag=` writes
the iterations, the last relative change, $\lVert Lm - d\rVert /
\lVert d \rVert$, the squared ratio of the largest to the smallest
Cholesky pivot, $\lambda$ and $\sigma$.

### 2.4 The panel, the steering and the limits

The model is evaluated at the output azimuths (sector centres) and its
modulus written per component; `norm=col` divides each component's
column by its maximum over velocities at or below `cnorm` (all at 0),
`norm=glob` each component by its maximum over the panel. With two or
more components the $4\times 4$ tensor $M$ in (P, Z, R, T) order (an
absent component a zero row and column) gives
$ss = \sigma_1(M_{PZR})$, $ll = |M_{TT}|$,
$sl = \big(\tfrac12 \sum_{a<3} |M_{aT}|^2 + |M_{Ta}|^2\big)^{1/2}$ and
$coh = \sigma_1(M)^2 / \lVert M \rVert_F^2$, before the panel's
normalisation; `norm=col` then divides $ss, sl, ll$ by one maximum of
$ss$ per frequency.

The alias limit (`fal=` row 0) is read from the sampling function
$S(\mathbf k) = |\sum_j e^{i\mathbf k\cdot\mathbf x_j}| / N$ on a grid
reaching $1.3 \cdot 2\pi / d_\text{min}$: its local maxima above
`lobe_frac` outside $6 \cdot 2\pi / D$ ($D$ the aperture) are grating
lobes $\mathbf G$, and along azimuth $\hat{\mathbf u}$ a wavenumber is
alias-free while $k < \min |\mathbf G|^2 / (2\,\mathbf G \cdot
\hat{\mathbf u})$ over the lobes with $\mathbf G\cdot\hat{\mathbf u} >
0$, else $\pi / d_\text{min}$. The aperture limit (row 1) is the
wavenumber at which $S(k\hat{\mathbf u})$ first falls below one half,
scanned at $2\pi/(40 D)$ to 16 main-lobe widths and interpolated.
`amask=` is 1 where $\omega / c \le k_\text{alias}$ (the minimum over
azimuth under `azim=none`, the sector's under a basis).

## 3. Interface

`gbfjdisp recs=recs.rsf [params] in.rsf out.rsf`; the manual
(`docs/tools/fjdisp.md`, generated from `tools/fjdisp/tool.toml`)
states every parameter. The input is lags, receivers, masters and
the two component axes ($n_4 = n_5 \le 4$), float; the output is
velocity, frequency, azimuth, the component axes and the masters,
named and with units. The original's parameters map one to one but
for these:

| original | here | why |
|---|---|---|
| `pos=` | `recs=` | the sibling's name for receiver coordinates (xcorr, arraybeam) |
| `gpu=y`, `gpuid=` | `device=cuda`, the pool's `CUDA_VISIBLE_DEVICES` | the device story |
| `thread=blas\|omp` | `OMP_NUM_THREADS` | one threading model, frequencies over threads (ADR 0018) |
| `verb=y` | `verbose=y` | the universal flag |
| `azfold=` (bool) | `azfold=auto\|y\|n` | its default depends on `side=`, which a bool cannot say |
| `pol=` | not carried | sect. 5 |

## 4. Verification

Synthetic fixtures only (`tests/test_fjdisp.py`); every synthetic is a
band-limited sum of $a(\omega)\,J_0(\omega r / c(\omega))\cos\omega t$,
$J_0$ by Gauss-Legendre quadrature of its integral form, so numpy
alone makes and checks it.

- **F1, the equations.** The panel and the diagnostics against a numpy
  construction of sect. 2 (the lag placement, the transform, the
  operator, the solve in data space by `numpy.linalg.solve`, the
  reweighting, the normalisation) on clouds smaller and larger than
  the velocity grid, damped and Cauchy, `group=n`, the adjoint and the
  plane kernel: to 2e-6 (float output). `space=model` and `space=data`
  agree to 1e-5.
- **F2, two modes of known dispersion.** A fundamental and a first
  higher mode on a 150-receiver, 3 km cloud: at 0.9 to 2.2 Hz, where
  both lie below the aperture curve $c = 2\pi f / (4 k_\text{ap})$, the
  strongest ridges are the two modes, the fundamental to 2 per cent
  and the higher mode to 4 (damped from 0.9 Hz, Cauchy-sparse from
  1.3 Hz, where its sparsity first admits the weaker mode; the adjoint
  to 5 per cent from 1.0 Hz, its ridges as wide as the array's
  response).
- **F3, steering.** A three-component tensor, Rayleigh on the
  sagittal block and Love on T-T at another law: $ss$ peaks on the
  Rayleigh law and $ll$ on the Love law to 2 and 3 per cent (one
  grid step), and $ss, sl, ll$ match numpy's eigenvalue construction to
  1e-5, $coh$ to 1e-4 where the tensor carries a per cent of its
  column.
- **F4, the limits.** A square lattice of spacing $a$ and side $M a$,
  master at its centre: the alias limit is $\pi/a$ and the aperture
  limit $3.791/(Ma)$ (the half-amplitude half-width of the Dirichlet
  kernel) along the lattice axes, to 3 per cent; `amask=` marks
  exactly the cells inside the limit.
- **F5, masters and geometry.** Two masters of one input file through
  `master=` equal the two single-master runs bit for bit; `wts=`
  reaches the solve; `geom=` drops the master and the receivers past
  `rmax=` and merges a coincident pair; `fold=` counts the rows.
- **F6, refusals**, before any output exists: a tensor that is not
  square, `recs=` of the wrong length, `comps=` that misnames, steering
  products of one component, an empty band or velocity grid, `odd=y`
  on folded azimuths, a master outside the receivers, too few rows, a
  `mem=` too small, and several masters from a pipe.
- **F7, threads.** The same bytes at one and three threads (the core's
  ADR 0018).
- **F8, the agreement gate.** `device=cuda` against `device=cpu` to
  1e-4 of each output's scale: model and data space, damped and
  Cauchy, `group=n`, the adjoint, a sector basis on one side,
  `amodel=y` with `amask=`, and the steering products of a
  three-component tensor; the refusals of the device story where no
  card is.

**Parity with the original (outside ci, as the core's PLAN sect. 5.5
asks of any black-box comparison).** The original v0.2.4 binary was
run as a black box on the same synthetic inputs as the port, on the
maintainer's Mac on 2026-11-16, in ten configurations: comps=Z model
and data space, damped, Cauchy and adjoint, `fstep=2`, `rmax=`; a
two-master ZRT tensor with `wts=` and the four steering products;
PZRT under `group=n norm=glob`; a sector basis on the causal side; a
joint basis with `odd=y` on the acausal side under the plane kernel
with `cnorm=` and `unitcol=n`; and `amodel=y amargin=0.9` with
`nfft=` and `taper=`. Every panel agrees to 5e-6 of its scale, and
`ss`, `sl`, `ll` and `diag=` to 5e-6; `fal=`, `amask=`, `geom=` and
`fold=` are identical; `coh` agrees to 4e-5, its largest differences
at cells whose tensor is below 1e-3 of the column maximum, where the
ratio inherits the original's single-precision transform. The
remaining difference is that transform: the original's is in single
precision, ours in double.

At the Kilauea scale (1812 stations on a 13 km disk, 381 velocities,
74 frequencies, damped least squares with `fal=`, the c13 command
line) on a Wendian V100 node with eight threads, the port is within
5.5e-6 of the original, its cuda and cpu backends write the same
float32 panel, and one master takes 13 s (cuda) and 14 s (cpu)
against the original's 124 s (`gpu=y`) and 133 s (blas): the time of
both is mostly the alias map, which the original computes on one
thread and the port over the frequency loop's threads. On six of the
real c13 gathers (the maintainer's data, in scratch, never
committed), through the Kilauea flow: five panels within 3.4e-6 of
the original's, `fal=` and `geom=` identical, and the mode1 part of
master 349 within 6.8e-4 at seven of 74 frequencies where that part
is empty (its spectrum 0.2 to 1.5 per cent of its peak), the same
single against double precision transform; no column's maximum moves
in any of the 444 columns.

## 5. What changed in translation

- The blas and lapack calls (`zherk`, `zgemm`, `zpotrf`, `zpotrs`,
  `zheev`) are loops of our own: a left-looking complex Cholesky, its
  two triangular solves, the gram products, and the steering's
  largest eigenvalue by cyclic Jacobi rotations of the real symmetric
  form $\begin{pmatrix} A & -B \\ B & A\end{pmatrix}$ of the
  Hermitian $A + iB$. No new dependency.
- The lag transform is the core's pocketfft in double, where the
  original's was in single precision.
- Errors are returned and refused before output, never exited on;
  `odd=y` with folded azimuths is refused, where the original warned
  and turned it off; `fmax=` equal to `fmin=` is allowed, as there.
- The principal polarization vector (`pol=`) is not carried: its phase
  is the eigensolver's convention, so no two implementations agree on
  it, and no chain of the maintainer's used it.
- The alias map is computed only when `amask=`, `fal=` or `amodel=y`
  needs it, the aperture map only for `fal=`; the outputs are
  unchanged by it.
- The cuda path. The original ran the operator, the adjoint and the
  model-space solve on the card (cublas, cusolver) and refused data
  space. Here the card builds the operator and forms the products
  that cost $N$ times the model columns squared (the model-space gram
  and right-hand sides, the data-space $L P L^H$) by tiled kernels of
  our own in double, and hands them back; the Cholesky, the
  reweighting, the steering and the limits run on the host in the
  shared core, so the backends differ only in the order of those sums
  and data space runs on the card too.

## 6. Decisions taken here, and what is flagged

1. **The licence of the two sources (flagged, blocks merge).** At
   `d3e5e62` the repository's `LICENSE` is MIT, copyright Jeffrey
   Shragge, and its README says the sources are MIT; but
   `src/fjdisp_core.c` still carries a GPL-2.0-or-later notice and a
   Colorado School of Mines copyright line in its header, and
   `src/Mfjdisp.cu` the same copyright line, the madagascar program
   boilerplate the core's audit found throughout that tree. The MIT
   `LICENSE` was added in that commit. The core's `CLEANROOM.md`
   sect. 6 asks that an ambiguous licence stop the merge until it is
   settled: the author's written word that the MIT grant covers both
   files and names the holder (his, or the School's), or the two
   headers corrected upstream. The branch is a draft until then.
2. **`AUTHORS` is unchanged.** It lists the holders of "The gabbro
   authors" and is kept equal to the core's; Shragge is credited as
   the core's seislib precedent credits Magrini: `NOTICE`, the
   manifest, `REUSE.toml`, every header's notice, and the manual's
   references.
3. **The authorship offer (ADR 0036).** A `Provenance:` line names an
   external author, which triggers an offer, but Shragge is a
   maintainer of the project (the core's ADR 0005), whose own work
   triggers none. The maintainer to rule.
4. **The alias limit of a dense random cloud** falls back to
   $\pi / d_\text{min}$, set by the closest pair, when no grating lobe
   passes `lobe_frac` (the Kilauea chain's README found 5.4 m against
   a 123 m median spacing). Carried as the original computes it;
   worth the author's view before the papers quote it.
5. **The data-space solve of a large cloud** factors an $N$ by $N$
   matrix on the host; at $N = 1812$ under a sector basis that is
   seconds per frequency. The Kilauea runs are model space.

## 7. Papers

- Wang, J., Wu, G., and Chen, X., 2019, Frequency-Bessel transform
  method for effective imaging of higher-mode Rayleigh dispersion
  curves from ambient seismic noise data: Journal of Geophysical
  Research: Solid Earth, 124(4), 3708-3723, doi:10.1029/2018JB016595.
- Forbriger, T., 2003, Inversion of shallow-seismic wavefields: I.
  Wavefield transformation: Geophysical Journal International, 153(3),
  719-734, doi:10.1046/j.1365-246X.2003.01929.x.
- Sacchi, M. D., and Ulrych, T. J., 1995, High-resolution velocity
  gathers and offset space reconstruction: Geophysics, 60(4),
  1169-1177, doi:10.1190/1.1443845.
- Shragge, J., 2026, fjdisp, version 0.2.4: unpublished software,
  Center for Wave Phenomena, Colorado School of Mines, MIT licence.
