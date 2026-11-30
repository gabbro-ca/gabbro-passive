/* the fjdisp tool's shared core: the plan, the geometry, and the per-frequency solve both backends run.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, November 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: derived from fjdisp (Jeffrey Shragge), MIT, see third_party/fjdisp/MANIFEST.toml
 * Algorithm:  frequency-Bessel transform after Wang, Wu and Chen (2019),
 *             JGR Solid Earth 124(4):3708-3723, and Forbriger (2003),
 *             GJI 153(3):719-734; Cauchy-sparse IRLS after Sacchi and
 *             Ulrych (1995), Geophysics 60(4):1169-1177; translated from
 *             Shragge (2026), fjdisp v0.2.4, unpublished;
 *             docs/specs/fjdisp-v1.md.
 * Notice:     the translation carries fjdisp's MIT notice beside the
 *             Apache licence above, as REUSE.toml states for this
 *             directory, NOTICE records, and third_party/fjdisp/LICENSE.txt
 *             carries byte for byte:
 *             Copyright (c) 2026 Jeffrey Shragge, Center for Wave
 *             Phenomena, Colorado School of Mines.
 *             Permission is hereby granted, free of charge, to any
 *             person obtaining a copy of this software and associated
 *             documentation files (the "Software"), to deal in the
 *             Software without restriction, including without
 *             limitation the rights to use, copy, modify, merge,
 *             publish, distribute, sublicense, and/or sell copies of
 *             the Software, and to permit persons to whom the Software
 *             is furnished to do so, subject to the following
 *             conditions: The above copyright notice and this
 *             permission notice shall be included in all copies or
 *             substantial portions of the Software. THE SOFTWARE IS
 *             PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 *             OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 *             OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 *             NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 *             COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 *             OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
 *             OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
 *             THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *             SOFTWARE.
 */
#ifndef GB_FJDISP_H
#define GB_FJDISP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { FJ_KERNEL_BESSEL = 0, FJ_KERNEL_PLANE = 1 };
enum { FJ_SIDE_SYM = 0, FJ_SIDE_CAUSAL = 1, FJ_SIDE_ACAUSAL = 2 };
enum { FJ_AZIM_NONE = 0, FJ_AZIM_SECTOR = 1, FJ_AZIM_JOINT = 2 };
enum { FJ_METHOD_ADJ = 0, FJ_METHOD_IRLS = 1 };
enum { FJ_NORM_COL = 0, FJ_NORM_NONE = 1, FJ_NORM_GLOB = 2 };
enum { FJ_SPACE_AUTO = 0, FJ_SPACE_MODEL = 1, FJ_SPACE_DATA = 2 };
enum { FJ_NDIAG = 6 };              /* iters, dm, resid, cond, lam, sigma */
enum { FJ_MAXLOBE = 64 };

/* complex arrays are interleaved doubles, re then im, so that the c
 * core (double complex), the host side of the cuda backend and
 * cuDoubleComplex all read the same bytes. matrices are column
 * major: the operator L is [nm][N], column k at L + 2 N k, with
 * k = ib nc + ic (velocity fastest). */

typedef struct {
    /* the lag axis and the band */
    int     nt;         /* lags */
    double  o1, d1;     /* [s] first lag (negative), lag interval */
    int     nr;         /* receivers in the input and in recs= */
    int     nfft;       /* transform length, even */
    double  df;         /* [Hz] bin spacing */
    int     ilo;        /* first bin inverted */
    int     fstep;      /* bin stride */
    int     nfreq;      /* frequencies inverted */
    /* the velocity grid */
    double  vmin, dv;   /* [m/s] */
    int     nc;         /* trial velocities */
    int     ic_norm;    /* norm=col takes the column maximum below this index */
    /* the operator */
    int     kernel;     /* FJ_KERNEL_* */
    int     side;       /* FJ_SIDE_* */
    int     azim;       /* FJ_AZIM_* */
    int     ntheta;     /* sectors */
    int     nharm;      /* even harmonics of azim=joint */
    int     odd;        /* the cos, sin term of azim=joint */
    int     azfold;     /* azimuth folded modulo pi */
    double  span;       /* [rad] pi when folded, else 2 pi */
    int     nth_out;    /* output azimuths: 1 for azim=none, else ntheta */
    double  taper;      /* [s] cosine taper at the far end of the lags */
    /* the solve */
    int     method;     /* FJ_METHOD_* */
    double  lam_frac;   /* damping on the unit-column system */
    double  sig_frac;   /* cauchy scale over sqrt(mean group energy) */
    int     niter;      /* irls iterations after the least-squares start */
    double  tol;        /* stop at this relative model change */
    int     group;      /* one weight per velocity, shared over components */
    int     space;      /* FJ_SPACE_* */
    int     amodel;     /* aliased model points left out of the solve */
    double  amargin;    /* fraction of the alias limit amodel uses */
    int     unitcol;    /* display unit-column coefficients */
    int     norm;       /* FJ_NORM_* */
    /* the geometry */
    double  rmin, rmax; /* [m] */
    int     dedup;      /* merge coincident receivers */
    double  dtol;       /* [m] coincidence */
    double  lobe_frac;  /* grating-lobe threshold */
    int     naz;        /* azimuths of the alias and aperture tables */
    /* the components */
    int     na;         /* components per axis, 1 to 4 */
    int     ncomp;      /* na squared */
    int     slot[4];    /* each axis component's slot in P, Z, R, T */
    int     dotensor;   /* steering products: two components or more */
    /* what to compute */
    int     want_mask;  /* amask= */
    int     want_steer; /* ss= sl= ll= coh= */
    int     want_alias; /* the alias map: amask=, fal= or amodel=y */
    int     want_ap;    /* the aperture map: fal= */
    int     progress;   /* 0 never, 1 lines, 2 one updating line */
    int     nmaster;    /* masters, for the progress count */
} fjdisp_plan;

typedef struct {
    int     nr;         /* receivers in the input */
    int     N;          /* rows used after selection and merging */
    int    *idx;        /* [N] first input receiver of each row */
    int    *grp;        /* [nr] row of each input receiver, or -1 */
    int    *nmerge;     /* [N] input receivers merged into each row */
    double *r;          /* [N] [m] distance from the master */
    double *az;         /* [N] [rad] azimuth, clockwise from north */
    double *w;          /* [N] data weight */
    double  xm, ym;     /* [m] the master */
    double  aperture;   /* [m] largest row-to-row distance */
    double  dmin;       /* [m] smallest row-to-row distance */
    int     nb;         /* azimuth basis functions */
    int    *sec;        /* [N] sector of each row */
    double *bth;        /* [N][nb] basis value per row, nb fastest */
    int    *fold;       /* [ntheta] rows per sector */
} fjdisp_geom;

/* what one master's solve writes, float, each [nth_out][nfreq][nc]
 * per component or product; NULL where not wanted. panel is
 * [ncomp][nth_out][nfreq][nc], diag [nfreq][FJ_NDIAG]. */
typedef struct {
    float *panel;
    float *ss, *sl, *ll, *coh;
    float *amask;
    float *diag;
} fjdisp_out;

/* the backend: how L is built and the heavy products formed. the
 * cpu backend does all on the host (fjdisp_cpu.c); the cuda backend
 * builds L and forms the gram products on the card and hands them
 * back (fjdisp_cuda.cu). everything else, the solve included, is
 * the shared core below, so the two backends differ only in the
 * order of the sums in L, G, R and B.
 *
 * build  fills L ([nm][N] complex) at one angular frequency; columns
 *        whose wavenumber passes kmax (when kmax > 0) are zero.
 * gram   G = Lc^H Lc (nlive by nlive, lower triangle at least) and
 *        R = Lc^H d (nlive by ncomp), Lc the live columns idx of the
 *        L last built; d is [ncomp][N] complex.
 * bgram  B = L diag(p) L^H (N by N, lower triangle at least) of the
 *        L last built, p [nm].
 * each returns 0, or -1 with msg filled. th is the calling thread,
 * for a backend that keeps workspace per thread. */
typedef struct {
    void *ctx;
    int   parallel;     /* the frequency loop may run in threads */
    int (*build)(void *ctx, int th, double omega, double kmax, double *L,
                 char *msg, size_t msgn);
    int (*gram)(void *ctx, int th, const double *L, int nlive, const int *idx,
                const double *d, int ncomp, double *G, double *R,
                char *msg, size_t msgn);
    int (*bgram)(void *ctx, int th, const double *L, const double *p, double *B,
                 char *msg, size_t msgn);
} fjdisp_ops;

/* ---- geometry ----------------------------------------------------------- */

/* the master's geometry from recs ([nr][2], x east and y north in
 * metres): rows by distance (rmin, rmax), coincident receivers
 * merged (dedup, dtol), azimuths folded when asked, the aperture and
 * the smallest spacing over the rows, unit weights, and the azimuth
 * basis. NULL with msg filled on a refusal or out of memory. */
fjdisp_geom *fjdisp_geom_new(const fjdisp_plan *p, const double *recs,
                             int imaster, const float *wts,
                             char *msg, size_t msgn);
void fjdisp_geom_free(fjdisp_geom *g);

/* the alias-free wavenumber per azimuth (naz, clockwise from north,
 * rad/m) from the sampling function of the rows: the number of
 * grating lobes found, -1 with msg on a refusal (coincident rows)
 * or out of memory. */
int fjdisp_alias_map(const fjdisp_plan *p, const fjdisp_geom *g,
                     const double *recs, double *kmax_az,
                     char *msg, size_t msgn);

/* the aperture limit per azimuth: the half-amplitude half-width of
 * the array response's main lobe, rad/m. 0, or -1 out of memory. */
int fjdisp_aperture_map(const fjdisp_plan *p, const fjdisp_geom *g,
                        const double *recs, double *kap_az);

/* ---- the data ----------------------------------------------------------- */

/* the band of one master: slabs is [ncomp][nr][nt] float, the
 * master's lags per component in file order; D receives
 * [nfreq][ncomp][N] complex, merged rows averaged, the lag axis
 * placed on a circular buffer per side=, transformed, and weighted
 * by the row weight. 0, or -1 with msg. */
int fjdisp_spectra(const fjdisp_plan *p, const fjdisp_geom *g,
                   const float *slabs, double *D, char *msg, size_t msgn);

/* ---- the solve ---------------------------------------------------------- */

/* the host operator build: what the cpu backend's build calls */
void fjdisp_build_L(const fjdisp_plan *p, const fjdisp_geom *g, double omega,
                    double kmax, double *L);

/* the host gram products: what the cpu backend's gram and bgram call */
void fjdisp_host_gram(int N, const double *L, int nlive, const int *idx,
                      const double *d, int ncomp, double *G, double *R);
void fjdisp_host_bgram(int N, int nm, const double *L, const double *p,
                       double *B);

/* the whole of one master: the frequency loop (threaded when the
 * backend allows it and openmp is built in), the solve per
 * frequency, the reconstruction on the output azimuths, the
 * normalisation, the alias mask and the steering products. D as
 * fjdisp_spectra wrote it; kmax_az the alias table or NULL when the
 * plan wants none. 0, or -1 with msg. */
int fjdisp_master(const fjdisp_plan *p, const fjdisp_geom *g, const double *D,
                  const double *kmax_az, const fjdisp_ops *ops, int im,
                  fjdisp_out *o, char *msg, size_t msgn);

/* the threads the cpu loop will use: omp_get_max_threads(), or 1 */
int fjdisp_threads(void);

/* progress on stderr under the plan's progress: frequencies done of
 * total, time elapsed and left; a call with done at zero starts the
 * clock. at done == total the line says the total runtime. */
void fjdisp_progress(const fjdisp_plan *p, int64_t done, int64_t total);

/* ---- the backends ------------------------------------------------------- */

/* the cpu backend's ops over one master's geometry; ctx is the
 * caller's and must outlive the ops */
typedef struct {
    const fjdisp_plan *p;
    const fjdisp_geom *g;
} fjdisp_cpu_ctx;

void fjdisp_cpu_ops(fjdisp_ops *ops, fjdisp_cpu_ctx *ctx);

#ifdef GB_WITH_CUDA
/* the cuda backend: a context per master over its geometry, the ops
 * on it, and its release. NULL with msg when the card refuses. */
void *fjdisp_cuda_open(const fjdisp_plan *p, const fjdisp_geom *g,
                       char *msg, size_t msgn);
void  fjdisp_cuda_ops(fjdisp_ops *ops, void *ctx);
void  fjdisp_cuda_close(void *ctx);
#endif

#ifdef __cplusplus
}
#endif

#endif
