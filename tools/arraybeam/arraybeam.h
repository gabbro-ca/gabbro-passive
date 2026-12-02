/* the arraybeam tool's shared core: the plan both backends run.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, October 2026.
 * Updated December 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 * Algorithm:  Bartlett beam after Lacoss, Kelly and Toksoz (1969),
 *             Geophysics 34:21-38, and Rost and Thomas (2002), Rev.
 *             Geophys. 40:1008; Capon (1969), Proc. IEEE 57:1408-1418;
 *             matched field after Bucker (1976), JASA 59:368-373, and
 *             Corciulo and others (2012), Geophysics 77:KS33-KS41;
 *             slowness convention of the core's ADR 0056;
 *             docs/specs/array-beams-v1.md.
 */
#ifndef GB_ARRAYBEAM_H
#define GB_ARRAYBEAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { ARRAYBEAM_BARTLETT = 0, ARRAYBEAM_CAPON = 1 };

enum { ARRAYBEAM_PEAK_N = 6 };      /* px, py, vapp, baz, power, nlive */

typedef struct {
    int           n1;       /* samples per window */
    int           n2;       /* receivers */
    int           n3;       /* windows */
    double        d1;       /* [s] sample interval */
    int           kmin;     /* first bin kept */
    int           nk;       /* bins kept */
    double        df;       /* [Hz] bin spacing */
    int           np;       /* grid points per slowness axis, odd */
    double        pmax;     /* [s/m] the grid's half-width */
    int           whiten;   /* phase-only spectra */
    int           stack;    /* one group of every window, else one per window */
    int           est;      /* ARRAYBEAM_* */
    double        load;     /* capon's diagonal loading, of tr C / n */
    double        dmax;     /* [m] pair-distance limit, 0 for none */
    int           nref;     /* reference points */
    const double *refxy;    /* [nref][2] metres */
    double        radius;   /* [m] subarray radius, 0 for every receiver */
    int           knear;    /* subarray of the k nearest, 0 for every receiver */
    int           nmin;     /* fewer live receivers write zeros */
    int           snx, sny; /* source grid, 0 for no point-source beam */
    double        sox, soy; /* [m] its origin */
    double        sdx, sdy; /* [m] its spacing */
    const double *cf;       /* [nk] phase velocity per bin, m/s, or NULL */
    int           progress; /* report progress on stderr: 0 never, 1 lines, 2 one updating line */
    const float  *data;     /* [n3][n2][n1] */
    const double *xy;       /* [n2][2] metres */
} arraybeam_plan;

/* the groups the plan beams: one under stack, else n3 */
int arraybeam_ngroups(const arraybeam_plan *p);

/* the shared host core, called by both backends (the device story:
 * one numerical core). the CSDM of a group is [nk][n2][n2] re, im,
 * averaged over the windows both receivers are live in; cnt is
 * [n2][n2], those windows. */

/* the live flags of window w: a trace with a NaN or Inf sample, or
 * all zeros, is dead */
void arraybeam_live(const arraybeam_plan *p, int w, char *live);

/* the subarray of a reference point into sub ([n2]): every receiver,
 * those within the radius, or the k nearest (ties by index); then
 * compacted to the receivers live somewhere in the group (cnt_jj >
 * 0); returns its size, -1 out of memory */
int arraybeam_subarray(const arraybeam_plan *p, const int32_t *cnt,
                       double rx, double ry, int *sub);
int arraybeam_whole(const arraybeam_plan *p, const int32_t *cnt, int *sub);

/* the matrix the beam is a quadratic form of, compacted to the
 * subarray: [nk][ns][ns] re, im into m, with a weight per bin into
 * w and the pair mask into mask ([ns][ns], 1 where a pair enters).
 * bartlett: m is the CSDM over the entering pairs (autos and pairs
 * past dmax zero), w is one over the pair normalisation; capon: m
 * is the loaded matrix's inverse, w is n / tr C_L, mask is all one
 * off nothing. with q_k = Re(e^H m_k e) at a steering e, the beam
 * is the mean over bins of w_k q_k (bartlett) or w_k / q_k (capon).
 * returns the entering pair count
 * (0 when nothing enters), -1 when capon's factor fails, -2 out of
 * memory; nlive the subarray's receivers */
int64_t arraybeam_matrix(const arraybeam_plan *p, const double *csdm,
                         const int32_t *cnt, const int *sub, int ns,
                         double *m, double *w, char *mask, int *nlive);

/* progress on stderr under the plan's progress: beams done of total
 * (the reference points of every group, the source maps counted
 * too; the cpu counts rows of the grid as fractions of a beam), with
 * the time elapsed and an estimate of what is left; a call with done
 * at zero starts the clock */
void arraybeam_progress(const arraybeam_plan *p, double done, int64_t total);

/* the peak row of a panel ([np][np], px fastest): px, py, vapp, baz,
 * power; nlive is the caller's */
void arraybeam_peak(const arraybeam_plan *p, const float *pan, float *pk);

/* the whole chain on the cpu. panel is [nref][ngroups][np][np], px
 * fastest; peaks is [ngroups][nref][ARRAYBEAM_PEAK_N]; srcmap is
 * [ngroups][sny][snx] or NULL when the plan has no source grid.
 * nzero counts the (reference point, group) pairs written as zeros
 * for too few live receivers or no entering pair, and nzmap the
 * groups' source maps written as zeros for the same; nfact counts the
 * beams (panels and source maps) written as zeros because capon's
 * factor failed, a cause of its own (the 2026-10-15 review, M4). 0
 * on success, else msg says why */
int arraybeam_cpu_run(const arraybeam_plan *p, float *panel, float *peaks,
                      float *srcmap, int64_t *nzero, int64_t *nzmap,
                      int64_t *nfact, char *msg, size_t msgn);

#ifdef GB_WITH_CUDA
/* the device probe main.c installs (the outside review of
 * 2026-12-01): the visible cards, or 0 with the reason when this
 * build holds no image of the kernels that device 0 runs */
int arraybeam_cuda_probe(const char **reason);

/* the same on the device: the spectra (cuFFT D2Z), the CSDM
 * accumulation and the steering sums are the card's; the matrix,
 * the subarrays and the peaks are the shared host core above */
int arraybeam_cuda_run(const arraybeam_plan *p, float *panel, float *peaks,
                       float *srcmap, int64_t *nzero, int64_t *nzmap,
                       int64_t *nfact, char *msg, size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif
