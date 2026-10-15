/* the arraybeam tool's shared core: the plan both backends run.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, October 2026.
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
    const float  *data;     /* [n3][n2][n1] */
    const double *xy;       /* [n2][2] metres */
} arraybeam_plan;

/* the groups the plan beams: one under stack, else n3 */
int arraybeam_ngroups(const arraybeam_plan *p);

/* the whole chain on the cpu. panel is [nref][ngroups][np][np], px
 * fastest; peaks is [ngroups][nref][ARRAYBEAM_PEAK_N]; srcmap is
 * [ngroups][sny][snx] or NULL when the plan has no source grid.
 * nzero counts the (reference point, group) pairs written as zeros
 * for too few live receivers or no entering pair. 0 on success, else
 * msg says why */
int arraybeam_cpu_run(const arraybeam_plan *p, float *panel, float *peaks,
                      float *srcmap, int64_t *nzero, char *msg, size_t msgn);

#ifdef __cplusplus
}
#endif

#endif
