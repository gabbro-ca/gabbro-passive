/* the hvsr tool's shared core: the plan both backends run, and the dpss tapers.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 * Updated December 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: derived from O'Connell (2026) through the maintainer's hvsr_DRHO, CC-BY-4.0, see third_party/hvsr/MANIFEST.toml
 * Algorithm:  Thomson (1982), Proc. IEEE 70(9):1055-1096; Percival
 *             and Walden (1993), sect. 7.1; Nakamura (1989), QR RTRI
 *             30(1):25-33; Allen (1978), BSSA 68(5):1521-1532;
 *             Withers and others (1998), BSSA 88(1):95-106; Konno and
 *             Ohmachi (1998), BSSA 88(1):228-241; O'Connell and Girard
 *             (2026), Seismica 5(2), doi:10.26443/seismica.v5i2.3013.
 *             Read in full, the maintainer's own programs (core audit
 *             rule 4, 2026-09-25; docs/specs/hvsr-v1.md): Mhvsr.c,
 *             Mhvsr_gpu.c and Mhvsr_env.c of hvsr_DRHO,
 *             github.com/aaronjgirard/hvsr_DRHO, with its README and
 *             the tool page beside it.
 * Attribution: the method is O'Connell, D. R. H. (2026), HVSR code for
 *             2023 Kilauea horizontal-component signal/noise assessment
 *             of a large three-component nodal array, Zenodo,
 *             doi:10.5281/zenodo.19929263, CC-BY-4.0; not fetched: it
 *             reached this port through hvsr_DRHO.
 * Modified:   stage 1 of the upstream, written anew in C and CUDA; STA/LTA rejection and a plain log-mean replace its CC-AR weighting (NOTICE).
 */
#ifndef GB_HVSR_H
#define GB_HVSR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { HVSR_NAKAMURA = 0, HVSR_GEOMEAN = 1, HVSR_RMS = 2, HVSR_MAX = 3 };

/* the receivers whose smoothing waits to be done together; see
 * hvsr_batch_new below */
typedef struct hvsr_batch hvsr_batch;

typedef struct {
    int          n1;        /* samples per window */
    int          n2;        /* receivers */
    int          n3;        /* windows */
    double       d1;        /* [s] sample interval */
    int          ntaper;    /* slepian tapers */
    int          nw;        /* time-bandwidth product */
    int          ilo;       /* first bin of the per-window ratios */
    int          nfreq;     /* bins of the ratios: every bin under kob, else the output's */
    int          olo;       /* first output bin, inside the ratios' bins */
    int          nout;      /* output bins */
    int          sta_n;     /* [samples] short-term average */
    int          lta_n;     /* [samples] long-term average */
    double       sthr;      /* reject a window above this sta/lta */
    int          nmin;      /* a receiver with fewer kept windows is zero */
    double       kob;       /* konno-ohmachi bandwidth, 0 disables */
    int          combine;   /* HVSR_* */
    const float *z;         /* [n3][n2][n1] */
    const float *h1;
    const float *h2;
    int32_t     *nonfin;    /* [n2] windows rejected for a NaN or Inf, or NULL */
    hvsr_batch  *batch;     /* receivers smoothed together, or NULL: one by one */
} hvsr_plan;

/* the tapers: ntaper rows of n samples, unit energy, eigenvalues of
 * the thomson tridiagonal matrix descending; 0 on success */
int hvsr_dpss(int n, int ntaper, int nw, double *tapers, double *eig);

/* konno-ohmachi smoothing of two rows y1, y2 given on nin bins at
 * f0 + j df, evaluated at the nout bins from index off into z1, z2:
 * every bin above zero frequency enters every sum and the weights are
 * normalised over all of them; an output bin at zero frequency, or
 * b <= 0, keeps its value. work holds 3 nin doubles. */
void hvsr_ko_smooth(const double *y1, const double *y2, int nin, double f0,
                    double df, int off, int nout, double b, double *z1,
                    double *z2, double *work);

/* the per-window ratios of one receiver on the cpu: hov is
 * [n3][nfreq][2] over the ratios' bins from ilo, the geometric mean
 * over tapers of h1/v and h2/v; 0 on success */
int hvsr_ratios_cpu(const hvsr_plan *p, const double *tapers, int ir,
                    double *hov, char *msg, size_t msgn);

/* the rest of the chain for one receiver, shared by both backends:
 * sta/lta rejection, the log-mean over kept windows, konno-ohmachi
 * over the ratios' bins cut to the output's, the combine, the log
 * std; writes the receiver's four rows of out ([4][n2][nout]),
 * kept[ir], and p->nonfin[ir] when it is set. 0 on success, -1 when
 * its scratch cannot be allocated, with nothing written. under a
 * plan that carries a batch and kob > 0, a receiver with nmin kept
 * windows gets its log std row here and its other three rows when the
 * batch is smoothed: when it fills, or at hvsr_flush */
int hvsr_finish(const hvsr_plan *p, const double *hov, int ir, float *out,
                int32_t *kept);

/* the batch (the core's issue #179): konno-ohmachi's weights depend on
 * the bins alone, so the receivers a batch holds are smoothed in one
 * pass over the weights, formed once, where hvsr_ko_smooth forms them
 * again for each receiver. the values are hvsr_ko_smooth's to the
 * bit: the same weights, and each receiver's sums taken over the bins
 * in the same order. hvsr_batch_fit is the most receivers, at most
 * n2, whose batch fits in room bytes, 0 when fewer than two do or
 * kob is 0 (one receiver gains nothing): a batch of m holds
 * 16 nfreq + 1028 bytes for each and 24 nfreq + 65536 once.
 * hvsr_batch_new is NULL when cap is under 2, kob is 0, or the batch
 * cannot be allocated; the plan then smooths one by one, which costs
 * time and nothing else. a batch serves one plan and one thread */
int         hvsr_batch_fit(const hvsr_plan *p, int64_t room);
hvsr_batch *hvsr_batch_new(const hvsr_plan *p, int cap);
void        hvsr_batch_free(hvsr_batch *b);

/* smooths and combines the receivers the plan's batch holds and
 * writes their first three rows of out; nothing when the plan has no
 * batch or the batch holds none. the caller of a backend runs it once
 * the backend has finished every receiver */
void hvsr_flush(const hvsr_plan *p, float *out);

/* the whole chain on the cpu: out is [4][n2][nout] (combined, h1/v,
 * h2/v, log std), kept is [n2]; 0 on success, else msg says why.
 * under a plan that carries a batch, the rows of the receivers it
 * still holds wait for hvsr_flush */
int hvsr_cpu_run(const hvsr_plan *p, const double *tapers, float *out,
                 int32_t *kept, char *msg, size_t msgn);

#ifdef GB_WITH_CUDA
/* the device probe main.c installs (the outside review of
 * 2026-12-01): the visible cards, or 0 with the reason when this
 * build holds no image of the kernels that device 0 runs */
int hvsr_cuda_probe(const char **reason);

/* the same on the device: the taper products and the transforms are
 * cuFFT's, batched over windows and tapers, receivers in batches that
 * fit the card; the finish is the shared one above, hvsr_flush
 * included */
int hvsr_cuda_run(const hvsr_plan *p, const double *tapers, float *out,
                  int32_t *kept, char *msg, size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif
