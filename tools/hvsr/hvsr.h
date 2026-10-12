/* the hvsr tool's shared core: the plan both backends run, and the dpss tapers.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 * Updated October 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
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
 * its scratch cannot be allocated, with nothing written */
int hvsr_finish(const hvsr_plan *p, const double *hov, int ir, float *out,
                int32_t *kept);

/* the whole chain on the cpu: out is [4][n2][nout] (combined, h1/v,
 * h2/v, log std), kept is [n2]; 0 on success, else msg says why */
int hvsr_cpu_run(const hvsr_plan *p, const double *tapers, float *out,
                 int32_t *kept, char *msg, size_t msgn);

#ifdef GB_WITH_CUDA
/* the same on the device: the taper products and the transforms are
 * cuFFT's, batched over windows and tapers, receivers in batches that
 * fit the card; the finish is the shared one above */
int hvsr_cuda_run(const hvsr_plan *p, const double *tapers, float *out,
                  int32_t *kept, char *msg, size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif
