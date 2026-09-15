/* the xcorr tool: the cpu backend of the stack.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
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
 * Provenance: original work.
 * Algorithm:  Girard (2019), UWA PhD thesis,
 *             doi:10.26182/5d1ad35f77f01;
 *             Girard and Shragge (2020), Geophysical Prospecting
 *             68(1):293-312, doi:10.1111/1365-2478.12794;
 *             Girard (2020), Geophysical Prospecting 68,
 *             doi:10.1111/1365-2478.12792;
 *             Girard, Shragge and Olofsson (2023), Geophysics
 *             88(1):B21-B32, doi:10.1190/geo2021-0732.1;
 *             after Issa, Lumley and Pevzner (2017), GJI 209:1622.
 */

/* the reference the cpu/gpu agreement gate holds the cuda backend to,
 * and the path a machine without a card runs. accumulation is double
 * throughout (the spec's rtol 1e-6 against numpy rests on it). */

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xcorr.h"

/* rotated component c of station s at pair angle theta, from the raw
 * spectra of that station: R = E cos + N sin, T = -E sin + N cos
 * (radial points master to receiver, transverse 90 degrees
 * counterclockwise from above), Z and P untouched. with rotate=n the
 * raw component passes through. raw[c] points at the station's
 * spectrum for component c. */
static double complex comp_at(const gb_complex **raw, int64_t at,
                              int c, int rotate, double cth, double sth)
{
    double complex n, e;

    if (!rotate || c >= 2) {
        const gb_complex v = raw[c][at];

        return v.re + v.im * I;
    }
    n = raw[0][at].re + raw[0][at].im * I;
    e = raw[1][at].re + raw[1][at].im * I;
    return (c == 0) ? e * cth + n * sth
                    : n * cth - e * sth;
}

int xcorr_cpu_run(const xcorr_plan *p, double *accd, float *rmscurve,
                  char *msg, size_t msgn)
{
    double complex *acc     = (double complex *)accd;
    const int       ncomp   = p->ncomp;
    const int       nfreq   = p->nfreq;
    const int       nr      = p->nr;
    const int       nm      = p->nm;
    const int       nblocks = ncomp * ncomp;
    const int64_t   slabn   = (int64_t)nfreq * nr;
    gb_complex     *slab;
    int             w, mi, r, b, f, c, i, j;

    slab = malloc((size_t)(slabn * ncomp) * sizeof *slab);
    if (slab == NULL) {
        snprintf(msg, msgn, "out of memory");
        return -1;
    }

    /* the stack. per window: read one slab per component, then for
     * every (master, receiver) pair and block accumulate
     * X_i,m conj(X_j,r), rotated per pair when asked, divided by the
     * master's power plus the water level when asked. under the
     * shortcut only the pairs r >= m are computed here; the rest are
     * filled by the involution in main.c. */
    for (w = 0; w < p->nwin; w++) {
        const gb_complex *raw[4];

        if (p->read(p->ctx, w, slab) != 0) {
            snprintf(msg, msgn, "reading window %d failed", w);
            free(slab);
            return -1;
        }
        for (c = 0; c < ncomp; c++) raw[c] = slab + (int64_t)c * slabn;

        for (mi = 0; mi < nm; mi++) {
            const int m  = p->masters[mi];
            const int r0 = p->sym_on ? m : 0;

            for (r = r0; r < nr; r++) {
                double cth = 1.0, sth = 0.0;

                if (p->rotate) {
                    const double th = xcorr_pair_angle(p, m, r);

                    cth = cos(th);
                    sth = sin(th);
                }
                for (b = 0; b < nblocks; b++) {
                    double complex *dst = acc +
                        (((int64_t)b * nm + mi) * nr + r) * nfreq;

                    i = b / ncomp;
                    j = b % ncomp;
                    for (f = 0; f < nfreq; f++) {
                        const int64_t fm = (int64_t)m * nfreq + f;
                        const int64_t fr = (int64_t)r * nfreq + f;
                        double complex xm =
                            comp_at(raw, fm, i, p->rotate, cth, sth);
                        double complex xr =
                            comp_at(raw, fr, j, p->rotate, cth, sth);
                        double complex v = xm * conj(xr);

                        if (p->decon) {
                            double pw = creal(xm) * creal(xm) +
                                        cimag(xm) * cimag(xm);

                            v /= pw + p->eps * p->pref[i * nfreq + f];
                        }
                        dst[f] += v;
                    }
                }
            }
        }

        /* the convergence curve (spec sect. 5): the running
         * Frobenius norm of the stacked single-component (or ZZ)
         * block over every pair and frequency, divided by the
         * window count. under the shortcut the missing half mirrors
         * the computed half in magnitude, so off-diagonal pairs
         * count twice. */
        if (p->rms) {
            const int zc = ncomp == 1 ? 0 : 2;
            const int zb = zc * ncomp + zc;
            double    ss = 0.0;

            for (mi = 0; mi < nm; mi++) {
                for (r = p->sym_on ? p->masters[mi] : 0; r < nr; r++) {
                    const double complex *src = acc +
                        (((int64_t)zb * nm + mi) * nr + r) * nfreq;
                    double rowss = 0.0;

                    for (f = 0; f < nfreq; f++)
                        rowss += creal(src[f]) * creal(src[f]) +
                                 cimag(src[f]) * cimag(src[f]);
                    ss += (p->sym_on && r != p->masters[mi]) ? 2.0 * rowss
                                                             : rowss;
                }
            }
            rmscurve[w] = (float)(sqrt(ss) / (double)(w + 1));
        }
    }

    free(slab);
    return 0;
}
