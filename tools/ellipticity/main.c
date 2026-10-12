/* the ellipticity tool: rayleigh-wave H/V from xcorr's rotated blocks.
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
 * Provenance: original work.
 * Algorithm:  Girard (2019), UWA PhD thesis,
 *             doi:10.26182/5d1ad35f77f01;
 *             Girard and Shragge (2020), Geophysical Prospecting
 *             68(1):293-312, doi:10.1111/1365-2478.12794;
 *             Girard and Shragge (2020), Direct migration of ambient
 *             seismic data, Geophysical Prospecting 68(1):270-292,
 *             doi:10.1111/1365-2478.12792;
 *             Girard, Shragge and Olofsson (2023), Geophysics
 *             88(1):B21-B32, doi:10.1190/geo2021-0732.1;
 *             after Issa, Lumley and Pevzner (2017), GJI 209:1622.
 */

/* docs/specs/xcorr-v1.md sect. 8, the consumer of xcorr's rotate=y
 * output: for every (frequency, master, receiver),
 *
 *     alpha = 1/2 (-i C_ZR + i C_RZ) conj(C_ZZ) / (|C_ZZ|^2 + eps Q)
 *
 * with Q the per-frequency mean of |C_ZZ|^2 over every slot, on the
 * blocks xcorr_blocks= names. side=causal or side=acausal first takes
 * the three blocks to one side of the lag axis. cpu only, until
 * profiling says otherwise. the three blocks are held in double; the
 * input is read once, front to back, so a pipe serves; nothing is
 * written until every refusal has had its turn.
 *
 * layout of the held blocks and the output, one linear rule:
 * ((master * nr) + receiver) * nfreq + frequency, the output's axis
 * order (1 = frequency, 2 = receiver, 3 = master). */

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gb/file.h"
#include "fmt.h"
#include "gbcli.h"
#include "gbutil.h"
#include "pocketfft/pocketfft.h"
#include "tools.h"

enum { SIDE_BOTH, SIDE_CAUSAL, SIDE_ACAUSAL };
enum { B_ZR, B_RZ, B_ZZ, NB_USED };

static int fail_msg(const char *msg)
{
    fprintf(stderr, "ellipticity: %s\n", msg);
    return 1;
}

/* a number for a message, through the header formatter: positional,
 * never an exponent. */
static const char *num(char *buf, double v)
{
    if (gb_fmt_double(buf, GB_NUM_MAX, v) < 0) snprintf(buf, GB_NUM_MAX, "?");
    return buf;
}

/* the keys an output handle derives for itself: its axes and its
 * binary. every other key the input carries travels, the xcorr_*
 * record among them; the block axis does not, so the output is
 * frequency, receiver, master and nothing else. */
static int is_own_key(const char *k)
{
    static const char *stems[] = { "n", "d", "o", "label", "unit" };
    size_t s;

    if (strcmp(k, "in") == 0 || strcmp(k, "esize") == 0 ||
        strcmp(k, "data_format") == 0) return 1;
    for (s = 0; s < sizeof stems / sizeof stems[0]; s++) {
        size_t n = strlen(stems[s]);

        if (strncmp(k, stems[s], n) == 0 &&
            k[n] >= '1' && k[n] <= '9' && k[n + 1] == '\0') return 1;
    }
    return 0;
}

static int copy_keys(const gb_file *in, gb_file *out, gb_error *e)
{
    int k;

    for (k = 0; k < gb_history_count(in); k++) {
        if (gb_history_add(out, gb_history_at(in, k), e) != 0) return -1;
    }
    for (k = 0; k < gb_key_count(in); k++) {
        const char *key = gb_key_at(in, k);
        const char *val;

        if (is_own_key(key) || !gb_get_string(in, key, &val)) continue;
        if (gb_put_string(out, key, val, e) != 0) return -1;
    }
    return 0;
}

/* where ZR, RZ, and ZZ sit in the comma list xcorr_blocks=, which
 * must name exactly nb blocks. returns 0, or the reason for refusing. */
static const char *find_blocks(const char *list, int nb, int at[NB_USED])
{
    static const char *want[NB_USED] = { "ZR", "RZ", "ZZ" };
    const char *p = list;
    int         n = 0;
    int         u;

    for (u = 0; u < NB_USED; u++) at[u] = -1;
    for (;;) {
        const char *q   = strchr(p, ',');
        size_t      len = q ? (size_t)(q - p) : strlen(p);

        for (u = 0; u < NB_USED; u++) {
            if (at[u] < 0 && len == strlen(want[u]) &&
                strncmp(p, want[u], len) == 0) at[u] = n;
        }
        n++;
        if (q == NULL) break;
        p = q + 1;
    }
    if (n != nb)
        return "xcorr_blocks= names a different number of blocks than "
               "the n4 axis holds";
    for (u = 0; u < NB_USED; u++) {
        if (at[u] < 0)
            return "the volume needs ZR, RZ, and ZZ in xcorr_blocks=; "
                   "correlate three or four components with rotate=y";
    }
    return NULL;
}

/* one pair's block to one side of the lag axis (spec sect. 8): the
 * inverse transform xcorr domain=time applies, with the 1/n of the
 * fft1 convention, the window, and the forward transform back, through
 * pocketfft's halfcomplex order. the causal window is one on
 * 0 < l < n/2 and a half at l = 0 and, n even, at l = n/2; the
 * acausal window is its mirror, so the two sum to one. */
static int one_side(rfft_plan plan, double *hc, double complex *c,
                    int nfreq, int ntime, int side)
{
    int f, l;

    hc[0] = creal(c[0]);
    for (f = 1; f < nfreq; f++) {
        if (2 * f == ntime) {
            hc[ntime - 1] = creal(c[f]);
        } else {
            hc[2 * f - 1] = creal(c[f]);
            hc[2 * f]     = cimag(c[f]);
        }
    }
    if (rfft_backward(plan, hc, 1.0 / ntime) != 0) return -1;
    for (l = 0; l < ntime; l++) {
        const int lag = side == SIDE_CAUSAL ? l : (ntime - l) % ntime;

        if (lag == 0 || 2 * lag == ntime) hc[l] *= 0.5;
        else if (2 * lag > ntime)         hc[l]  = 0.0;
    }
    if (rfft_forward(plan, hc, 1.0) != 0) return -1;
    c[0] = hc[0];
    for (f = 1; f < nfreq; f++) {
        if (2 * f == ntime) c[f] = hc[ntime - 1];
        else                c[f] = hc[2 * f - 1] + I * hc[2 * f];
    }
    return 0;
}

int gb_tool_ellipticity(int argc, char **argv)
{
    gb_args         a;
    gb_error        e;
    gb_file        *in   = NULL;
    gb_file        *out  = NULL;
    gb_complex     *buf  = NULL;   /* one row of nfreq, in and out   */
    double complex *blk  = NULL;   /* ZR, RZ, ZZ: [block][pair][freq] */
    double         *q    = NULL;   /* the water-level reference      */
    double         *hc   = NULL;
    rfft_plan       plan = NULL;
    const gb_tool  *self;
    const char     *sides, *list, *why, *nrm;
    double          eps;
    int             side, nfreq, nr, nm, nb, ntime = 0, rot, dec;
    int             at[NB_USED];
    int             b, u, f, rc = 0;
    int64_t         npair, p, budget, need;
    ssize_t         got;
    char            nbuf[GB_NUM_MAX];
    int             shp[4];

    gb_error_clear(&e);
    self = gb_tool_find("ellipticity");
    if (gbcli_parse(&a, self, argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail("ellipticity", &e);
    }
    if (a.describe) { gbcli_describe(self); gbcli_free(&a); return 0; }
    if (a.version) {
        printf("ellipticity %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(self, a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }

    eps   = gbcli_float(&a, "eps", 1e-4);
    sides = gbcli_str(&a, "side", "both");
    if (!(eps > 0.0)) {
        rc = fail_msg("eps= must be above zero; it is the water level "
                      "against the mean of |C_ZZ|^2");
        goto done;
    }
    if      (strcmp(sides, "both")    == 0) side = SIDE_BOTH;
    else if (strcmp(sides, "causal")  == 0) side = SIDE_CAUSAL;
    else if (strcmp(sides, "acausal") == 0) side = SIDE_ACAUSAL;
    else {
        rc = fail_msg("side= is both, causal, or acausal");
        goto done;
    }

    /* the input is xcorr's volume, and says so: complex, the block
     * names, rotated, neither deconvolved nor whitened (spec sect. 8);
     * a volume written before the rename of 2026-09-26 spells
     * norm=whiten as coherency. */
    in = gb_open_read(gbcli_input(&a, 0), &e);
    if (in == NULL) { rc = gbcli_fail("ellipticity", &e); goto done; }
    if (gb_format_get(in) != GB_NATIVE_COMPLEX) {
        rc = fail_msg("the input is not complex; ellipticity reads "
                      "xcorr's frequency-domain volume (domain=freq)");
        goto done;
    }
    if (!gb_get_string(in, "xcorr_blocks", &list)) {
        rc = fail_msg("no xcorr_blocks= in the header; the input is "
                      "xcorr's output, correlated with rotate=y");
        goto done;
    }
    if (!gb_get_int(in, "xcorr_rotate", &rot) || rot != 1) {
        rc = fail_msg("the volume was not correlated with rotate=y; "
                      "unrotated N and E blocks have no radial");
        goto done;
    }
    if (!gb_get_int(in, "xcorr_decon", &dec) || dec != 0) {
        rc = fail_msg("the volume was deconvolved (decon=y), which "
                      "turns its master-side estimate into V/H; "
                      "correlate with decon=n");
        goto done;
    }
    if (gb_get_string(in, "xcorr_norm", &nrm) &&
        (strcmp(nrm, "whiten") == 0 || strcmp(nrm, "coherency") == 0)) {
        fprintf(stderr, "ellipticity: the volume was correlated with "
                "norm=%s%s, whose per-window whitening divides out both "
                "amplitude spectra, so its blocks carry no H/V; "
                "correlate with norm=none\n", nrm,
                nrm[0] == 'c' ? " (norm=whiten's older name)" : "");
        rc = 1;
        goto done;
    }

    nfreq  = gb_axis_get(in, 1).n;
    nr     = gb_axis_get(in, 2).n;
    nm     = gb_axis_get(in, 3).n;
    nb     = gb_ndim(in) >= 4 ? gb_axis_get(in, 4).n : 1;
    npair  = (int64_t)nm * nr;
    shp[0] = nfreq;
    shp[1] = nr;
    shp[2] = nm;
    shp[3] = nb;
    /* gb_size is the core's checked product, -1 when the declared
     * shape overflows int64 (a pipe cannot be measured against it) */
    if (gb_size(in) < 0) {
        rc = fail_msg("the input's declared shape holds more elements "
                      "than int64 counts");
        goto done;
    }
    if (nfreq < 1 || nr < 1 || nm < 1 || nb < 1 ||
        gb_size(in) != gb_shape_size(shp, 4)) {
        rc = fail_msg("the input is frequency, receiver, master, block "
                      "and nothing else");
        goto done;
    }
    why = find_blocks(list, nb, at);
    if (why != NULL) { rc = fail_msg(why); goto done; }
    if (side != SIDE_BOTH &&
        (!gb_get_int(in, "fft1_n", &ntime) || ntime < 2 ||
         nfreq != ntime / 2 + 1)) {
        rc = fail_msg("side= needs a half spectrum whose length "
                      "matches its fft1_n");
        goto done;
    }
    /* the lag transform takes bin k as frequency k/(n dt); a volume
     * windowed in frequency starts elsewhere, and its bins would go to
     * lag as the wrong frequencies. */
    if (side != SIDE_BOTH && gb_axis_get(in, 1).o != 0.0) {
        fprintf(stderr, "ellipticity: side= needs the spectrum from zero "
                "frequency, but o1=%s; the lag transform would take "
                "these bins as the wrong frequencies\n",
                num(nbuf, gb_axis_get(in, 1).o));
        rc = 1;
        goto done;
    }

    /* the three blocks are held whole in double: the need is stated
     * against mem= before any allocation rather than failed in malloc
     * (the review of 2026-10-10, G12) */
    budget = gbcli_mem_budget(&a, "ellipticity");
    if (budget < 0) { rc = 1; goto done; }
    need = NB_USED * npair * nfreq * (int64_t)sizeof *blk;
    if (need > budget) {
        fprintf(stderr, "ellipticity: the ZR, RZ and ZZ blocks held in "
                "double need %.1f GB of host memory, past the %.1f GB mem= "
                "allows; correlate fewer masters= at once, or raise mem=\n",
                (double)need / 1073741824.0, (double)budget / 1073741824.0);
        rc = 1;
        goto done;
    }

    /* the three blocks, read once in file order; the others pass. */
    blk = malloc((size_t)(NB_USED * npair * nfreq) * sizeof *blk);
    buf = malloc((size_t)nfreq * sizeof *buf);
    q   = calloc((size_t)nfreq, sizeof *q);
    if (blk == NULL || buf == NULL || q == NULL) {
        rc = fail_msg("out of memory");
        goto done;
    }
    for (b = 0; b < nb; b++) {
        int use = -1;

        for (u = 0; u < NB_USED; u++) {
            if (at[u] == b) use = u;
        }
        for (p = 0; p < npair; p++) {
            double complex *dst;

            got = gb_read_complex(in, buf, (size_t)nfreq, &e);
            if (got < (ssize_t)nfreq) {
                rc = got < 0 ? gbcli_fail("ellipticity", &e)
                             : fail_msg("the input ended early");
                goto done;
            }
            if (use < 0) continue;
            dst = blk + ((int64_t)use * npair + p) * nfreq;
            for (f = 0; f < nfreq; f++)
                dst[f] = buf[f].re + I * (double)buf[f].im;
        }
    }

    if (side != SIDE_BOTH) {
        hc   = malloc((size_t)ntime * sizeof *hc);
        plan = make_rfft_plan((size_t)ntime);
        if (hc == NULL || plan == NULL) {
            rc = fail_msg("out of memory");
            goto done;
        }
        for (p = 0; p < NB_USED * npair; p++) {
            if (one_side(plan, hc, blk + p * nfreq, nfreq, ntime,
                         side) != 0) {
                rc = fail_msg("the lag transform failed (out of memory)");
                goto done;
            }
        }
    }

    /* the water-level reference, over every (master, receiver) slot. */
    for (p = 0; p < npair; p++) {
        const double complex *zz = blk + ((int64_t)B_ZZ * npair + p) * nfreq;

        for (f = 0; f < nfreq; f++)
            q[f] += creal(zz[f]) * creal(zz[f]) + cimag(zz[f]) * cimag(zz[f]);
    }
    for (f = 0; f < nfreq; f++) q[f] /= (double)npair;

    out = gb_open_write(gbcli_output(&a, 1), &e);
    if (out == NULL) { rc = gbcli_fail("ellipticity", &e); goto done; }
    if (gbcli_stamp(out, self, &a, 1, &e) != 0 ||
        copy_keys(in, out, &e) != 0 ||
        gb_format_set(out, GB_NATIVE_COMPLEX, &e) != 0 ||
        gb_axis_set(out, 1, gb_axis_get(in, 1), &e) != 0 ||
        gb_axis_set(out, 2, gb_axis_get(in, 2), &e) != 0 ||
        gb_axis_set(out, 3, gb_axis_get(in, 3), &e) != 0 ||
        gb_put_float(out, "ellipticity_eps", eps, &e) != 0 ||
        gb_put_string(out, "ellipticity_side", sides, &e) != 0) {
        rc = gbcli_fail("ellipticity", &e);
        goto done;
    }

    /* alpha; where Q vanishes every |C_ZZ| does, and alpha is zero. */
    for (p = 0; p < npair; p++) {
        const double complex *zr = blk + ((int64_t)B_ZR * npair + p) * nfreq;
        const double complex *rz = blk + ((int64_t)B_RZ * npair + p) * nfreq;
        const double complex *zz = blk + ((int64_t)B_ZZ * npair + p) * nfreq;

        for (f = 0; f < nfreq; f++) {
            const double   pw  = creal(zz[f]) * creal(zz[f]) +
                                 cimag(zz[f]) * cimag(zz[f]);
            const double   den = pw + eps * q[f];
            double complex al  = 0.0;

            if (den > 0.0)
                al = 0.5 * (-I * zr[f] + I * rz[f]) * conj(zz[f]) / den;
            buf[f].re = (float)creal(al);
            buf[f].im = (float)cimag(al);
        }
        if (gb_write_complex(out, buf, (size_t)nfreq, &e) < 0) {
            rc = gbcli_fail("ellipticity", &e);
            goto done;
        }
    }

done:
    free(buf);
    free(blk);
    free(q);
    free(hc);
    if (plan) destroy_rfft_plan(plan);
    gb_close(in, &e);
    if (gb_close(out, &e) != 0 && rc == 0)
        rc = gbcli_fail("ellipticity", &e);
    gbcli_free(&a);
    return rc;
}
