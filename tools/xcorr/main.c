/* the xcorr tool: ambient-noise cross-correlation, stacked over windows.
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

/* the cpu backend of docs/specs/xcorr-v1.md: the reference the
 * cpu/gpu agreement gate holds the cuda backend to, and the path a
 * machine without a card runs. accumulation is double throughout
 * (the spec's rtol 1e-6 against numpy rests on it); the output is
 * float32/complex64 like the inputs.
 *
 * layout of the accumulator and the output, one linear rule:
 * ((block * nm + master) * nr + receiver) * nfreq + frequency,
 * which is exactly the output's axis order (1 = frequency or lag,
 * 2 = receiver, 3 = master, 4 = block). */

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

#define PI 3.14159265358979323846

static int fail_msg(const char *msg)
{
    fprintf(stderr, "xcorr: %s\n", msg);
    return 1;
}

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

/* the involution's sign: (-1)^h with h the count of horizontal
 * components in the block, only under rotation (the station swap
 * turns the pair azimuth by 180 degrees; see the spec's sect. 4). */
static double swap_sign(int rotate, int ci, int cj)
{
    int h;

    if (!rotate) return 1.0;
    h = (ci < 2) + (cj < 2);
    return (h % 2 == 0) ? 1.0 : -1.0;
}

static const char *comp_name(int c, int rotate, int ncomp)
{
    static const char *raw[] = { "N", "E", "Z", "P" };
    static const char *rot[] = { "R", "T", "Z", "P" };

    if (ncomp == 1) return "";
    return rotate ? rot[c] : raw[c];
}

int gb_tool_xcorr(int argc, char **argv)
{
    gb_args         a;
    gb_error        e;
    gb_device       dev;
    gb_file        *in[4]  = { NULL, NULL, NULL, NULL };
    gb_file        *rf     = NULL;
    gb_file        *mf     = NULL;
    gb_file        *out    = NULL;
    gb_file        *rout   = NULL;
    gb_complex     *slab   = NULL;   /* one window, every component  */
    double complex *acc    = NULL;
    double         *pref   = NULL;   /* decon reference, [comp][freq] */
    float          *coords = NULL;
    int32_t        *masters = NULL;
    float          *rmscurve = NULL;
    gb_complex     *cout   = NULL;
    float          *fout   = NULL;
    double         *hc     = NULL;
    rfft_plan       plan   = NULL;
    gb_axis         ax1, ax2, axm, axb;
    const gb_tool  *self;
    char            blocks[64];
    int             ncomp, nfreq, nr, nwin, nm, nblocks;
    int             rotate, decon, sym, rms, timedom, full_masters;
    int             sym_on, ntime = 0, nlag = 0, lmax = 0;
    double          eps, dth, maxlag, dt = 0.0;
    int64_t         slabn, accn, at;
    int             c, i, j, b, f, w, r, mi, rc = 0;
    ssize_t         got;

    gb_error_clear(&e);
    self = gb_tool_find("xcorr");
    if (gbcli_parse(&a, self, argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail("xcorr", &e);
    }
    if (a.describe) { gbcli_describe(self); gbcli_free(&a); return 0; }
    if (a.version) {
        printf("xcorr %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(self, a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }
    if (gbcli_device_select(&a, &dev) != 0) {
        gbcli_free(&a);
        return 1;
    }
    /* dev is GB_DEVICE_CPU until the cuda backend lands; the
     * selection above already carries the fallback notice and the
     * device=cuda refusal, so nothing here inspects it yet. */
    (void)dev;

    /* every positional is a component cube, the core's grammar for
     * variable-input tools (cat, add): the output is out=, -o, or
     * stdout, never a positional. */
    ncomp = gbcli_ninput(&a);
    if (ncomp != 1 && ncomp != 3 && ncomp != 4) {
        rc = fail_msg("one, three (N E Z), or four (N E Z P) input "
                      "cubes; the component count is the input count");
        goto done;
    }
    nblocks = ncomp * ncomp;

    for (c = 0; c < ncomp; c++) {
        in[c] = gb_open_read(gbcli_input(&a, c), &e);
        if (in[c] == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        if (gb_format_get(in[c]) != GB_NATIVE_COMPLEX) {
            rc = fail_msg("the inputs are not complex windowed "
                          "spectra; run fft1 over the windows first");
            goto done;
        }
    }

    ax1   = gb_axis_get(in[0], 1);
    ax2   = gb_axis_get(in[0], 2);
    nfreq = ax1.n;
    nr    = ax2.n;
    nwin  = gb_axis_get(in[0], 3).n;
    if (nfreq < 1 || nr < 1 || nwin < 1 ||
        gb_size(in[0]) != (int64_t)nfreq * nr * nwin) {
        rc = fail_msg("the input is frequency, receiver, window and "
                      "nothing else; window or transp it into shape");
        goto done;
    }
    for (c = 1; c < ncomp; c++) {
        gb_axis b1 = gb_axis_get(in[c], 1);

        if (gb_size(in[c]) != gb_size(in[0]) ||
            b1.n != nfreq || gb_axis_get(in[c], 2).n != nr ||
            b1.d != ax1.d || b1.o != ax1.o) {
            rc = fail_msg("every component cube must match the first "
                          "in shape and frequency axis");
            goto done;
        }
    }

    rotate = gbcli_bool(&a, "rotate", 0);
    dth    = gbcli_float(&a, "dtheta", 0.0) * PI / 180.0;
    decon  = gbcli_bool(&a, "decon", 0);
    eps    = gbcli_float(&a, "eps", 1e-4);
    sym    = gbcli_bool(&a, "sym", 1);
    rms    = gbcli_bool(&a, "rms", 0);
    timedom = strcmp(gbcli_str(&a, "domain", "freq"), "time") == 0;
    if (!timedom && strcmp(gbcli_str(&a, "domain", "freq"), "freq") != 0) {
        rc = fail_msg("domain= is freq or time");
        goto done;
    }
    if (rotate && ncomp < 3) {
        rc = fail_msg("rotate=y needs the three-component inputs");
        goto done;
    }
    if (decon && !(eps > 0.0)) {
        rc = fail_msg("decon=y needs eps= above zero");
        goto done;
    }
    if (rms && gbcli_str(&a, "rmsout", NULL) == NULL) {
        rc = fail_msg("rms=y writes the curve to rmsout=; name it");
        goto done;
    }

    /* the masters: a 0-based index file, or every receiver. */
    masters = malloc((size_t)nr * sizeof *masters);
    if (masters == NULL) { rc = fail_msg("out of memory"); goto done; }
    if (gbcli_str(&a, "masters", NULL) != NULL) {
        mf = gb_open_read(gbcli_str(&a, "masters", NULL), &e);
        if (mf == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        if (gb_format_get(mf) != GB_NATIVE_INT ||
            gb_size(mf) < 1 || gb_size(mf) > nr) {
            rc = fail_msg("masters= is an int file of at most one "
                          "index per receiver");
            goto done;
        }
        nm  = (int)gb_size(mf);
        got = gb_read_ints(mf, masters, (size_t)nm, &e);
        if (got < nm) {
            rc = got < 0 ? gbcli_fail("xcorr", &e)
                         : fail_msg("masters= ended early");
            goto done;
        }
        for (mi = 0; mi < nm; mi++) {
            if (masters[mi] < 0 || masters[mi] >= nr) {
                rc = fail_msg("a masters= index is outside the "
                              "receiver axis");
                goto done;
            }
        }
    } else {
        nm = nr;
        for (mi = 0; mi < nm; mi++) masters[mi] = mi;
    }
    full_masters = nm == nr;
    for (mi = 0; full_masters && mi < nm; mi++) {
        if (masters[mi] != mi) full_masters = 0;
    }

    /* the symmetry shortcut, exactly where it is exact (spec
     * sect. 4): the full master set and no deconvolution. RT
     * against TR at one pair is signal and is never symmetrized;
     * the shortcut pairs (m, r) with (r, m) across blocks. */
    sym_on = sym && full_masters && !decon;

    if (rotate) {
        rf = gb_open_read(gbcli_str(&a, "recs", NULL), &e);
        if (rf == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        if (gb_axis_get(rf, 1).n != 2 || gb_size(rf) != 2 * (int64_t)nr) {
            rc = fail_msg("recs= is float, n1=2 (x, y), one pair per "
                          "receiver");
            goto done;
        }
        coords = malloc((size_t)(2 * nr) * sizeof *coords);
        if (coords == NULL) { rc = fail_msg("out of memory"); goto done; }
        got = gb_read_floats(rf, coords, (size_t)(2 * nr), &e);
        if (got < 2 * (ssize_t)nr) {
            rc = got < 0 ? gbcli_fail("xcorr", &e)
                         : fail_msg("recs= ended early");
            goto done;
        }
    }

    if (timedom) {
        if (gb_get_int(in[0], "fft1_n", &ntime) != 0)
            ntime = 2 * (nfreq - 1);
        if (ntime < 2 || nfreq != ntime / 2 + 1) {
            rc = fail_msg("domain=time needs a half spectrum whose "
                          "length matches its fft1_n");
            goto done;
        }
        if (!(ax1.d > 0.0)) {
            rc = fail_msg("domain=time needs a positive frequency "
                          "interval (d1)");
            goto done;
        }
        dt   = 1.0 / (ntime * ax1.d);
        lmax = (ntime - 1) / 2;
        maxlag = gbcli_float(&a, "maxlag", -1.0);
        if (maxlag >= 0.0) {
            int l = (int)floor(maxlag / dt + 0.5);

            if (l < lmax) lmax = l;
        }
        nlag = 2 * lmax + 1;
    }

    slabn = (int64_t)nfreq * nr;
    accn  = (int64_t)nblocks * nm * nr * nfreq;
    slab  = malloc((size_t)(slabn * ncomp) * sizeof *slab);
    acc   = calloc((size_t)accn, sizeof *acc);
    if (slab == NULL || acc == NULL) {
        rc = fail_msg("out of memory");
        goto done;
    }
    if (rms) {
        rmscurve = malloc((size_t)nwin * sizeof *rmscurve);
        if (rmscurve == NULL) { rc = fail_msg("out of memory"); goto done; }
    }

    /* decon reference: the per-frequency mean master power, over
     * masters and windows, per raw component; a first pass over the
     * input, so the water level is known before anything divides by
     * it. rotated horizontals share the rotation-invariant half of
     * the horizontal power, (P_N + P_E) / 2. */
    if (decon) {
        pref = calloc((size_t)ncomp * (size_t)nfreq, sizeof *pref);
        if (pref == NULL) { rc = fail_msg("out of memory"); goto done; }
        for (w = 0; w < nwin; w++) {
            for (c = 0; c < ncomp; c++) {
                got = gb_read_complex(in[c], slab + (int64_t)c * slabn,
                                      (size_t)slabn, &e);
                if (got < (ssize_t)slabn) {
                    rc = got < 0 ? gbcli_fail("xcorr", &e)
                                 : fail_msg("an input ended early");
                    goto done;
                }
            }
            for (mi = 0; mi < nm; mi++) {
                for (c = 0; c < ncomp; c++) {
                    const gb_complex *x = slab + (int64_t)c * slabn +
                                          (int64_t)masters[mi] * nfreq;

                    for (f = 0; f < nfreq; f++)
                        pref[c * nfreq + f] +=
                            (double)x[f].re * x[f].re +
                            (double)x[f].im * x[f].im;
                }
            }
        }
        for (c = 0; c < ncomp; c++) {
            for (f = 0; f < nfreq; f++)
                pref[c * nfreq + f] /= (double)nm * nwin;
        }
        if (rotate) {
            for (f = 0; f < nfreq; f++) {
                double h = 0.5 * (pref[0 * nfreq + f] +
                                  pref[1 * nfreq + f]);

                pref[0 * nfreq + f] = h;
                pref[1 * nfreq + f] = h;
            }
        }
        for (c = 0; c < ncomp; c++) {
            if (gb_seek(in[c], 0, GB_SEEK_SET, &e) != 0) {
                rc = gbcli_fail("xcorr", &e);
                goto done;
            }
        }
    }

    /* the stack. per window: read one slab per component, then for
     * every (master, receiver) pair and block accumulate
     * X_i,m conj(X_j,r), rotated per pair when asked, divided by the
     * master's power plus the water level when asked. under the
     * shortcut only the pairs r >= m are computed here; the rest are
     * filled by the involution after the loop. */
    for (w = 0; w < nwin; w++) {
        const gb_complex *raw[4];

        for (c = 0; c < ncomp; c++) {
            got = gb_read_complex(in[c], slab + (int64_t)c * slabn,
                                  (size_t)slabn, &e);
            if (got < (ssize_t)slabn) {
                rc = got < 0 ? gbcli_fail("xcorr", &e)
                             : fail_msg("an input ended early");
                goto done;
            }
        }
        for (c = 0; c < ncomp; c++) raw[c] = slab + (int64_t)c * slabn;

        for (mi = 0; mi < nm; mi++) {
            const int m  = masters[mi];
            const int r0 = sym_on ? m : 0;

            for (r = r0; r < nr; r++) {
                double cth = 1.0, sth = 0.0;

                if (rotate) {
                    double th = atan2((double)coords[2 * r + 1] -
                                      coords[2 * m + 1],
                                      (double)coords[2 * r] -
                                      coords[2 * m]) + dth;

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
                            comp_at(raw, fm, i, rotate, cth, sth);
                        double complex xr =
                            comp_at(raw, fr, j, rotate, cth, sth);
                        double complex v = xm * conj(xr);

                        if (decon) {
                            double p = creal(xm) * creal(xm) +
                                       cimag(xm) * cimag(xm);

                            v /= p + eps * pref[i * nfreq + f];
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
        if (rms) {
            const int zc = ncomp == 1 ? 0 : 2;
            const int zb = zc * ncomp + zc;
            double    ss = 0.0;

            for (mi = 0; mi < nm; mi++) {
                for (r = sym_on ? masters[mi] : 0; r < nr; r++) {
                    const double complex *src = acc +
                        (((int64_t)zb * nm + mi) * nr + r) * nfreq;
                    double rowss = 0.0;

                    for (f = 0; f < nfreq; f++)
                        rowss += creal(src[f]) * creal(src[f]) +
                                 cimag(src[f]) * cimag(src[f]);
                    ss += (sym_on && r != masters[mi]) ? 2.0 * rowss
                                                       : rowss;
                }
            }
            rmscurve[w] = (float)(sqrt(ss) / (double)(w + 1));
        }
    }

    /* the involution fill: C_ij(m, r) = (-1)^h conj(C_ji(r, m)) for
     * the pairs the shortcut skipped (spec sect. 4). */
    if (sym_on) {
        for (b = 0; b < nblocks; b++) {
            const int tb = (b % ncomp) * ncomp + b / ncomp;
            const double sg = swap_sign(rotate, b / ncomp, b % ncomp);

            for (mi = 0; mi < nm; mi++) {
                for (r = 0; r < mi; r++) {
                    const double complex *src = acc +
                        (((int64_t)tb * nm + r) * nr + mi) * nfreq;
                    double complex *dst = acc +
                        (((int64_t)b * nm + mi) * nr + r) * nfreq;

                    for (f = 0; f < nfreq; f++)
                        dst[f] = sg * conj(src[f]);
                }
            }
        }
    }

    /* the output. one file: frequency (or lag), receiver, master,
     * block, with the block names recorded so the volume stays
     * self-describing. */
    out = gb_open_write(gbcli_output(&a, -1), &e);
    if (out == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
    if (gbcli_stamp(out, self, &a, ncomp, &e) != 0 ||
        gb_copy_meta(in[0], out, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }

    axm.n = nm;   axm.d = 1.0; axm.o = 0.0;
    axm.label = "Master";  axm.unit = NULL;
    axb.n = nblocks; axb.d = 1.0; axb.o = 0.0;
    axb.label = "Block";   axb.unit = NULL;
    blocks[0] = '\0';
    for (b = 0; b < nblocks; b++) {
        if (b > 0) strcat(blocks, ",");
        strcat(blocks, comp_name(b / ncomp, rotate, ncomp));
        strcat(blocks, comp_name(b % ncomp, rotate, ncomp));
        if (ncomp == 1) strcat(blocks, "self");
    }
    if (timedom) {
        gb_axis axl = ax1;

        axl.n = nlag; axl.d = gb_snap(dt); axl.o = gb_snap(-lmax * dt);
        axl.label = "Lag";
        axl.unit  = "s";
        if (gb_format_set(out, GB_NATIVE_FLOAT, &e) != 0 ||
            gb_axis_set(out, 1, axl, &e) != 0) {
            rc = gbcli_fail("xcorr", &e);
            goto done;
        }
    } else if (gb_axis_set(out, 1, ax1, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }
    if (gb_axis_set(out, 2, ax2, &e) != 0 ||
        gb_axis_set(out, 3, axm, &e) != 0 ||
        gb_axis_set(out, 4, axb, &e) != 0 ||
        gb_put_string(out, "xcorr_blocks", blocks, &e) != 0 ||
        gb_put_int(out, "xcorr_rotate", rotate, &e) != 0 ||
        gb_put_float(out, "xcorr_dtheta", dth * 180.0 / PI, &e) != 0 ||
        gb_put_int(out, "xcorr_decon", decon, &e) != 0 ||
        gb_put_float(out, "xcorr_eps", eps, &e) != 0 ||
        gb_put_int(out, "xcorr_sym", sym_on, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }

    if (timedom) {
        int64_t npair = (int64_t)nblocks * nm * nr;
        int64_t p;
        int     l;

        fout = malloc((size_t)nlag * sizeof *fout);
        hc   = malloc((size_t)ntime * sizeof *hc);
        plan = make_rfft_plan((size_t)ntime);
        if (fout == NULL || hc == NULL || plan == NULL) {
            rc = fail_msg("out of memory");
            goto done;
        }
        for (p = 0; p < npair; p++) {
            const double complex *src = acc + p * nfreq;

            /* pack the half spectrum into pocketfft's halfcomplex
             * order and inverse transform with the 1/n the fft1
             * convention leaves to the backward direction. */
            hc[0] = creal(src[0]);
            for (f = 1; f < nfreq; f++) {
                if (2 * f == ntime) {
                    hc[ntime - 1] = creal(src[f]);
                } else {
                    hc[2 * f - 1] = creal(src[f]);
                    hc[2 * f]     = cimag(src[f]);
                }
            }
            if (rfft_backward(plan, hc, 1.0 / ntime) != 0) {
                rc = fail_msg("the inverse transform failed "
                              "(out of memory)");
                goto done;
            }
            for (l = -lmax; l <= lmax; l++)
                fout[l + lmax] = (float)hc[(l + ntime) % ntime];
            if (gb_write_floats(out, fout, (size_t)nlag, &e) < 0) {
                rc = gbcli_fail("xcorr", &e);
                goto done;
            }
        }
    } else {
        cout = malloc((size_t)nfreq * sizeof *cout);
        if (cout == NULL) { rc = fail_msg("out of memory"); goto done; }
        for (at = 0; at < accn; at += nfreq) {
            for (f = 0; f < nfreq; f++) {
                cout[f].re = (float)creal(acc[at + f]);
                cout[f].im = (float)cimag(acc[at + f]);
            }
            if (gb_write_complex(out, cout, (size_t)nfreq, &e) < 0) {
                rc = gbcli_fail("xcorr", &e);
                goto done;
            }
        }
    }

    if (rms) {
        gb_axis axw;

        rout = gb_open_write(gbcli_str(&a, "rmsout", NULL), &e);
        if (rout == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        axw.n = nwin; axw.d = 1.0; axw.o = 1.0;
        axw.label = "Windows"; axw.unit = NULL;
        if (gbcli_stamp(rout, self, &a, ncomp, &e) != 0 ||
            gb_axis_set(rout, 1, axw, &e) != 0 ||
            gb_write_floats(rout, rmscurve, (size_t)nwin, &e) < 0) {
            rc = gbcli_fail("xcorr", &e);
            goto done;
        }
    }

done:
    free(slab);
    free(acc);
    free(pref);
    free(coords);
    free(masters);
    free(rmscurve);
    free(cout);
    free(fout);
    free(hc);
    if (plan) destroy_rfft_plan(plan);
    for (c = 0; c < 4; c++) gb_close(in[c], &e);
    gb_close(rf, &e);
    gb_close(mf, &e);
    gb_close(rout, &e);
    if (gb_close(out, &e) != 0 && rc == 0) rc = gbcli_fail("xcorr", &e);
    gbcli_free(&a);
    return rc;
}
