/* the hvsr tool: Multitaper H/V spectral ratio per receiver from three windowed components.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 * Updated January 2027.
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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gb/file.h"
#include "fmt.h"
#include "gbcli.h"
#include "gbutil.h"
#include "tools.h"
#include "hvsr.h"

static int fail_msg(const char *msg)
{
    fprintf(stderr, "hvsr: %s\n", msg);
    return 1;
}

/* a count from a value, truncated toward zero and saturated at cap
 * in double before the conversion, so a value past what an int holds
 * gives the same count on every architecture */
static int count_of(double v, int cap)
{
    if (!(v < (double)cap)) return cap;
    return v > 0.0 ? (int)v : 0;
}

/* the receivers that kept fewer than one window in five are counted on
 * stderr, with the least count: their curve stands on few windows, and
 * nmin= alone lets five of any number pass */
static void few_windows(const int32_t *kept, const hvsr_plan *p)
{
    int     few = 0, ir;
    int32_t least = 0;

    for (ir = 0; ir < p->n2; ir++) {
        if (5 * (int64_t)kept[ir] >= p->n3) continue;
        if (few == 0 || kept[ir] < least) least = kept[ir];
        few++;
    }
    if (few > 0)
        fprintf(stderr, "hvsr: warning: %d of %d receiver%s kept fewer than "
                "20 percent of %d windows, the least %d; keptout= writes "
                "each count\n", few, p->n2, p->n2 == 1 ? "" : "s", p->n3,
                (int)least);
}

static const char *num(char *buf, double v)
{
    if (gb_fmt_double(buf, GB_NUM_MAX, v) < 0) snprintf(buf, GB_NUM_MAX, "?");
    return buf;
}

/* a horizontal holds the vertical's n1, n2, n3 and d1 (spec sect. 2),
 * each named when it differs: one of equal size with the receivers and
 * windows swapped, or of another d1, would be indexed by the vertical's
 * geometry and give wrong ratios silently (the 2026-10-15 review, M3).
 * 1 once the refusal is printed. */
static int geometry_differs(const gb_file *f, const char *key,
                            const hvsr_plan *p, int64_t total)
{
    const int    nd   = gb_ndim(f);
    const int    n[3] = { gb_axis_get(f, 1).n,
                          nd >= 2 ? gb_axis_get(f, 2).n : 1,
                          nd >= 3 ? gb_axis_get(f, 3).n : 1 };
    const int    w[3] = { p->n1, p->n2, p->n3 };
    const double d1   = gb_axis_get(f, 1).d;
    char         nbx[GB_NUM_MAX], nby[GB_NUM_MAX];
    int          i;

    for (i = 0; i < 3; i++) {
        if (n[i] != w[i]) {
            fprintf(stderr, "hvsr: %s= has n%d=%d where the vertical has "
                    "n%d=%d; the horizontals need the vertical's n1, n2, "
                    "n3 and d1\n", key, i + 1, n[i], i + 1, w[i]);
            return 1;
        }
    }
    if (gb_size(f) != total) {
        fprintf(stderr, "hvsr: %s= has axes past the third that the "
                "vertical lacks; the horizontals need the vertical's "
                "shape\n", key);
        return 1;
    }
    if (d1 != p->d1) {
        fprintf(stderr, "hvsr: %s= has d1=%s where the vertical has "
                "d1=%s; the horizontals need the vertical's n1, n2, n3 "
                "and d1\n", key, num(nbx, d1), num(nby, p->d1));
        return 1;
    }
    return 0;
}

static int is_float(const gb_file *f)
{
    gb_format fm = gb_format_get(f);

    return fm == GB_NATIVE_FLOAT || fm == GB_XDR_FLOAT || fm == GB_ASCII_FLOAT;
}

static int read_all(gb_file *f, float *buf, int64_t n, const char *what,
                    gb_error *e)
{
    ssize_t got = gb_read_floats(f, buf, (size_t)n, e);

    if (got < 0) return gbcli_fail("hvsr", e);
    if (got < (ssize_t)n) {
        fprintf(stderr, "hvsr: %s ended early\n", what);
        return 1;
    }
    return 0;
}

int gb_tool_hvsr(int argc, char **argv)
{
    gb_args     a;
    gb_error    e;
    gb_device   dev;
    gb_file    *fz = NULL, *f1 = NULL, *f2 = NULL, *out = NULL;
    gb_file    *kf = NULL, *tf = NULL;
    float      *z = NULL, *h1 = NULL, *h2 = NULL, *res = NULL, *tapf = NULL;
    double     *tapers = NULL, *eig = NULL;
    int32_t    *kept = NULL, *nonfin = NULL;
    hvsr_batch *batch = NULL;
    hvsr_plan   p;
    gb_axis     ax1, ax2, ax3, oax;
    const char *p1, *p2, *comb, *kpath, *tpath;
    double      fmin, fmax, sta, lta, df, blo, bhi;
    int         nf, ihi, k, sta_n, lta_n, rc = 0;
    int64_t     total, budget, need;
    int         shp[3];
    char        msg[256];

    gb_error_clear(&e);
    if (gbcli_parse(&a, gb_tool_find("hvsr"), argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail("hvsr", &e);
    }
    if (a.describe) {
        gbcli_describe(gb_tool_find("hvsr"));
        gbcli_free(&a);
        return 0;
    }
    if (a.version) {
        printf("hvsr %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(gb_tool_find("hvsr"), a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }
#ifdef GB_WITH_CUDA
    /* a card counts only when this build runs on it (the outside
     * review of 2026-12-01) */
    gbcli_device_probe = hvsr_cuda_probe;
#endif
    if (gbcli_device_select(&a, &dev) != 0) { rc = 1; goto done; }

    p1    = gbcli_str(&a, "h1", NULL);
    p2    = gbcli_str(&a, "h2", NULL);
    kpath = gbcli_str(&a, "keptout",  NULL);
    tpath = gbcli_str(&a, "taperout", NULL);
    comb  = gbcli_str(&a, "combine", "nakamura");
    if (p1 == NULL || p2 == NULL) {
        rc = fail_msg("h1= and h2= must be given, the horizontal components");
        goto done;
    }
    memset(&p, 0, sizeof p);
    p.ntaper = gbcli_int  (&a, "ntaper", 5);
    p.nw     = gbcli_int  (&a, "nw",     3);
    fmin     = gbcli_float(&a, "fmin",   0.1);
    fmax     = gbcli_float(&a, "fmax",   45.0);
    sta      = gbcli_float(&a, "sta",    1.0);
    lta      = gbcli_float(&a, "lta",    10.0);
    p.sthr   = gbcli_float(&a, "sthr",   2.5);
    p.nmin   = gbcli_int  (&a, "nmin",   5);
    p.kob    = gbcli_float(&a, "kob",    40.0);
    if (strcmp(comb, "nakamura") == 0)     p.combine = HVSR_NAKAMURA;
    else if (strcmp(comb, "geomean") == 0) p.combine = HVSR_GEOMEAN;
    else if (strcmp(comb, "rms") == 0)     p.combine = HVSR_RMS;
    else if (strcmp(comb, "max") == 0)     p.combine = HVSR_MAX;
    else {
        fprintf(stderr, "hvsr: combine=%s is not nakamura, geomean, rms, "
                "or max\n", comb);
        rc = 1;
        goto done;
    }
    if (p.ntaper < 1 || p.nw < 1) {
        rc = fail_msg("ntaper= and nw= must be at least 1");
        goto done;
    }
    if (!(0.0 <= fmin && fmin < fmax)) {
        rc = fail_msg("need 0 <= fmin < fmax");
        goto done;
    }
    if (!(sta > 0.0) || !(lta > sta) || p.sthr <= 0.0 || p.nmin < 1 ||
        p.kob < 0.0) {
        rc = fail_msg("need 0 < sta < lta, positive sthr, nmin at least 1, "
                      "and kob not negative");
        goto done;
    }

    fz = gb_open_read(gbcli_input(&a, 0), &e);
    if (fz == NULL) { rc = gbcli_fail("hvsr", &e); goto done; }
    f1 = gb_open_read(p1, &e);
    if (f1 == NULL) { rc = gbcli_fail("hvsr", &e); goto done; }
    f2 = gb_open_read(p2, &e);
    if (f2 == NULL) { rc = gbcli_fail("hvsr", &e); goto done; }
    if (!is_float(fz) || !is_float(f1) || !is_float(f2)) {
        rc = fail_msg("float data only; run dd first");
        goto done;
    }
    ax1 = gb_axis_get(fz, 1);
    ax2 = gb_axis_get(fz, 2);
    ax3 = gb_axis_get(fz, 3);
    p.n1 = ax1.n;
    p.n2 = gb_ndim(fz) >= 2 ? ax2.n : 1;
    p.n3 = gb_ndim(fz) >= 3 ? ax3.n : 1;
    p.d1 = ax1.d;
    total  = gb_size(fz);
    shp[0] = p.n1;
    shp[1] = p.n2;
    shp[2] = p.n3;
    /* gb_size is the core's checked product, -1 when the declared
     * shape overflows int64 (a pipe cannot be measured against it) */
    if (total < 0) {
        rc = fail_msg("the vertical's declared shape holds more samples "
                      "than int64 counts");
        goto done;
    }
    if (p.n1 < 4 || total != gb_shape_size(shp, 3)) {
        rc = fail_msg("the vertical needs time, receivers, and windows on "
                      "axes 1 to 3 and at least four samples");
        goto done;
    }
    if (!(p.d1 > 0.0)) {
        rc = fail_msg("d1 must be positive");
        goto done;
    }
    if (geometry_differs(f1, "h1", &p, total) ||
        geometry_differs(f2, "h2", &p, total)) {
        rc = 1;
        goto done;
    }
    if (p.ntaper > p.n1) {
        rc = fail_msg("ntaper= exceeds the samples per window");
        goto done;
    }
    /* the tapers that concentrate in the band number 2 nw - 1, and
     * the half-bandwidth nw/n1 must stay below half the sampling rate
     * (Thomson 1982; Percival and Walden 1993, sect. 7.1). */
    if (2 * (int64_t)p.nw >= p.n1) {
        fprintf(stderr, "hvsr: nw=%d puts the half-bandwidth nw/n1 at or "
                "past half the sampling rate on n1=%d samples; need "
                "2 nw < n1\n", p.nw, p.n1);
        rc = 1;
        goto done;
    }
    if (p.ntaper > 2 * p.nw - 1) {
        fprintf(stderr, "hvsr: ntaper=%d asks for more than the 2 nw - 1 = "
                "%d tapers that concentrate in the band at nw=%d; the rest "
                "leak, so raise nw= or lower ntaper=\n", p.ntaper,
                2 * p.nw - 1, p.nw);
        rc = 1;
        goto done;
    }
    sta_n   = count_of(sta / p.d1, p.n1);
    lta_n   = count_of(lta / p.d1, p.n1);
    p.sta_n = sta_n;
    p.lta_n = lta_n;
    if (p.sta_n < 1) p.sta_n = 1;
    if (p.lta_n <= p.sta_n) p.lta_n = p.sta_n + 1;
    if (p.lta_n > p.n1) p.lta_n = p.n1;
    if (p.sta_n >= p.lta_n) p.sta_n = p.lta_n - 1;   /* short windows */
    /* past the saturation the spec states, an adjustment is said out
     * loud (the 2026-10-15 review, N11) */
    if (p.sta_n != sta_n || p.lta_n != lta_n)
        fprintf(stderr, "hvsr: sta= and lta= come to %d and %d samples; "
                "using sta %d and lta %d (the sta at least one sample and "
                "below the lta, the lta at most the window's %d)\n",
                sta_n, lta_n, p.sta_n, p.lta_n, p.n1);

    nf     = p.n1 / 2 + 1;
    df     = 1.0 / ((double)p.n1 * p.d1);
    /* the band's bins, decided in double and clipped to the spectrum
     * before the conversion, so an fmin= or fmax= past what an int
     * holds saturates on every architecture */
    blo = ceil(fmin / df - 1e-9);
    bhi = floor(fmax / df + 1e-9);
    if (blo < 0.0)             blo = 0.0;
    if (bhi > (double)(nf - 1)) bhi = (double)(nf - 1);
    if (bhi < blo) {
        rc = fail_msg("no frequency bin lies between fmin= and fmax=");
        goto done;
    }
    p.olo  = (int)blo;
    ihi    = (int)bhi;
    p.nout = ihi - p.olo + 1;
    /* konno-ohmachi smooths over every bin of the spectrum and the
     * band is cut after (spec sect. 1 item 5), so under kob= the
     * backends compute the ratios on every bin */
    p.ilo   = p.kob > 0.0 ? 0  : p.olo;
    p.nfreq = p.kob > 0.0 ? nf : p.nout;

    /* the three components are held whole in host memory (the window
     * axis is outermost, so a receiver batch would be a strided read
     * no pipe can give); the need is stated against mem= before any
     * allocation rather than failed in malloc (the review of
     * 2026-10-10, G11) */
    budget = gbcli_mem_budget(&a, "hvsr");
    if (budget < 0) { rc = 1; goto done; }
    need = 3 * total * (int64_t)sizeof(float) +
           4 * (int64_t)p.n2 * p.nout * (int64_t)sizeof(float);
    if (need > budget) {
        fprintf(stderr, "hvsr: the three components held whole need %.1f GB "
                "of host memory, past the %.1f GB mem= allows; window fewer "
                "receivers or windows at once, or raise mem=\n",
                (double)need / 1073741824.0, (double)budget / 1073741824.0);
        rc = 1;
        goto done;
    }

    z      = malloc((size_t)total * sizeof *z);
    h1     = malloc((size_t)total * sizeof *h1);
    h2     = malloc((size_t)total * sizeof *h2);
    res    = malloc((size_t)4 * (size_t)p.n2 * (size_t)p.nout * sizeof *res);
    tapers = malloc((size_t)p.ntaper * (size_t)p.n1 * sizeof *tapers);
    eig    = malloc((size_t)p.ntaper * sizeof *eig);
    kept   = malloc((size_t)p.n2 * sizeof *kept);
    nonfin = calloc((size_t)p.n2, sizeof *nonfin);
    if (z == NULL || h1 == NULL || h2 == NULL || res == NULL ||
        tapers == NULL || eig == NULL || kept == NULL || nonfin == NULL) {
        rc = fail_msg("out of memory");
        goto done;
    }
    if ((rc = read_all(fz, z,  total, "the vertical", &e)) != 0) goto done;
    if ((rc = read_all(f1, h1, total, "h1=", &e)) != 0) goto done;
    if ((rc = read_all(f2, h2, total, "h2=", &e)) != 0) goto done;
    p.z = z; p.h1 = h1; p.h2 = h2; p.nonfin = nonfin;

    /* konno-ohmachi's weights depend on the bins alone, so they are
     * formed once for as many receivers as fit in what mem= leaves
     * past the need above, and receiver by receiver, as they always
     * were, when fewer than two fit; the output is the same to the bit
     * either way (the core's issue #179). a batch that cannot be
     * allocated costs time and nothing else, so it is no error */
    if (p.kob > 0.0 && p.n2 > 1) {
        const int cap = hvsr_batch_fit(&p, budget - need);

        batch   = hvsr_batch_new(&p, cap);
        p.batch = batch;
        if (a.verbose && batch != NULL)
            fprintf(stderr, "hvsr: smoothing %d receivers at a time, the "
                    "Konno-Ohmachi weights formed once for each batch\n", cap);
        else if (a.verbose)
            fprintf(stderr, "hvsr: smoothing receiver by receiver; mem= "
                    "leaves no room to hold two receivers' log-means\n");
    }

    if (hvsr_dpss(p.n1, p.ntaper, p.nw, tapers, eig) != 0) {
        rc = fail_msg("the tapers did not converge");
        goto done;
    }
#ifdef GB_WITH_CUDA
    if (dev == GB_DEVICE_CUDA)
        k = hvsr_cuda_run(&p, tapers, res, kept, msg, sizeof msg);
    else
#endif
        k = hvsr_cpu_run(&p, tapers, res, kept, msg, sizeof msg);
    (void)dev;
    if (k != 0) {
        rc = fail_msg(msg);
        goto done;
    }
    /* the receivers the batch still holds, after either backend */
    hvsr_flush(&p, res);
    {
        int64_t nbad = 0;
        int     nrec = 0, ir;

        for (ir = 0; ir < p.n2; ir++) {
            nbad += nonfin[ir];
            nrec += nonfin[ir] > 0;
        }
        if (nbad > 0)
            fprintf(stderr, "hvsr: rejected %lld window%s holding a NaN or "
                    "Inf sample, on %d receiver%s\n", (long long)nbad,
                    nbad == 1 ? "" : "s", nrec, nrec == 1 ? "" : "s");
    }
    few_windows(kept, &p);

    out = gbcli_open_output(&a, 1, &e);
    if (out == NULL) { rc = gbcli_fail("hvsr", &e); goto done; }
    if (gbcli_stamp(out, gb_tool_find("hvsr"), &a, 1, &e) != 0 ||
        gb_copy_meta(fz, out, &e) != 0) {
        rc = gbcli_fail("hvsr", &e);
        goto done;
    }
    oax.n = p.nout; oax.d = gb_snap(df); oax.o = gb_snap(p.olo * df);
    oax.label = "Frequency"; oax.unit = "Hz";
    if (gb_axis_set(out, 1, oax, &e) != 0) { rc = gbcli_fail("hvsr", &e); goto done; }
    if (gb_ndim(fz) < 2) {
        ax2.n = 1; ax2.d = 1.0; ax2.o = 0.0; ax2.label = "Receiver"; ax2.unit = NULL;
        if (gb_axis_set(out, 2, ax2, &e) != 0) { rc = gbcli_fail("hvsr", &e); goto done; }
    }
    oax.n = 4; oax.d = 1.0; oax.o = 0.0; oax.label = "Component"; oax.unit = NULL;
    if (gb_axis_set(out, 3, oax, &e) != 0 ||
        gb_put_int(out, "hvsr_ntaper", p.ntaper, &e) != 0 ||
        gb_put_int(out, "hvsr_nw", p.nw, &e) != 0 ||
        gb_put_float(out, "hvsr_sthr", p.sthr, &e) != 0 ||
        gb_put_float(out, "hvsr_kob", p.kob, &e) != 0 ||
        gb_put_string(out, "hvsr_combine", comb, &e) != 0 ||
        gb_put_string(out, "hvsr_components", "combined,h1/v,h2/v,lnstd", &e) != 0 ||
        gb_write_floats(out, res, (size_t)4 * (size_t)p.n2 * (size_t)p.nout, &e) < 0) {
        rc = gbcli_fail("hvsr", &e);
        goto done;
    }

    if (kpath != NULL) {
        gb_axis kax;

        kax.n = p.n2; kax.d = 1.0; kax.o = 0.0; kax.label = "Receiver"; kax.unit = NULL;
        kf = gb_open_write(kpath, &e);
        if (kf == NULL) { rc = gbcli_fail("hvsr", &e); goto done; }
        if (gbcli_stamp(kf, gb_tool_find("hvsr"), &a, 1, &e) != 0 ||
            gb_format_set(kf, GB_NATIVE_INT, &e) != 0 ||
            gb_axis_set(kf, 1, kax, &e) != 0 ||
            gb_write_ints(kf, kept, (size_t)p.n2, &e) < 0) {
            rc = gbcli_fail("hvsr", &e);
            goto done;
        }
    }
    if (tpath != NULL) {
        gb_axis tax;
        size_t  ntap = (size_t)p.ntaper * (size_t)p.n1;

        tapf = malloc(ntap * sizeof *tapf);
        if (tapf == NULL) { rc = fail_msg("out of memory"); goto done; }
        for (k = 0; (size_t)k < ntap; k++) tapf[k] = (float)tapers[k];
        tf = gb_open_write(tpath, &e);
        if (tf == NULL) { rc = gbcli_fail("hvsr", &e); goto done; }
        tax = ax1;
        if (gbcli_stamp(tf, gb_tool_find("hvsr"), &a, 1, &e) != 0 ||
            gb_axis_set(tf, 1, tax, &e) != 0) {
            rc = gbcli_fail("hvsr", &e);
            goto done;
        }
        tax.n = p.ntaper; tax.d = 1.0; tax.o = 0.0; tax.label = "Taper"; tax.unit = NULL;
        if (gb_axis_set(tf, 2, tax, &e) != 0 ||
            gb_write_floats(tf, tapf, ntap, &e) < 0) {
            rc = gbcli_fail("hvsr", &e);
            goto done;
        }
    }

done:
    free(z);
    free(h1);
    free(h2);
    free(res);
    free(tapers);
    free(eig);
    free(kept);
    free(nonfin);
    free(tapf);
    hvsr_batch_free(batch);
    gb_close(fz, &e);
    gb_close(f1, &e);
    gb_close(f2, &e);
    if (rc != 0) { gb_discard(out); gb_discard(kf); gb_discard(tf); }
    gb_close(kf, &e);
    gb_close(tf, &e);
    if (gb_close(out, &e) != 0 && rc == 0) rc = gbcli_fail("hvsr", &e);
    gbcli_free(&a);
    return rc;
}
