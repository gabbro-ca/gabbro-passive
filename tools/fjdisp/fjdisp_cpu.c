/* the fjdisp tool's cpu backend: the operator and its gram products on the host, frequencies over threads.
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
/* the reference backend (core docs/design/gpu-device-story.md): the
 * shared core's host loops, nothing else. the frequency loop runs over
 * openmp threads when the build has openmp, each frequency into its
 * own slice of the outputs, so the bytes do not depend on the count.
 */
#include <stddef.h>

#include "fjdisp.h"

static int cpu_build(void *ctx, int th, double omega, double kmax, double *L,
                     char *msg, size_t msgn)
{
    const fjdisp_cpu_ctx *c = (const fjdisp_cpu_ctx *)ctx;

    (void)th; (void)msg; (void)msgn;
    fjdisp_build_L(c->p, c->g, omega, kmax, L);
    return 0;
}

static int cpu_gram(void *ctx, int th, const double *L, int nlive, const int *idx,
                    const double *d, int ncomp, double *G, double *R,
                    char *msg, size_t msgn)
{
    const fjdisp_cpu_ctx *c = (const fjdisp_cpu_ctx *)ctx;

    (void)th; (void)msg; (void)msgn;
    fjdisp_host_gram(c->g->N, L, nlive, idx, d, ncomp, G, R);
    return 0;
}

static int cpu_bgram(void *ctx, int th, const double *L, const double *p, double *B,
                     char *msg, size_t msgn)
{
    const fjdisp_cpu_ctx *c = (const fjdisp_cpu_ctx *)ctx;

    (void)th; (void)msg; (void)msgn;
    fjdisp_host_bgram(c->g->N, c->g->nb * c->p->nc, L, p, B);
    return 0;
}

void fjdisp_cpu_ops(fjdisp_ops *ops, fjdisp_cpu_ctx *ctx)
{
    ops->ctx      = ctx;
    ops->parallel = 1;
    ops->build    = cpu_build;
    ops->gram     = cpu_gram;
    ops->bgram    = cpu_bgram;
}
