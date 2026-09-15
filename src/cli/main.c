/* the gabbro-passive multicall launcher: argv[0] dispatch over the sibling registry.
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
 */

/* the sibling's analogue of the core launcher (ADR 0014): one
 * binary, every sibling tool, dispatched on argv[0] exactly as the
 * core's, so <prefix>xcorr and `<prefix>passive xcorr` are the same
 * code path. it carries list and doc and nothing else: the flow
 * verbs, find, and the python seam belong to the core launcher. */

#include <stdio.h>
#include <string.h>

#include "gbcli.h"
#include "gbutil.h"
#include "tools.h"

#define LAUNCHER GB_CLI_PREFIX "passive"

/* the device story: a cuda build installs the real probe (a
 * cudaGetDeviceCount wrapper, src/cli/cuda_probe.cu) into the core's
 * seam at startup; a cpu build leaves the core's default, which
 * reports "not a cuda build". */
#ifdef GB_WITH_CUDA
int gb_cuda_probe(const char **reason);
#endif

static const char *base_of(const char *path)
{
    const char *slash = strrchr(path, '/');

    return (slash == NULL) ? path : slash + 1;
}

static int list_tools(void)
{
    int i, w = 0;

    for (i = 0; i < gb_tool_count; i++) {
        int n = (int)strlen(gb_tools[i].name);

        if (n > w) w = n;
    }
    for (i = 0; i < gb_tool_count; i++) {
        printf("%s%-*s  %s\n", GB_CLI_PREFIX, w, gb_tools[i].name,
               gb_tools[i].summary);
    }
    return 0;
}

static int doc_tool(const char *name)
{
    const gb_tool *tool = gb_tool_find(name);

    if (tool == NULL) {
        fprintf(stderr, "%s: no tool named '%s'. try `%s list`.\n",
                LAUNCHER, name, LAUNCHER);
        return 1;
    }
    gbcli_doc(tool);
    return 0;
}

int main(int argc, char **argv)
{
    const char    *base = base_of(argv[0]);
    const gb_tool *tool;

    gbcli_set_argv0(argv[0]);
#ifdef GB_WITH_CUDA
    gbcli_device_probe = gb_cuda_probe;
#endif

    /* invoked under a tool's own name: <prefix><tool>. */
    if (strcmp(base, LAUNCHER) != 0 &&
        strncmp(base, GB_CLI_PREFIX, strlen(GB_CLI_PREFIX)) == 0) {
        tool = gb_tool_find(base + strlen(GB_CLI_PREFIX));
        if (tool != NULL) return tool->run(argc, argv);
    }

    /* invoked as the launcher: <prefix>passive <verb-or-tool>. */
    if (argc < 2) {
        fprintf(stderr, "usage: %s <tool> [args]  |  %s list  |  "
                "%s doc <tool>\n", LAUNCHER, LAUNCHER, LAUNCHER);
        return 1;
    }
    if (strcmp(argv[1], "list") == 0) return list_tools();
    if (strcmp(argv[1], "doc") == 0) {
        if (argc < 3) {
            fprintf(stderr, "%s doc <tool>\n", LAUNCHER);
            return 1;
        }
        return doc_tool(argv[2]);
    }
    tool = gb_tool_find(argv[1]);
    if (tool == NULL) {
        fprintf(stderr, "%s: no tool named '%s'. try `%s list`.\n",
                LAUNCHER, argv[1], LAUNCHER);
        return 1;
    }
    return tool->run(argc - 1, argv + 1);
}
