#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Never update a captured CUDA graph on Hopper and datacenter Blackwell in an upstream audio.cpp source tree.

There cuBLAS runs matrix products in kernels with thread block clusters. When ggml captures a graph again,
cudaGraphExecUpdate can report success for such a graph although the next launch never ends: on a B200 an
ACE-Step song of 30 seconds hung after songs of 20 seconds. Making the graph anew instead is what ggml
already does whenever the driver refuses an update. ggml-org/llama.cpp#31284 covers a part of it (changed cluster dims).
Fails when upstream's lines moved, rather than shipping a build without the fix.

usage: fix_cuda_graph_update.py <src_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

SOURCE = Path("external/ggml/src/ggml-cuda/ggml-cuda.cu")
EDITS = (
    # A graph made a moment ago needs no update.
    ("""            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        if (cuda_graph_update_required) { // Update graph executable
""", """            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        } else if (cuda_graph_update_required) { // Update graph executable
"""),
    ("""static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

""", """static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Hopper and datacenter Blackwell: cuBLAS kernels use thread block clusters, and cudaGraphExecUpdate can report success
    // for a graph with such kernels although its next launch crashes or never ends. RTX Blackwell (12.x) was not hit in tests.
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (cc >= 900 && cc / 100 != 12) {
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        return;
    }
#endif

"""),
)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.exit(__doc__)
    path = Path(argv[0]) / SOURCE
    if not path.is_file():
        sys.exit(f"ERROR: fix_cuda_graph_update: {path} is missing; review it")
    text = path.read_bytes().decode("utf-8")
    if all(text.count(new) == 1 for _, new in EDITS):
        print(f"fix_cuda_graph_update: {path} is fixed already")
        return 0
    for old, new in EDITS:
        if text.count(old) != 1:
            sys.exit(f"ERROR: fix_cuda_graph_update: {path.name} no longer has {old.splitlines()[0].strip()!r}; review it")
        text = text.replace(old, new)
    path.write_bytes(text.encode("utf-8"))
    print(f"fix_cuda_graph_update: {path} makes graphs anew on Hopper and datacenter Blackwell")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
