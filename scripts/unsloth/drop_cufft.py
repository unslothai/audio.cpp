#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Build an upstream audio.cpp source tree without cuFFT.

cuFFT (263 MB on CUDA 12) serves only the CUDA iSTFT that the NeuTTS and MioTTS codecs run, yet
linking it made every CUDA user install it. This drops that one source file, its define and the
CUDA::cufft link, so those two codecs raise CUFFT_ERROR on a CUDA backend (CPU and Vulkan still
run them). Fails when upstream's lines moved, rather than shipping a build that links cuFFT.

usage: drop_cufft.py <src_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

# Matched by Studio (audio_cpp_failures.py): keep the leading phrase stable.
CUFFT_ERROR = ("cuFFT is not supported in this audio.cpp build, so this model's codec cannot "
               "run on CUDA. Run it on the CPU instead.")
OLD_ERROR = 'throw std::runtime_error("CUDA ISTFT runtime was not built");'
NEW_ERROR = f'throw std::runtime_error("{CUFFT_ERROR}");'

CMAKE_EDITS = (
    ("        src/framework/audio/istft_cuda_runtime.cu\n", "", 2),
    (" ENGINE_HAS_CUDA_ISTFT=1", "", 2),
    ("CUDA::cudart CUDA::cufft)", "CUDA::cudart)", 1),
)


def _edit(name: str, text: str, old: str, new: str, count: int) -> str:
    found = text.count(old)
    if found != count:
        sys.exit(f"ERROR: drop_cufft: {name} has {found} of {old.strip()!r}, expected {count}; review it")
    return text.replace(old, new)


def _check_clean(cmake_text: str) -> None:
    if "cufft" in cmake_text.lower() or "istft_cuda_runtime" in cmake_text or "ENGINE_HAS_CUDA_ISTFT" in cmake_text:
        sys.exit("ERROR: drop_cufft: CMakeLists.txt still mentions cuFFT; review it")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.exit(__doc__)
    src = Path(argv[0])
    cmake = src / "CMakeLists.txt"
    istft = src / "src" / "framework" / "audio" / "istft_graph.cpp"
    for path in (cmake, istft):
        if not path.is_file():
            sys.exit(f"ERROR: drop_cufft: {path} is missing; review it")
    cmake_text = cmake.read_text(encoding="utf-8")
    istft_text = istft.read_text(encoding="utf-8")
    if istft_text.count(NEW_ERROR) == 2 and OLD_ERROR not in istft_text:
        _check_clean(cmake_text)  # a restamped export, never a half-edited tree
        print(f"drop_cufft: {src} already builds without cuFFT")
        return 0
    # Every edit and check in memory first, so a refusal leaves both files untouched.
    for old, new, count in CMAKE_EDITS:
        cmake_text = _edit(cmake.name, cmake_text, old, new, count)
    _check_clean(cmake_text)
    istft_text = _edit(istft.name, istft_text, OLD_ERROR, NEW_ERROR, 2)
    cmake.write_text(cmake_text, encoding="utf-8", newline="\n")
    istft.write_text(istft_text, encoding="utf-8", newline="\n")
    print(f"drop_cufft: {src} builds without cuFFT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
