# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# The slim server for Windows x64 / ARM64: no ggml of its own, it runs on the DLLs of a llama.cpp package. ggml is
# built here only for its import libraries; package_bundle.py --accel slim leaves those DLLs out.
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Version,
    [Parameter(Mandatory)][string]$LlamaGgmlDir,
    [string]$LlamaGgmlCommit = '',
    [ValidateSet('x64', 'arm64')][string]$Arch = 'x64',
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = 'Stop'
$configureArgs = @('-S', $Source, '-B', $Build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    "-DAUDIOCPP_VERSION=$Version", '-DAUDIOCPP_LLAMA_RUNTIME=ON',
    "-DAUDIOCPP_GGML_SOURCE_DIR=$($LlamaGgmlDir -replace '\\', '/')", "-DAUDIOCPP_LLAMA_GGML_COMMIT=$LlamaGgmlCommit",
    '-DENGINE_ENABLE_CUDA=OFF', '-DENGINE_ENABLE_VULKAN=OFF', '-DENGINE_ENABLE_METAL=OFF', '-DENGINE_ENABLE_HIP=OFF',
    '-DGGML_OPENMP=OFF', '-DENGINE_ENABLE_NATIVE_CPU=OFF', '-DENGINE_BUILD_TESTS=OFF',
    '-DAUDIOCPP_STATIC_ESPEAK=ON', '-DAUDIOCPP_DEPLOYMENT_BUILD=ON', '-DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF')
if ($Arch -eq 'arm64') {
    $configureArgs += @("-DCMAKE_TOOLCHAIN_FILE=$PSScriptRoot/windows_arm64_native.cmake", '-DGGML_CPU_ARM_ARCH=armv8-a',
        '-DENGINE_ENABLE_OPENMP=OFF', '-DENGINE_ENABLE_LLAMAFILE=OFF')
}
& cmake @configureArgs @ExtraArgs
if ($LASTEXITCODE -ne 0) { throw 'slim configure failed' }
& cmake --build $Build --config Release --target audiocpp_server --parallel $env:NUMBER_OF_PROCESSORS
if ($LASTEXITCODE -ne 0) { throw 'slim build failed' }
exit 0
