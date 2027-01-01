#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Self-test for package_bundle.py / validate_bundle.py (stdlib, Linux, seconds).

    python3 scripts/unsloth/test_prebuilt_scripts.py
"""
from __future__ import annotations

import contextlib
import io
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import unittest.mock
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fix_cuda_graph_update  # noqa: E402
import package_bundle as pb  # noqa: E402
import validate_bundle as vb  # noqa: E402

COMMIT = "ac16661d144f00f84ea0483f3574c374c9868e2d"
ESPEAK = "4870adfa25b1a32b4361592f1be8a40337c58d6c"
TAG = "v0.8.2-audio8-perf-hotfix-unsloth.1"
UT = "v0.8.2-audio8-perf-hotfix"


def write_cufft_fixture(src: Path) -> Path:
    """Minimal upstream lines drop_cufft.py rewrites (two CUDA targets, one cuFFT link)."""
    block = ("if(ENGINE_ENABLE_CUDA)\n    target_sources({t} PRIVATE\n"
             "        src/framework/audio/istft_cuda_runtime.cu\n        src/rmvpe.cu\n    )\n"
             "    target_compile_definitions({t} PRIVATE ENGINE_HAS_CUDA ENGINE_HAS_CUDA_ISTFT=1)\n"
             "    target_link_libraries({t} PRIVATE {libs})\nendif()\n")
    cmake = src / "CMakeLists.txt"
    prior = cmake.read_text() if cmake.exists() else ""
    cmake.write_text(prior + block.format(t="engine_runtime", libs="CUDA::cudart CUDA::cufft")
                     + block.format(t="engine_tests", libs="CUDA::cudart"))
    graph = src / "src/framework/audio/istft_graph.cpp"
    graph.parent.mkdir(parents=True, exist_ok=True)
    graph.write_text(2 * '#else\n    throw std::runtime_error("CUDA ISTFT runtime was not built");\n')
    return graph


def write_cuda_graph_fixture(src: Path) -> Path:
    path = src / fix_cuda_graph_update.SOURCE
    path.parent.mkdir(parents=True)
    path.write_bytes(_cuda_graph_source(0).encode())
    return path


def _cuda_graph_source(side: int) -> str:
    return "// before\n" + "// between\n".join(edit[side] for edit in fix_cuda_graph_update.EDITS) + "// after\n"


def _quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a), buf.getvalue()


class PrebuiltScriptsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="acpp-selftest-"))
        self.bin = self.tmp / "bin"
        self.src = self.tmp / "src"
        (self.bin / "licenses" / "espeak-ng").mkdir(parents=True)
        (self.src / "cmake").mkdir(parents=True)
        # Any runnable ELF stands in for the server; its closure is the host's libc.
        shutil.copy2(shutil.which("true"), self.bin / "audiocpp_server")
        (self.bin / "espeak-ng-data.bin").write_bytes(b"\0" * 64)
        (self.bin / "audiocpp_espeak_pack").write_bytes(b"tool, never shipped")
        (self.bin / "licenses" / "espeak-ng" / "COPYING").write_text("GPL-3.0-or-later")
        (self.bin / "licenses" / "espeak-ng" / "espeak-ng-1.52.0.tar.gz").write_bytes(b"src")
        (self.bin / "licenses" / "espeak-ng" / "espeak_patch.cmake").write_text("patch")
        (self.src / "LICENSE").write_text("Apache-2.0")
        self._recipe("cmake", "1.52.0")
        self.dist = self.tmp / "dist"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _recipe(self, rel, version):
        path = self.src / rel / "espeak_static.cmake"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "ExternalProject_Add(x\n"
            f"    URL https://codeload.github.com/espeak-ng/espeak-ng/tar.gz/refs/tags/{version}\n"
            "    URL_HASH SHA256=" + "ab" * 32 + "\n")
        return path

    def _espeak_source_txt(self):
        asset = self.dist / f"audio-{TAG}-bin-ubuntu-x64-cpu.tar.gz"
        with tarfile.open(asset) as t:
            return t.extractfile("licenses/espeak-ng/SOURCE.txt").read().decode()

    def package(self, accel="cpu", os_name="linux", extra=()):
        argv = ["--bin-dir", str(self.bin), "--src-dir", str(self.src), "--out-dir", str(self.dist),
                "--tag", TAG, "--upstream-tag", UT, "--commit", COMMIT, "--os", os_name, "--arch", "x64",
                "--accel", accel, "--espeak-commit", ESPEAK, "--no-run", *extra]
        return _quiet(pb.main, argv)[0]

    def _source_with_espeak_pin(self, digest, rel="cmake/espeak_static.cmake"):
        self._source_with_recipes({rel: digest})

    def _source_with_recipes(self, pins):
        self.dist.mkdir(exist_ok=True)
        (self.tmp / "LICENSE").write_text("Apache-2.0")
        with tarfile.open(self.dist / f"audio.cpp-source-{TAG}.tar.gz", "w:gz") as t:
            t.add(self.tmp / "LICENSE", arcname="audio.cpp/LICENSE")
            for i, (rel, digest) in enumerate(pins.items()):
                recipe = self.tmp / f"espeak_static.{i}.cmake"
                recipe.write_text(
                    "    URL file://%s/refs/tags/1.52.0\n    URL_HASH SHA256=%s\n" % (self.tmp, digest))
                t.add(recipe, arcname=f"audio.cpp/{rel}")
        (self.tmp / "refs/tags").mkdir(parents=True, exist_ok=True)
        (self.tmp / "refs/tags/1.52.0").write_bytes(b"espeak")

    def test_espeak_source_is_published_once_and_verified(self):
        self._source_with_espeak_pin(hashlib.sha256(b"espeak").hexdigest())
        argv = ["--emit-espeak-source", "--dist", str(self.dist), "--tag", TAG]
        self.assertEqual(_quiet(pb.main, argv)[0], 0)
        self.assertEqual((self.dist / pb.espeak_source_asset(TAG)).read_bytes(), b"espeak")
        self._source_with_espeak_pin("0" * 64)
        (self.dist / pb.espeak_source_asset(TAG)).unlink()
        with self.assertRaises(SystemExit):
            _quiet(pb.main, argv)
        self.assertFalse((self.dist / pb.espeak_source_asset(TAG)).exists())

    def test_espeak_source_reads_both_recipe_layouts(self):
        good = hashlib.sha256(b"espeak").hexdigest()
        argv = ["--emit-espeak-source", "--dist", str(self.dist), "--tag", TAG]
        for rel in ("cmake/espeak_static.cmake", "tools/cmake/espeak_static.cmake"):
            with self.subTest(rel=rel):
                self._source_with_espeak_pin(good, rel)
                self.assertEqual(_quiet(pb.main, argv)[0], 0)
                (self.dist / pb.espeak_source_asset(TAG)).unlink()
        # Both present: the current cmake/ recipe wins; the stale pin would fail the hash.
        self._source_with_recipes({"cmake/espeak_static.cmake": good,
                                   "tools/cmake/espeak_static.cmake": "0" * 64})
        self.assertEqual(_quiet(pb.main, argv)[0], 0)

    def test_espeak_source_needs_the_recipe_at_its_exact_path(self):
        argv = ["--emit-espeak-source", "--dist", str(self.dist), "--tag", TAG]
        good = hashlib.sha256(b"espeak").hexdigest()
        for pins in ({"external/x/cmake/espeak_static.cmake": good}, {}):
            with self.subTest(pins=list(pins)):
                self._source_with_recipes(pins)
                with self.assertRaises(SystemExit):
                    _quiet(pb.main, argv)
                self.assertFalse((self.dist / pb.espeak_source_asset(TAG)).exists())

    def test_package_reads_both_recipe_layouts(self):
        (self.src / "cmake" / "espeak_static.cmake").unlink()
        self._recipe("tools/cmake", "1.51.0")
        self.assertEqual(self.package(), 0)
        self.assertIn("eSpeak-ng version: 1.51.0", self._espeak_source_txt())
        self._recipe("cmake", "1.52.0")
        shutil.rmtree(self.dist)
        self.assertEqual(self.package(), 0)
        self.assertIn("eSpeak-ng version: 1.52.0", self._espeak_source_txt())
        for rel in ("cmake", "tools/cmake"):
            (self.src / rel / "espeak_static.cmake").unlink()
        shutil.rmtree(self.dist)
        with self.assertRaises(SystemExit):
            self.package()

    def test_package_layout_and_info(self):
        self.assertEqual(self.package(), 0)
        asset = self.dist / f"audio-{TAG}-bin-ubuntu-x64-cpu.tar.gz"
        with tarfile.open(asset) as t:
            names = set(t.getnames())
            info = json.loads(t.extractfile(pb.INFO_NAME).read())
            first = t.extractfile("BUILD_INFO.txt").read().decode().splitlines()[0]
            source = t.extractfile("licenses/espeak-ng/SOURCE.txt").read().decode()
        self.assertIn("audiocpp_server", names)
        self.assertIn("espeak-ng-data.bin", names)
        self.assertNotIn("audiocpp_espeak_pack", names)
        self.assertEqual(first, pb.FINGERPRINT)
        self.assertIn(ESPEAK, source)
        self.assertIn(f"https://github.com/unslothai/audio.cpp/releases/download/{TAG}/"
                      f"{pb.espeak_source_asset(TAG)}", source)
        self.assertNotIn("licenses/espeak-ng/espeak-ng-1.52.0.tar.gz", names)
        self.assertIn("licenses/espeak-ng/espeak_patch.cmake", names)
        # The keys Studio's install record uses, with its values.
        self.assertEqual((info["component"], info["backend"], info["os"], info["espeak"],
                          info["server_relpath"], info["asset"]),
                         ("audio.cpp", "cpu", "linux", True, "audiocpp_server", asset.name))

    def test_backend_mapping_matches_installer(self):
        self.assertEqual(pb.backend_for("macos", "x64", "metal"), "cpu")
        self.assertEqual(pb.backend_for("macos", "arm64", "metal"), "metal")
        self.assertEqual(pb.backend_for("linux", "x64", "cuda13"), "cuda")
        self.assertEqual(pb.backend_for("linux", "x64", "cpu-portable"), "cpu")

    def test_cuda_needs_runtime_line(self):
        with self.assertRaises(SystemExit):
            self.package(accel="cuda12")
        self.assertEqual(self.package(accel="cuda12", extra=["--runtime-line", "cuda12"]), 0)

    def test_forbidden_runtime_refused(self):
        # A CUDA runtime the build left beside the server and the server NEEDs
        # must still not ship: the lean contract wins over the closure walk.
        shutil.copy2(shutil.which("true"), self.bin / "libcudart.so.12")
        real = pb._elf_needed
        pb._elf_needed = lambda path: ["libcudart.so.12"] if path.name == "audiocpp_server" else []
        try:
            with self.assertRaises(SystemExit):
                pb.curate("linux", self.bin, Path(tempfile.mkdtemp(dir=self.tmp)))
        finally:
            pb._elf_needed = real
        self.assertTrue(pb.FORBIDDEN_IN_BUNDLE.match("libnccl.so.2"))
        self.assertTrue(pb.FORBIDDEN_IN_BUNDLE.match("cublas64_12.dll"))
        self.assertFalse(pb.FORBIDDEN_IN_BUNDLE.match("libggml-cuda.so"))

    def test_libgomp_ships_with_its_license(self):
        host = shutil.copy2(shutil.which("true"), self.tmp / "libgomp.so.1.0.0")
        real = pb._elf_needed

        def license_stub(dest):
            dest.mkdir(parents=True)
            (dest / "copyright").write_text("GPL-3.0 with the GCC Runtime Library Exception")

        needs = unittest.mock.patch.object(
            pb, "_elf_needed", lambda path: ["libgomp.so.1"] if path.name == "audiocpp_server" else real(path))
        with needs, unittest.mock.patch.object(pb, "_host_library", return_value=Path(host)), \
                unittest.mock.patch.object(pb, "write_libgomp_license", license_stub):
            self.assertEqual(self.package(), 0)
        with tarfile.open(self.dist / f"audio-{TAG}-bin-ubuntu-x64-cpu.tar.gz") as t:
            self.assertTrue(t.getmember("libgomp.so.1").isfile())
            self.assertIn("licenses/libgomp/copyright", t.getnames())
        with needs, unittest.mock.patch.object(pb, "_host_library", return_value=None), \
                self.assertRaises(SystemExit):
            pb.curate("linux", self.bin, Path(tempfile.mkdtemp(dir=self.tmp)))

    @unittest.skipUnless(Path("/usr/share/doc/libgomp1/copyright").is_file(), "needs the libgomp1 package")
    def test_libgomp_source_names_the_exact_version(self):
        # dpkg-query prints one line per installed architecture (amd64 + i386).
        line = "gcc-16 16-20260315-1ubuntu1~22~ppa1\n"
        with unittest.mock.patch.object(pb, "_run", return_value=line * 2):
            pb.write_libgomp_license(self.tmp / "gomp")
        text = (self.tmp / "gomp/SOURCE.txt").read_text()
        self.assertIn("version:        16-20260315-1ubuntu1~22~ppa1\n", text)
        self.assertIn("/ubuntu/test/+packages?field.name_filter=gcc-16\n", text)
        self.assertIn("/ubuntu/+source/gcc-16/16-20260315-1ubuntu1~22~ppa1\n", text)
        self.assertTrue((self.tmp / "gomp/copyright").is_file())

    @unittest.skipUnless(shutil.which("gcc"), "needs a compiler")
    def test_validator_refuses_a_missing_libgomp(self):
        root = self.tmp / "omp"
        root.mkdir()
        (self.tmp / "omp.c").write_text("#include <omp.h>\nint main(void){return omp_get_max_threads() < 1;}\n")
        subprocess.run(["gcc", "-fopenmp", str(self.tmp / "omp.c"), "-o", str(root / "audiocpp_server")], check=True)
        for present, expected in ((False, 1), (True, 0)):
            if present:
                shutil.copy2(pb._host_library(pb.LIBGOMP), root / pb.LIBGOMP)
            vb.failures.clear()
            _, out = _quiet(vb.closure_linux, root, None, None, [])
            self.assertEqual(len(vb.failures), expected, out)
        vb.failures.clear()

    @unittest.skipUnless(shutil.which("gcc"), "needs a compiler")
    def test_slim_bundle_names_its_llama_package(self):
        llama, tree = self.tmp / "llama", "678ce19d17afffbb20abce2c5fe042a8cb8c6987"
        llama.mkdir()

        def lib(name, soname, *links):
            (self.tmp / "l.c").write_text(f"int {name}(void) {{ return 1; }}\n")
            subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,--no-as-needed", f"-Wl,-soname,{soname}", str(self.tmp / "l.c"),
                            "-o", str(llama / soname), *map(str, links)], check=True)

        lib("omp", "libomp.so.5")
        lib("base", "libggml-base.so.2", llama / "libomp.so.5")
        lib("ggml", "libggml.so.2", llama / "libggml-base.so.2")
        lib("cuda", "libggml-cuda.so", llama / "libggml-base.so.2")
        (self.tmp / "m.c").write_text("int main(void) { return 0; }\n")

        def server(*more):
            subprocess.run(["gcc", "-Wl,--no-as-needed", str(self.tmp / "m.c"), "-o", str(self.bin / "audiocpp_server"),
                            str(llama / "libggml.so.2"), str(llama / "libggml-base.so.2"), *more], check=True)

        # What a build that compiled ggml only to link against leaves behind must not ship.
        shutil.copy2(llama / "libggml-base.so.2", self.bin)
        (self.tmp / "ggml").mkdir()
        (self.tmp / "ggml/CMakeLists.txt").write_text(
            "set(GGML_VERSION_MAJOR 2)\nset(GGML_VERSION_MINOR 1)\nset(GGML_VERSION_PATCH 0)\n")
        extra = ["--llama-dir", str(llama), "--llama-ggml-dir", str(self.tmp / "ggml"),
                 "--llama-tag", "b14000-mix-4a00bd3", "--llama-ggml-tree", tree]
        server()
        with self.assertRaises(SystemExit):
            self.package("slim", extra=extra[:-2])
        # A server linking LLVM's OpenMP is refused: llama.cpp's CUDA packages do not carry it.
        server(str(llama / "libomp.so.5"))
        with self.assertRaises(SystemExit):
            self.package("slim", extra=extra)
        shutil.copy2(pb._host_library(pb.LIBGOMP), llama / pb.LIBGOMP)
        server(str(llama / pb.LIBGOMP))
        self.assertEqual(self.package("slim", extra=extra), 0)
        bundle = self.dist / f"audio-{TAG}-bin-ubuntu-x64-slim.tar.gz"
        with tarfile.open(bundle) as t:
            self.assertFalse([n for n in t.getnames() if "ggml" in n or "libomp" in n])
            self.assertIn(pb.LIBGOMP, t.getnames())
        _quiet(pb.main, ["--emit-manifest", "--dist", str(self.dist), "--tag", TAG, "--upstream-tag", UT, "--commit", COMMIT])
        entry = json.loads((self.dist / pb.MANIFEST_NAME).read_text())["artifacts"][0]
        self.assertEqual((entry["install_kind"], entry["backend"], entry["requires_ggml_tree"]), ("slim", "slim", tree))
        self.assertEqual((entry["requires_ggml_version"], entry["requires_ggml_commit"]), ("2.1.0", "4a00bd3"))
        self.assertEqual(entry["requires_ggml_sonames"], ["libggml-base.so.2", "libggml.so.2", "libomp.so.5"])
        # --llama-dir may be relative, and --version runs from another directory.
        (self.tmp / "m.c").write_text('#include <stdio.h>\nint main(void) { puts("v1"); return 0; }\n')
        server()
        self.assertEqual(pb._server_version(self.bin, "linux", Path(os.path.relpath(llama))), "v1")
        for missing, failures in ((None, 0), ("libomp.so.5", 1)):
            if missing:
                (llama / missing).unlink()
            root = Path(tempfile.mkdtemp(dir=self.tmp))
            vb.failures.clear()
            here = vb.unpack(bundle, root)
            (llama / "libggml-cpp.so").write_bytes(b"\x7fELF but broken: not ours to judge")
            added, out = _quiet(vb.wire_ggml, here, llama)
            self.assertEqual(len(vb.failures), failures, out)
            _, out = _quiet(vb.closure_linux, here, None, None, [], added)
            self.assertNotIn("libggml-cpp.so", out)
            self.assertEqual(len(vb.failures), 2 * failures, out)  # the server's closure misses it as well
        vb.failures.clear()

    def test_validating_a_slim_directory_leaves_it_alone(self):
        self.assertEqual(self.package(), 0)
        root, llama = self.tmp / "unpacked", self.tmp / "llama"
        with tarfile.open(self.dist / f"audio-{TAG}-bin-ubuntu-x64-cpu.tar.gz") as t:
            t.extractall(root)
        llama.mkdir()
        (llama / "libggml.so.1").write_bytes(b"")
        before = sorted(p.name for p in root.iterdir())
        vb.failures.clear()
        _quiet(vb.main, ["--bundle", str(root), "--ggml-dir", str(llama), "--no-run"])
        vb.failures.clear()
        self.assertEqual(sorted(p.name for p in root.iterdir()), before)

    def test_intel_mac_backend(self):
        self.assertEqual([pb.backend_for("macos", "x64", a) for a in ("metal", "slim")], ["cpu", "slim"])

    def test_repack_records_the_signed_server(self):
        bundle = self.tmp / "bundle"
        (bundle / "licenses").mkdir(parents=True)
        (bundle / "licenses/COPYING").write_text("GPL")
        (bundle / "audiocpp_server.exe").write_bytes(b"MZ signed")
        asset = f"audio-{TAG}-bin-windows-arm64-slim.zip"
        info = {"asset": asset, "server_sha256": "0" * 64, "requires_llama_tag": "b1-mix-2"}
        (bundle / pb.INFO_NAME).write_text(json.dumps(info))
        argv = ["--repack", str(bundle), "--out-dir", str(self.dist)]
        self.assertEqual(_quiet(pb.main, argv)[0], 0)
        self.assertEqual(pb.read_embedded_info(self.dist / asset),
                         {**info, "server_sha256": hashlib.sha256(b"MZ signed").hexdigest()})
        with zipfile.ZipFile(self.dist / asset) as z:
            self.assertEqual(sorted(z.namelist()), [pb.INFO_NAME, "audiocpp_server.exe", "licenses/COPYING"])
        for bad in ("../x.zip", "audio-x/../../y-bin-windows-x64-slim.zip", "audio-x\\..\\y-bin-windows-x64-slim.zip"):
            (bundle / pb.INFO_NAME).write_text(json.dumps({"asset": bad}))
            with self.assertRaises(SystemExit, msg=bad):
                _quiet(pb.main, argv)

    def test_every_resolved_value_is_checked_before_use(self):
        """They end up in the command lines of later jobs, so the checks of the workflow run here on bad values."""
        text = (HERE.parents[1] / ".github/workflows/unsloth-prebuilt-slim.yml").read_text(encoding="utf-8")
        resolve = text.partition("        id: r\n")[2].partition("\n      - name:")[0]
        checks = "\n".join(line.strip() for line in resolve.splitlines() if "SAFE='" in line or "=~" in line)
        good = {"FULL": "v0.9.9-unsloth.2", "LT": "b13656-mix-4a00bd3", "UT": "v0.9.9",
                "COMMIT": "a" * 40, "ESPEAK": "b" * 40, "TREE": "c" * 40}

        def passes(values):
            return subprocess.run(["bash", "-c", checks], env={**os.environ, **values}, capture_output=True).returncode == 0

        self.assertTrue(passes(good))
        for name in good:
            for bad in ("", "x'; id; #", f"{good[name]}\nx'; id; #", "$(id)", "a b"):
                self.assertFalse(passes({**good, name: bad}), (name, bad))

    @unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
    def test_a_full_release_waits_only_for_its_slim_package(self):
        gh = self.tmp / "fake-gh" / "gh"
        gh.parent.mkdir()
        gh.write_text('#!/bin/sh\nfor last; do :; done\n[ "$3" = v1 ] || RELEASE="$LATEST"\nprintf %s "$RELEASE" | jq -r "$last"\n')
        gh.chmod(0o755)

        def waits(draft, prerelease, body, latest="2026-12-25T11:50:14Z"):
            release = json.dumps({"isDraft": draft, "isPrerelease": prerelease, "body": body,
                                  "publishedAt": "2026-12-30T02:55:36Z"})
            env = {**os.environ, "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}", "RELEASE": release,
                   "LATEST": json.dumps({"publishedAt": latest}),
                   "GITHUB_REPOSITORY": "unslothai/audio.cpp"}
            return subprocess.run(["bash", str(HERE / "release_waits.sh"), "v1"], env=env).returncode == 0

        self.assertTrue(waits(False, True, "Automated prebuilt.\nIt was not withdrawn: all is well."))
        self.assertTrue(waits(False, True, None))
        self.assertFalse(waits(False, False, "Automated prebuilt."))
        self.assertFalse(waits(True, True, "Automated prebuilt."))
        self.assertFalse(waits(False, True, "Automated prebuilt.\n\nWithdrawn: songs were silent."))
        self.assertFalse(waits(False, True, "Withdrawn:\nSongs were silent."))
        self.assertFalse(waits(False, True, "Automated prebuilt.", latest="2026-12-30T09:00:00Z"))

    def test_studio_sees_a_full_release_only_with_its_slim_package(self):
        flows = HERE.parents[1] / ".github/workflows"
        full = (flows / "unsloth-prebuilt.yml").read_text(encoding="utf-8")
        published = re.findall(r'gh release (?:create|edit) "\$TAG"(?:[^\n]*\\\n)*[^\n]*', full)
        self.assertEqual(len(published), 2)
        for command in published:
            self.assertIn("--prerelease --latest=false", command)
        slim = (flows / "unsloth-prebuilt-slim.yml").read_text(encoding="utf-8")
        self.assertLess(slim.index('gh release edit "$TAG"'), slim.index('gh release edit "$FULL"'))
        # A retry finds the slim package published: resolve's publish is false then, and the release would wait forever.
        promote = slim.partition("\n  promote:\n")[2].partition("\n  alert:\n")[0]
        self.assertIn("\n    if: github.event_name != 'workflow_dispatch' || inputs.publish\n", promote)
        self.assertIn("group: slim-promote,", promote)
        self.assertIn('gh release edit "$FULL"', promote)
        for text, tag in ((full, "$TAG"), (slim, "$FULL")):
            self.assertIn(f'tooling/scripts/unsloth/release_waits.sh "{tag}"', text)

    def test_slim_build_job_gets_no_secret(self):
        text = (HERE.parents[1] / ".github/workflows/unsloth-prebuilt-slim.yml").read_text(encoding="utf-8")
        jobs = dict(re.findall(r"^  (\w+):\n((?:(?:    .*)?\n)+)", text.partition("\njobs:\n")[2], re.M))
        self.assertIn("release-signing", jobs["sign"])
        for word in ("secrets.", "release-signing"):
            self.assertEqual([name for name, body in jobs.items() if word in body], ["sign"])
        head = jobs["build"].partition("    steps:\n")[0]
        self.assertNotIn("github.token", head)
        self.assertNotIn("build_", jobs["sign"])

    def test_slim_mac_steps_end_before_their_job(self):
        """A job out of time is cancelled, which would skip signing and publishing; a step out of time only fails the Mac job."""
        text = (HERE.parents[1] / ".github/workflows/unsloth-prebuilt-slim.yml").read_text(encoding="utf-8")
        build = text.partition("\n  build:\n")[2].partition("\n  sign:\n")[0]
        limit = r"timeout-minutes: \$\{\{ matrix\.os == 'macos' && (\d+) \|\|"
        head, *steps = build.split("\n      - ")
        limits = [int(m[1]) for step in steps if (m := re.search(limit, step))]
        self.assertEqual(len(limits), 4)
        self.assertLessEqual(sum(limits) + 15, int(re.search(limit, head)[1]))

    def test_slim_uses_ccache_only_where_it_is_installed(self):
        text = (HERE.parents[1] / ".github/workflows/unsloth-prebuilt-slim.yml").read_text(encoding="utf-8")
        self.assertRegex(text, r"- name: ccache\n        if: .*matrix\.runner != 'macos-15-intel'\n")
        self.assertRegex(text, r"EXTRA_CMAKE_ARGS: \$\{\{ matrix\.runner != 'macos-15-intel' && '[^']*=ccache' \|\| '' \}\}")

    def test_cudart_zip_and_aggregate(self):
        self.assertEqual(self.package(), 0)
        rt = self.tmp / "cudart"
        rt.mkdir()
        for n in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"):
            (rt / n).write_bytes(b"MZ")
        self.assertEqual(_quiet(pb.main, ["--cudart-dir", str(rt), "--out-dir", str(self.dist), "--tag", TAG,
                                          "--arch", "x64", "--accel", "cuda13"])[0], 0)
        (self.dist / f"audio.cpp-source-{TAG}.tar.gz").write_bytes(b"src")
        (self.dist / pb.espeak_source_asset(TAG)).write_bytes(b"espeak")
        self.assertEqual(_quiet(pb.main, ["--emit-manifest", "--emit-sha256", "--dist", str(self.dist),
                                          "--tag", TAG, "--upstream-tag", UT, "--commit", COMMIT])[0], 0)
        man = json.loads((self.dist / pb.MANIFEST_NAME).read_text())
        sha = json.loads((self.dist / pb.SHA256_NAME).read_text())
        kinds = sorted(a["kind"] for a in man["artifacts"])
        self.assertEqual(kinds, ["bundle", "cuda-runtime"])
        self.assertEqual(sha["artifacts"][f"audio-{TAG}-cudart-windows-x64-cuda13.zip"]["kind"],
                         "windows-x64-cuda13-cuda-runtime")
        self.assertIn(pb.MANIFEST_NAME, sha["artifacts"])
        self.assertIn(f"audio.cpp-source-{TAG}.tar.gz", sha["artifacts"])
        self.assertEqual(sha["artifacts"][pb.espeak_source_asset(TAG)]["kind"], "source")
        # A stray DLL in the runtime dir is refused; cuFFT is not linked any more.
        for stray in ("nvrtc64_130_0.dll", "cufft64_12.dll"):
            (rt / stray).write_bytes(b"MZ")
            with self.assertRaises(SystemExit):
                _quiet(pb.main, ["--cudart-dir", str(rt), "--out-dir", str(self.dist), "--tag", TAG,
                                 "--arch", "x64", "--accel", "cuda13"])
            (rt / stray).unlink()

    def test_drop_cufft(self):
        import drop_cufft
        src = self.tmp / "cufft-src"
        src.mkdir()
        graph = write_cufft_fixture(src)
        for _ in range(2):  # restamping is a no-op
            self.assertEqual(_quiet(drop_cufft.main, [str(src)])[0], 0)
        out = (src / "CMakeLists.txt").read_text()
        self.assertNotIn("cufft", out.lower())
        self.assertNotIn("ENGINE_HAS_CUDA_ISTFT", out)
        self.assertIn("src/rmvpe.cu", out)
        self.assertEqual(graph.read_text().count("cuFFT is not supported"), 2)
        # Upstream moved: refuse, and leave both files as they were.
        for name, extra in (("graph", None), ("cmake", "target_link_libraries(x CUDA::cufft)\n")):
            fresh = self.tmp / f"cufft-drift-{name}"
            fresh.mkdir()
            graph = write_cufft_fixture(fresh)
            if extra:
                (fresh / "CMakeLists.txt").write_text((fresh / "CMakeLists.txt").read_text() + extra)
            else:
                graph.write_text(drop_cufft.OLD_ERROR)
            before = [(fresh / "CMakeLists.txt").read_text(), graph.read_text()]
            with self.assertRaises(SystemExit) as cm:
                _quiet(drop_cufft.main, [str(fresh)])
            self.assertIn("review it", str(cm.exception))
            self.assertEqual([(fresh / "CMakeLists.txt").read_text(), graph.read_text()], before)
        # A half-stamped tree (CMake still linking cuFFT) is never passed as already stamped.
        (src / "CMakeLists.txt").write_text("target_link_libraries(x CUDA::cufft)\n")
        with self.assertRaises(SystemExit):
            _quiet(drop_cufft.main, [str(src)])
        self.assertFalse(vb.WIN_HOST_IMPORTS.match("cufft64_12.dll"))

    def test_fix_cuda_graph_update(self):
        fix, src = fix_cuda_graph_update, self.tmp / "graph-src"
        path = write_cuda_graph_fixture(src)
        for _ in range(2):
            self.assertEqual(_quiet(fix.main, [str(src)])[0], 0)
            self.assertEqual(path.read_bytes().decode(), _cuda_graph_source(1))
        for old, _ in fix.EDITS:
            moved = _cuda_graph_source(0).replace(old, "// moved\n").encode()
            path.write_bytes(moved)
            with self.assertRaises(SystemExit) as cm:
                _quiet(fix.main, [str(src)])
            self.assertIn("review it", str(cm.exception))
            self.assertEqual(path.read_bytes(), moved)

    def test_aggregate_refuses_foreign_tag(self):
        self.assertEqual(self.package(), 0)
        with self.assertRaises(SystemExit):
            _quiet(pb.main, ["--emit-manifest", "--dist", str(self.dist), "--tag", "v9-unsloth.1",
                             "--upstream-tag", UT, "--commit", COMMIT])
        # A leftover runtime zip from another tag is refused too.
        (self.dist / "audio-v9-unsloth.1-cudart-windows-arm64-cuda13.zip").write_bytes(b"PK")
        with self.assertRaises(SystemExit):
            _quiet(pb.main, ["--emit-manifest", "--dist", str(self.dist), "--tag", TAG,
                             "--upstream-tag", UT, "--commit", COMMIT])

    def test_validate_static_pass_and_branding_fail(self):
        self.assertEqual(self.package(), 0)
        asset = self.dist / f"audio-{TAG}-bin-ubuntu-x64-cpu.tar.gz"
        vb.failures.clear()
        rc, out = _quiet(vb.main, ["--bundle", str(asset), "--no-run"])
        self.assertEqual(rc, 0, out)
        # Unbranded copy: the gate must fail.
        work = self.tmp / "unbranded"
        with tarfile.open(asset) as t:
            t.extractall(work, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(work)
        (work / "BUILD_INFO.txt").write_text("not branded\n")
        vb.failures.clear()
        rc, out = _quiet(vb.main, ["--bundle", str(work), "--no-run"])
        self.assertEqual(rc, 1)
        self.assertIn("fingerprint", out)
        vb.failures.clear()

    @staticmethod
    def _pe_importing(path: Path, dll: str) -> Path:
        # Minimal PE32+ with one import descriptor naming dll.
        data = bytearray(0x400)
        data[:2] = b"MZ"
        data[0x3C:0x40] = (0x80).to_bytes(4, "little")
        data[0x80:0x84] = b"PE\0\0"
        data[0x86:0x88] = (1).to_bytes(2, "little")          # one section
        data[0x94:0x96] = (0xF0).to_bytes(2, "little")       # optional header size
        opt = 0x98
        data[opt:opt + 2] = (0x20B).to_bytes(2, "little")    # PE32+
        dd = opt + 112
        data[dd + 8:dd + 16] = (0x1000).to_bytes(4, "little") + (40).to_bytes(4, "little")
        sec = opt + 0xF0
        data[sec + 8:sec + 24] = b"".join(x.to_bytes(4, "little") for x in (0x200, 0x1000, 0x200, 0x200))
        data[0x200 + 12:0x200 + 16] = (0x1100).to_bytes(4, "little")
        name = dll.encode() + b"\0"
        data[0x300:0x300 + len(name)] = name
        path.write_bytes(bytes(data))
        return path

    def test_pe_import_parser(self):
        p = self._pe_importing(self.tmp / "x.dll", "FOO.dll")
        self.assertEqual(vb._pe_imports(p), ["FOO.dll"])
        self.assertTrue(vb.WIN_HOST_IMPORTS.match("cudart64_12.dll"))
        self.assertTrue(vb.WIN_HOST_IMPORTS.match("vulkan-1.dll"))
        self.assertFalse(vb.WIN_HOST_IMPORTS.match("ggml-cuda.dll"))

    def test_windows_closure_needs_app_local_msvc_runtime(self):
        system32 = self.tmp / "Windows" / "System32"
        system32.mkdir(parents=True)
        for dll in ("KERNEL32.dll", "VCOMP140.DLL"):
            (system32 / dll).write_bytes(b"MZ")
        root = self.tmp / "bundle"
        root.mkdir()
        self._pe_importing(root / "audiocpp_server.exe", "KERNEL32.dll")
        self._pe_importing(root / "ggml-cpu.dll", "VCOMP140.DLL")
        with unittest.mock.patch.dict("os.environ", {"SystemRoot": str(self.tmp / "Windows")}):
            vb.failures.clear()
            _quiet(vb.closure_windows, root)
            self.assertEqual(vb.failures, ["ggml-cpu.dll imports VCOMP140.DLL: the MSVC runtime must ship in the bundle"])
            self._pe_importing(root / "vcomp140.dll", "KERNEL32.dll")
            vb.failures.clear()
            _quiet(vb.closure_windows, root)
            self.assertEqual(vb.failures, [])
        self.assertTrue(vb.WIN_APP_LOCAL_IMPORTS.match("vcruntime140_1.dll"))
        self.assertTrue(vb.WIN_APP_LOCAL_IMPORTS.match("MSVCP140_ATOMIC_WAIT.dll"))
        self.assertFalse(vb.WIN_APP_LOCAL_IMPORTS.match("ucrtbase.dll"))

    def test_zip_keeps_exec_bit(self):
        stage = self.tmp / "stage"
        stage.mkdir()
        (stage / "audiocpp_server.exe").write_bytes(b"MZ")
        out = self.tmp / "a.zip"
        pb._zip(stage, out)
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.getinfo("audiocpp_server.exe").external_attr >> 16, 0o755)

    def _stamp_tree(self, name, patch_dir):
        cm = self.tmp / name
        cm.mkdir()
        (cm / "CMakeLists.txt").write_text(
            'set(AUDIOCPP_GIT_SHA "unknown")\nset(AUDIOCPP_GIT_DATE "unknown")\nif (GIT_FOUND)\nendif()\n')
        write_cufft_fixture(cm)
        write_cuda_graph_fixture(cm)
        patch = cm / patch_dir / "espeak_patch.cmake" if patch_dir else None
        if patch:
            patch.parent.mkdir(parents=True)
            patch.write_text(
                '# upstream behavior stays\n# BEGIN UNSLOTH_WINDOWS_COMPAT\n# obsolete\n# END UNSLOTH_WINDOWS_COMPAT\n')
        r = subprocess.run(["bash", str(HERE / "stamp_source.sh"), str(cm), COMMIT, "2026-09-24"],
                           capture_output=True, text=True)
        return cm, patch, r

    def test_stamp_script(self):
        for patch_dir in ("cmake", "tools/cmake"):
            with self.subTest(patch_dir=patch_dir):
                cm, patch, r = self._stamp_tree("stamp-" + patch_dir.replace("/", "-"), patch_dir)
                self.assertEqual(r.returncode, 0, r.stderr)
                text = (cm / "CMakeLists.txt").read_text()
                self.assertIn('set(AUDIOCPP_GIT_SHA "ac16661")', text)
                self.assertIn('EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git"', text)
                self.assertNotIn("cufft", text.lower())
                graph = (cm / "src/framework/audio/istft_graph.cpp").read_text()
                self.assertEqual(graph.count("cuFFT is not supported"), 2)
                cuda = cm / fix_cuda_graph_update.SOURCE
                self.assertEqual(cuda.read_bytes().decode(), _cuda_graph_source(1))
                stamped_patch = patch.read_text()
                self.assertIn("# upstream behavior stays", stamped_patch)
                self.assertNotIn("# obsolete", stamped_patch)
                self.assertIn("#include <io.h>", stamped_patch)
                self.assertEqual(stamped_patch.count("# BEGIN UNSLOTH_WINDOWS_COMPAT"), 1)
        shutil.rmtree(cm / "external")
        r = subprocess.run(["bash", str(HERE / "stamp_source.sh"), str(cm), COMMIT, "2026-09-24"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("fix_cuda_graph_update", r.stderr)
        # A tree inside another checkout: the patch must not be skipped.
        subprocess.run(["git", "init", "-q", str(self.tmp)], check=True)
        mimi = cm / "src/framework/codecs/mimi_decoder_runtime.cpp"
        mimi.parent.mkdir(parents=True, exist_ok=True)
        mimi.write_text("// upstream moved on\n")
        r = subprocess.run(["bash", str(HERE / "stamp_source.sh"), str(cm), COMMIT, "2026-09-24"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("mimi_decoder_runtime.cpp", r.stderr)
        _, _, r = self._stamp_tree("stamp-none", None)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("could not find espeak_patch.cmake", r.stderr)
        (cm / "CMakeLists.txt").write_text("project(x)\n")
        r = subprocess.run(["bash", str(HERE / "stamp_source.sh"), str(cm), COMMIT, "2026-09-24"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
