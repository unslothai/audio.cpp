#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#
# usage: release_waits.sh <full release tag>
# Succeeds while a published full release is still a prerelease because its slim package is missing.
# A release that was taken back is a prerelease too: Studio knows it by a "Withdrawn: <reason>" line in its text.
set -euo pipefail
[ "$(gh release view "${1:?tag}" --repo "$GITHUB_REPOSITORY" --json isDraft,isPrerelease,body \
  --jq '(.isDraft | not) and .isPrerelease and ((.body // "") | test("(^|\n)[ \t]*withdrawn:[ \t]*\\S"; "i") | not)')" = true ]
