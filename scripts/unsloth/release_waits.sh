#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#
# usage: release_waits.sh <full release tag>
# Succeeds while a published full release is still a prerelease because its slim package is missing.
# Not for one that a newer full release has overtaken, nor for one taken back: Studio knows that by "Withdrawn:" in its text.
set -euo pipefail
latest="$(gh release view --repo "$GITHUB_REPOSITORY" --json publishedAt --jq .publishedAt)"
published="$(gh release view "${1:?tag}" --repo "$GITHUB_REPOSITORY" --json isDraft,isPrerelease,body,publishedAt \
  --jq 'select((.isDraft | not) and .isPrerelease and ((.body // "") | test("(^|\n)[ \t]*withdrawn:"; "i") | not)) | .publishedAt')"
[[ "$published" > "$latest" ]]
