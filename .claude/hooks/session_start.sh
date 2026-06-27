#!/usr/bin/env bash
set -uo pipefail
branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo no-git)"
dirty="$(git status --short 2>/dev/null | wc -l | tr -d ' ')"
last_t="$(find . -maxdepth 2 -name 'T_phase*.md' -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n1 | cut -d' ' -f2-)"
echo "Quorum :: branch=${branch} :: dirty_files=${dirty} :: last_phase_doc=${last_t:-none}"
echo "Scope: docs/SCOPE.md | Conventions: CLAUDE.md"
