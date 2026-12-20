#!/usr/bin/env bash
# Rejoins the split Consilium bundle and checks every file against SHA256SUMS.
set -euo pipefail
cd "$(dirname "$0")"
B=consilium-linux_x86_64-py311.tar.gz
[ -f "$B" ] || cat "$B".part-* > "$B"
sha256sum -c SHA256SUMS
