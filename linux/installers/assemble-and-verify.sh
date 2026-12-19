#!/usr/bin/env bash
# Rejoins the split JDK 25 tarball and checks every installer against SHA256SUMS.
set -euo pipefail
cd "$(dirname "$0")"
J=OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz
[ -f "$J" ] || cat "$J".part-* > "$J"
sha256sum -c SHA256SUMS
