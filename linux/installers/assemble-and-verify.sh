#!/usr/bin/env bash
# Rejoins the split JDK 25 and JDK 21 tarballs and checks every installer against SHA256SUMS.
set -euo pipefail
cd "$(dirname "$0")"
for J in OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz; do
  [ -f "$J" ] || cat "$J".part-* > "$J"
done
sha256sum -c SHA256SUMS
