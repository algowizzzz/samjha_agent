#!/usr/bin/env bash
# Offline install on Linux x86_64, Python 3.13, glibc 2.28+ (RHEL/Rocky 8+, Ubuntu 20.04+, Debian 10+).
# Usage: linux/install.sh agent-sajha|wcr|data-core   (run inside an activated venv)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
set_name="${1:?usage: $0 agent-sajha|wcr|data-core}"
python -m pip install --no-index --find-links "$here/wheels" -r "$here/$set_name/requirements.lock.txt"
