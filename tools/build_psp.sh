#!/usr/bin/env bash
# Builds platforms/psp/EBOOT.PBP. PSPDEV: the pspdev toolchain (default /usr/local/pspdev).
set -eu
cd "$(dirname "$0")/.."
export PSPDEV="${PSPDEV:-/usr/local/pspdev}"
export PATH="$PSPDEV/bin:$PATH"
make -C platforms/psp clean >/dev/null
make -C platforms/psp
sha256sum platforms/psp/EBOOT.PBP
