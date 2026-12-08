#!/usr/bin/env bash
# Builds and checks a release, then packs it with checksums.
#   tools/release.sh 0.1.0                # PSPDEV must point to a pspdev toolchain (tools/build_psp.sh)
# Output in dist/:
#   ixcuore-microllm-<v>-src.tar.gz    the committed tree (git archive HEAD); before the first commit, every file
#                                      .gitignore allows. Same commit, same archive bytes
#   ixcuore-microllm-<v>-psp.zip       PSP/GAME/MICROLLM/EBOOT.PBP plus README, LICENSE, notices
#   SHA256SUMS
#   MODELS="a.bin b.bin" tools/release.sh 0.1.0   also copies those model files into dist/, so one
#                                      SHA256SUMS covers them (their licence notes: models/README.md)
# Run from a clean checkout; the script refuses to pack untracked changes when
# the repository has commits.
set -euo pipefail
cd "$(dirname "$0")/.."
v="${1:?usage: tools/release.sh VERSION}"
grep -q "MICROLLM_VERSION \"$v\"" include/microllm/lm.h || { echo "lm.h is not version $v"; exit 1; }
grep -q "^## $v" CHANGELOG.md || { echo "CHANGELOG.md has no section for $v"; exit 1; }
if git rev-parse -q --verify HEAD >/dev/null && [ -n "$(git status --porcelain)" ]; then
    echo "uncommitted changes: commit or stash them first"; exit 1
fi
for m in ${MODELS:-}; do   # checked before make clean, which deletes build/: keep models elsewhere
    [ -f "$m" ] || { echo "model file not found: $m"; exit 1; }
    case "$m" in build/*) echo "$m is under build/, which make clean deletes"; exit 1;; esac
done
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct 2>/dev/null || date -u -d 2026-12-07 +%s)}"

make clean >/dev/null
make
make test
PSPDEV="${PSPDEV:-/usr/local/pspdev}" PATH="${PSPDEV:-/usr/local/pspdev}/bin:$PATH" make psp

out="dist"
rm -rf "$out" && mkdir -p "$out"
name="ixcuore-microllm-$v"
# Source archive. With a commit: exactly the committed files, line endings and modes (git archive),
# whatever the checkout looks like on disk. Before the first commit: every file .gitignore allows,
# with normal modes.
if git rev-parse -q --verify HEAD >/dev/null; then
    git archive --format=tar --prefix="$name/" HEAD | gzip -9 -n > "$out/$name-src.tar.gz"
else
    { git ls-files; git ls-files --others --exclude-standard; } | sort -u | grep -v '^dist/' > "$out/files.txt"
    tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner --mode=go-w,a-x,a+X \
        --transform "s,^,$name/," -cf - -T "$out/files.txt" | gzip -9 -n > "$out/$name-src.tar.gz"
    rm "$out/files.txt"
fi

# PSP archive: fixed order and dates, so the same EBOOT gives the same zip
python3 - "$out/$name-psp.zip" "$SOURCE_DATE_EPOCH" <<'PY'
import sys, time, zipfile
from pathlib import Path
dest, epoch = sys.argv[1], int(sys.argv[2])
when = time.gmtime(max(epoch, 315532800))[:6]
files = [("PSP/GAME/MICROLLM/EBOOT.PBP", "platforms/psp/EBOOT.PBP"), ("README.md", "README.md"),
         ("LICENSE", "LICENSE"), ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md")]
files += sorted((str(p), str(p)) for p in Path("licenses").glob("*") if p.is_file())
with zipfile.ZipFile(dest, "w") as z:
    for arc, src in files:
        info = zipfile.ZipInfo(arc, when)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, Path(src).read_bytes())
PY
for m in ${MODELS:-}; do cp -- "$m" "$out/"; done
(cd "$out" && sha256sum -- * > SHA256SUMS && cat SHA256SUMS)
