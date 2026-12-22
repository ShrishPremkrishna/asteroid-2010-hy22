#!/bin/sh
# One command that repeats the note: checks the files, runs both programs, rebuilds the PDF if tectonic is installed.
# Quick:  sh verify.sh          (about 215 ZTF files; the archive is slow, allow up to an hour the first time)
# Full:   sh verify.sh --full   (also the ordinary asteroids, about 440 more files)
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
out=${HY22_OUT:-rebuilt}
mkdir -p "$out"
export HY22_CACHE="${HY22_CACHE:-$PWD/cache}"
cp hy22.py coma.py frames.csv note.tex "$out/"
if [ "${1:-}" = "--full" ]; then set -- --controls; else set --; fi
python3 "$out/coma.py" "$@" > "$out/coma.txt"
cat "$out/coma.txt"
python3 "$out/hy22.py" > "$out/hy22.txt"
cat "$out/hy22.txt"
if command -v tectonic >/dev/null; then (cd "$out" && tectonic -X compile note.tex); fi
echo "Results are in $out. Compare them with expected/."
