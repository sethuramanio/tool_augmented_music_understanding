#!/usr/bin/env bash
# Fetch TimGM6mb.sf2, the soundfont every Suite C stimulus was rendered with.
#
# The .sf2 is 5.7 MB and is gitignored, like the renders themselves. It is NOT
# interchangeable: the tool_report fields of scale/structure items are derived
# by chroma analysis of the rendered audio, so a different soundfont -- or even
# a different fluidsynth build -- can change them and make new runs
# incomparable with the published numbers. Verify the checksum below.
#
#   bash experiments/scripts/fetch_soundfont.sh
#   # then:  conda create -p <prefix> -c conda-forge fluidsynth
#   #        PATH=<prefix>/bin:$PATH python scripts/regenerate_stimuli.py --kind motif
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/assets/soundfonts"
SHA256=c5378b62028c920cb11e4803327983fee2f2cdff5dc89c708e39da417e51c854
URL=http://deb.debian.org/debian/pool/main/t/timgm6mb-soundfont/timgm6mb-soundfont_1.3-5_all.deb
mkdir -p "$DEST"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
curl -sL --max-time 300 -o "$tmp/sf.deb" "$URL"
( cd "$tmp" && ar x sf.deb && tar -xJf data.tar.xz )
cp "$tmp/usr/share/sounds/sf2/TimGM6mb.sf2" "$DEST/"
got=$(sha256sum "$DEST/TimGM6mb.sf2" | cut -d' ' -f1)
[ "$got" = "$SHA256" ] || { echo "CHECKSUM MISMATCH: $got != $SHA256" >&2; exit 1; }
echo "ok: $DEST/TimGM6mb.sf2 ($(stat -c%s "$DEST/TimGM6mb.sf2") bytes, sha256 verified)"
