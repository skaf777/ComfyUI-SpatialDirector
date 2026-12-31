#!/usr/bin/env bash
# Build the engine inside a Bloodshot checkout and start the service.
#   start.sh <bloodshot folder> [service options]     for example: start.sh ~/bloodshot --host 0.0.0.0
# The Blood compiler settings (PATH, BLOOD_CC, BLOOD_CACHE_DIR) are taken from the environment, as for any Bloodshot film.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
studio="$(cd "${1:?the folder of the Bloodshot checkout is missing}" && pwd)"
shift
film="$studio/src/examples/flagship/action_previs.blood"
if ! cmp -s "$here/action_previs.blood" "$film" || [ ! -x "$studio/target/action_previs" ]; then
    cp "$here/action_previs.blood" "$film"
    rm -f "$studio/target/action_previs"
    (cd "$studio" && ./scripts/bloodshot build action_previs)
fi
exec python3 "$here/service.py" --engine "$studio/target/action_previs" "$@"
