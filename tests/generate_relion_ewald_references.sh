#!/usr/bin/env bash
# Regenerate the RELION Ewald-sphere reference data used by `test_agree_with_relion.py`
# (`tests/data/relion_ewald.npz`); see `generate_relion_ewald_references.py` for what
# is run, checked and stored.
#
#     tests/generate_relion_ewald_references.sh [relion-bin-dir]
#
# Needs the RELION binaries (on PATH, or the directory given; checked with RELION
# 5.0.1) and a Python with `cryojax`. Runs on the CPU in a few minutes. Rewrites the
# `.npz` file in place: commit it with the change that motivated it.
set -euo pipefail

tests=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bin=${1:+$1/}
python=${PYTHON:-python}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

relion_version=$("${bin}relion_refine" --version | head -n 1 | sed 's/^RELION version: *//; s/ *$//')
"$python" "$tests/generate_relion_ewald_references.py" inputs "$work"
cd "$work"

# Each set of particles with RELION's default curvature and with the reverse
for name in z_sign_+1 z_sign_-1; do
    "${bin}relion_reconstruct" --i "$name.star" --o "${name}_default.mrc" --ctf \
        --ewald --mask_diameter 56 > "${name}_default.log"
    "${bin}relion_reconstruct" --i "$name.star" --o "${name}_reverse.mrc" --ctf \
        --ewald --mask_diameter 56 --reverse_curvature > "${name}_reverse.log"
done

"$python" "$tests/generate_relion_ewald_references.py" pack "$work" "$relion_version"
echo "Wrote $tests/data/relion_ewald.npz ($relion_version)"
