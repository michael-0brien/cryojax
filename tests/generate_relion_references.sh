#!/usr/bin/env bash
# Regenerate the RELION reference data used by `test_agree_with_relion.py`
# (`tests/data/relion_*.npz`). RELION has no Python package, so its output is frozen;
# see `generate_relion_references.py` for what is run and stored.
#
#     tests/generate_relion_references.sh [relion-bin-dir]
#
# Needs the RELION binaries (on PATH, or the directory given; checked with RELION
# 5.0.1) and a Python with numpy and mrcfile. Runs on the CPU in under a minute.
# Rewrites the `.npz` files in place: commit them with the change that motivated it.
set -euo pipefail

tests=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bin=${1:+$1/}
python=${PYTHON:-python}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

relion_version=$("${bin}relion_refine" --version | head -n 1 | sed 's/^RELION version: *//; s/ *$//')
"$python" "$tests/generate_relion_references.py" inputs "$work"
cd "$work"

# relion_ctf_toolbox: each delta image times its CTF
"${bin}relion_ctf_toolbox" --i toolbox.star --o toolbox > toolbox.log

# relion_particle_subtract needs an optimiser.star: one iteration of a refine without
# alignment on noise, whose reference map is then replaced. Its projector is
# band-limited at rlnCurrentImageSize, which is set to the whole box, and padded 4
# times (--pad 4; at 2 its trilinear interpolation misses the off-centre map's
# projection by up to 5e-2 of its peak, at 4 by 6e-3).
mkdir refine
"${bin}relion_refine" --o refine/run --i refine.star --ref delta.mrc --ini_high 20 --iter 1 \
    --K 1 --tau2_fudge 1 --particle_diameter 60 --ctf --skip_align --sym C1 --pad 4 \
    --dont_check_norm --j 4 > refine.log
box=$(grep -oP '_rlnOriginalImageSize +\K[0-9]+' refine/run_it001_model.star)
sed -i -E "s/^(_rlnCurrentImageSize +)[0-9]+/\1$box/" refine/run_it001_model.star
for map in delta blobs; do
    cp "$map.mrc" refine/run_it001_class001.mrc
    "${bin}relion_particle_subtract" --i refine/run_it001_optimiser.star --data subtract.star \
        --o "subtract_$map/" > "subtract_$map.log"
done

"$python" "$tests/generate_relion_references.py" pack "$work" "$relion_version"
echo "Wrote $tests/data/relion_{ctf_toolbox,particle_subtract,projection}.npz ($relion_version)"
