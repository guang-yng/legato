#!/bin/bash
#SBATCH --job-name=audiveris-build
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=%x-%j.out
# Build the Audiveris image. Usage: sbatch build.sh <work dir>; writes <work dir>/audiveris.sif.
set -euo pipefail
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
W=${1:?usage: build.sh <work dir>}
bash "$HERE/fetch.sh" "$W/dl"
cd "$W/dl"
apptainer build --fakeroot --force "$W/audiveris.sif" "$HERE/audiveris.def"
sha256sum "$W/audiveris.sif"
