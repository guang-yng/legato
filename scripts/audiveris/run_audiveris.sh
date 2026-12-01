#!/bin/bash
#SBATCH --job-name=audiveris
#SBATCH --array=0-15
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x-%A_%a.out
# Run Audiveris on every page of <work>/in_<tag>/ for each tag given, writing
# <work>/out_<tag>/<page>.mxl (or <page>.mvt<k>.mxl when it splits a page into movements).
# Usage: sbatch [-A <account> -p <partition>] run_audiveris.sh <work dir> <tag>...   (<work dir> holds audiveris.sif)
# Set AUDIVERIS_BIND (e.g. "/data,/scratch") when the inputs live outside the directories Apptainer binds by default.
# Pages are pooled and sharded by position modulo the array size; exported pages are
# skipped, so a preempted task resumes where it stopped. Each page is its own process, so a
# crash costs one page, which then counts as an empty prediction.
set -eo pipefail
W=${1:?usage: run_audiveris.sh <work dir> <tag>...}; shift
N=${SLURM_ARRAY_TASK_COUNT:-1}
K=${SLURM_ARRAY_TASK_ID:-0}
CACHE=${TMPDIR:-/tmp}/javacpp-$USER; mkdir -p "$CACHE"
J="-Dorg.bytedeco.javacpp.cachedir=$CACHE -Djava.awt.headless=true -XX:ActiveProcessorCount=${SLURM_CPUS_PER_TASK:-1}"
i=0; ok=0; failed=0
for t in "$@"; do
    OUT=$W/out_$t; mkdir -p "$OUT"
    for p in "$W"/in_$t/*.png; do
        i=$((i+1)); [ $(( (i-1) % N )) -eq $K ] || continue
        base=$(basename "$p" .png)
        if ls "$OUT/$base"*.mxl >/dev/null 2>&1; then ok=$((ok+1)); continue; fi
        if timeout 1800 apptainer run ${AUDIVERIS_BIND:+--bind "$AUDIVERIS_BIND"} --env JAVA_TOOL_OPTIONS="$J" \
            "$W/audiveris.sif" -batch -export -output "$OUT" "$p" >/dev/null 2>&1; then
            ok=$((ok+1))
        else
            failed=$((failed+1)); echo "FAILED: $t $base"
        fi
    done
done
echo "shard $K/$N finished: exported=$ok failed=$failed"
