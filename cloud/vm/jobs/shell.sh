#!/bin/bash
# Suvaline käsk: python cloud/gpu.py run shell <nimi> --command '...'
# $RK_IN = sisendi koopia, $RK_OUT = see laaditakse output/<nimi>/ alla.
# Tarkvara on vaja ise laadida: bash $VMDIR/bootstrap.sh photogrammetry|blender
set -euo pipefail
. "$(dirname "$0")/../lib.sh"
gs_exists "input/$RK_DATA" && gs_down "input/$RK_DATA" "$RK_IN"
CMD=$(jq_get "$RK_JOB_JSON" params.command "")
export VMDIR RK_SW
cd "$RK_WORK"
log "käsk: $CMD"
bash -c "$CMD"
