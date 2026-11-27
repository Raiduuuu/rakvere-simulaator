#!/bin/bash
# Töö käivitaja: bootstrap -> jobs/<töö>.sh -> tulemus bucketisse -> masin kustub.
set -uo pipefail
. "$(dirname "$0")/lib.sh"
JOB_JSON=${1:-$RK_ROOT/job.json}
exec >> "/var/log/rakvere/$RK_VM.log" 2>&1

JOB=$(jq_get "$JOB_JSON" job "")
DATA=$(jq_get "$JOB_JSON" data "")
AUTO_DELETE=$(jq_get "$JOB_JSON" auto_delete 1)

if [ -z "$JOB" ]; then
  log "tööd pole (interaktiivne masin). Valvur kustutab masina pärast ${RK_IDLE_MIN} min jõudeolekut."
  exit 0
fi

touch /run/rakvere/busy
export RK_JOB=$JOB RK_DATA=$DATA RK_JOB_JSON=$JOB_JSON
export RK_WORK=/mnt/work/$DATA RK_IN=/mnt/work/$DATA/in RK_OUT=/mnt/work/$DATA/out
mkdir -p "$RK_IN" "$RK_OUT"
log "===== TÖÖ $JOB / $DATA ====="
START=$(date +%s)

status=0
wait_gpu || status=1
[ $status = 0 ] && { bash "$VMDIR/bootstrap.sh" "$JOB" || status=$?; }
[ $status = 0 ] && { bash "$VMDIR/jobs/$JOB.sh" || status=$?; }

MIN=$(( ($(date +%s) - START) / 60 ))
cp "$JOB_JSON" "$RK_OUT/job.json"
nvidia-smi --query-gpu=name --format=csv,noheader > "$RK_OUT/gpu.txt" 2>/dev/null
if [ $status = 0 ]; then
  echo "valmis $(date -Is), $MIN min" > "$RK_OUT/_VALMIS"
  rm -f "$RK_OUT/_VIGA"
else
  echo "viga $status $(date -Is), $MIN min" > "$RK_OUT/_VIGA"
fi
gs_up "$RK_OUT" "output/$DATA" || log "HOIATUS: tulemuse üleslaadimine ebaõnnestus"
touch "$RK_ROOT/job.done"
rm -f /run/rakvere/busy
date +%s > /run/rakvere/last_active

if [ $status = 0 ]; then
  log "===== TÖÖ VALMIS ($MIN min). Tulemus: gs://$RK_BUCKET/output/$DATA ====="
else
  log "===== TÖÖ EBAÕNNESTUS (kood $status, $MIN min). Osaline tulemus: gs://$RK_BUCKET/output/$DATA ====="
fi
if [ "$AUTO_DELETE" = 1 ]; then
  self_delete
else
  log "--keep: masin jääb SSH jaoks alles, valvur kustutab selle pärast ${RK_IDLE_MIN} min jõudeolekut"
fi
