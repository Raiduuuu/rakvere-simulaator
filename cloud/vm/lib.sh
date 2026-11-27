# Ühised abifunktsioonid VM skriptidele (source).
[ -f /etc/rakvere.env ] && set -a && . /etc/rakvere.env && set +a
# systemd üksustes pole HOME-i ega /snap/bin-i (gcloud vajab mõlemat)
export HOME=${HOME:-/root} PATH=$PATH:/snap/bin:/usr/local/cuda/bin
RK_ROOT=${RK_ROOT:-/opt/rakvere}
RK_SW=$RK_ROOT/sw
VMDIR=$RK_ROOT/repo/cloud/vm

log() { echo "[$(date +%H:%M:%S)] $*"; }

gs_up()   { gcloud storage rsync -r -q "$1" "gs://$RK_BUCKET/$2"; }
gs_down() { mkdir -p "$2"; gcloud storage rsync -r -q "gs://$RK_BUCKET/$1" "$2"; }
gs_exists() { gcloud storage ls "gs://$RK_BUCKET/$1" >/dev/null 2>&1; }

self_delete() {
  log "kustutan masina $RK_VM"
  gcloud storage cp -q "/var/log/rakvere/$RK_VM.log" "gs://$RK_BUCKET/logs/$RK_VM.log" >/dev/null 2>&1
  sync
  if ! gcloud compute instances delete "$RK_VM" --zone "$RK_ZONE" --project "$RK_PROJECT" --quiet; then
    # varuvariant: seisatud masin ei kuluta GPU-d, aga ketas maksab -> gpu.py status näitab seda
    log "kustutamine ebaõnnestus, seiskan masina (kustuta: python cloud/gpu.py delete --all)"
    shutdown -h now
  fi
}

jq_get() {  # jq_get <json-fail> <võti.alamvõti> [vaikimisi]
  python3 - "$1" "$2" "${3:-}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    d = d.get(k) if isinstance(d, dict) else None
    if d is None:
        break
if d is None:
    print(sys.argv[3])
elif isinstance(d, bool):
    print("1" if d else "0")
elif isinstance(d, list):
    print(" ".join(map(str, d)))
else:
    print(d)
PY
}

wait_gpu() {
  for i in $(seq 1 90); do
    if nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
      return 0
    fi
    [ "$i" = 1 ] && log "ootan NVIDIA draiverit (DLVM paigaldab selle esimesel käivitusel) ..."
    sleep 10
  done
  log "VIGA: GPU-d ei leitud 15 minutiga"
  return 1
}
