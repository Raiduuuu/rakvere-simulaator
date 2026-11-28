#!/bin/bash
# Kustutab masina, kui see on RK_IDLE_MIN minutit jõude:
# ükski töö ei käi, SSH-sessiooni pole ja GPU koormus < 5%.
set -uo pipefail
. "$(dirname "$0")/lib.sh"
STAMP=/run/rakvere/last_active
now=$(date +%s)
[ -f "$STAMP" ] || echo "$now" > "$STAMP"

active=""
[ -f /run/rakvere/hold ] && exit 0   # tulemuse üleslaadimine ebaõnnestus: ära kustuta
[ -f /run/rakvere/busy ] && active="töö"
if [ -z "$active" ] && [ "$(who | wc -l)" -gt 0 ]; then active="ssh"; fi
if [ -z "$active" ] && ss -Htn state established '( sport = :22 )' 2>/dev/null | grep -q .; then active="ssh"; fi
if [ -z "$active" ]; then
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
  [ -n "${util:-}" ] && [ "$util" -ge 5 ] && active="gpu ${util}%"
fi

if [ -n "$active" ]; then
  echo "$now" > "$STAMP"
  exit 0
fi
idle=$(( (now - $(cat "$STAMP")) / 60 ))
if [ "$idle" -ge "${RK_IDLE_MIN:-20}" ]; then
  echo "[valvur] jõude $idle min -> kustutan masina" | tee -a "/var/log/rakvere/$RK_VM.log"
  self_delete
fi
