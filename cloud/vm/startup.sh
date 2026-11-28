#!/bin/bash
# GCE startup-script (jookseb root'ina igal alglaadimisel). gpu.py annab selle masinale kaasa.
#  1. loeb metaandmetest bucketi ja töö kirjelduse
#  2. laeb koodi gs://<bucket>/code/rakvere.tar.gz -> /opt/rakvere/repo
#  3. paneb käima jõudeoleku valvuri (systemd timer)
#  4. käivitab töö (run_job.sh), mis lõpus kustutab masina
set -uo pipefail

MD=http://metadata.google.internal/computeMetadata/v1
md() { curl -sf -H 'Metadata-Flavor: Google' "$MD/$1"; }

RK_BUCKET=$(md instance/attributes/rakvere-bucket)
RK_VM=$(md instance/name)
RK_ZONE=$(md instance/zone | awk -F/ '{print $NF}')
RK_PROJECT=$(md project/project-id)
RK_IDLE_MIN=$(md instance/attributes/rakvere-idle-minutes || echo 20)
RK_BLENDER_SERIES=$(md instance/attributes/rakvere-blender-series || echo 4.5)
RK_ROOT=/opt/rakvere
export RK_BUCKET RK_VM RK_ZONE RK_PROJECT RK_IDLE_MIN RK_BLENDER_SERIES RK_ROOT

mkdir -p "$RK_ROOT" /var/log/rakvere /run/rakvere
cat > /etc/rakvere.env <<ENV
RK_BUCKET=$RK_BUCKET
RK_VM=$RK_VM
RK_ZONE=$RK_ZONE
RK_PROJECT=$RK_PROJECT
RK_IDLE_MIN=$RK_IDLE_MIN
RK_BLENDER_SERIES=$RK_BLENDER_SERIES
RK_ROOT=$RK_ROOT
ENV

LOG=/var/log/rakvere/$RK_VM.log
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date -Is) startup $RK_VM ($RK_ZONE), bucket gs://$RK_BUCKET"

# Logi bucketisse iga minut, et 'gpu.py logs' näeks seda ka pärast masina kustumist.
# (systemd-run: eraldi üksus, et startup-skripti lõpp seda ei tapaks)
systemctl is-active -q rakvere-logpush || systemd-run --unit=rakvere-logpush --collect --setenv=HOME=/root \
  --setenv=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin /bin/bash -c \
  "while true; do gcloud storage cp -q '$LOG' 'gs://$RK_BUCKET/logs/$RK_VM.log' >/dev/null 2>&1; sleep 60; done"

# Kood
for i in 1 2 3 4 5; do
  gcloud storage cp -q "gs://$RK_BUCKET/code/rakvere.tar.gz" /tmp/rakvere.tar.gz && break
  echo "koodi allalaadimine ebaõnnestus, katse $i"; sleep $((i * 10))
done
rm -rf "$RK_ROOT/repo" && mkdir -p "$RK_ROOT/repo"
tar -xzf /tmp/rakvere.tar.gz -C "$RK_ROOT/repo" || { echo "VIGA: koodipakk puudub"; shutdown -h now; }
VMDIR=$RK_ROOT/repo/cloud/vm

# Jõudeoleku valvur: iga 2 min
cat > /etc/systemd/system/rakvere-watchdog.service <<UNIT
[Unit]
Description=Rakvere jõudeoleku valvur
[Service]
Type=oneshot
EnvironmentFile=/etc/rakvere.env
ExecStart=/bin/bash $VMDIR/watchdog.sh
UNIT
cat > /etc/systemd/system/rakvere-watchdog.timer <<UNIT
[Unit]
Description=Rakvere jõudeoleku valvur (taimer)
[Timer]
OnBootSec=5min
OnUnitActiveSec=2min
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now rakvere-watchdog.timer
date +%s > /run/rakvere/last_active

# Töö (kui see on juba korra tehtud, ei korda: nt pärast taaskäivitust)
md instance/attributes/rakvere-job > "$RK_ROOT/job.json" 2>/dev/null || echo '{}' > "$RK_ROOT/job.json"
if [ -f "$RK_ROOT/job.done" ]; then
  echo "töö on juba tehtud, ootan valvurit"
  exit 0
fi
systemd-run --unit=rakvere-job --collect /bin/bash "$VMDIR/run_job.sh" "$RK_ROOT/job.json"
echo "töö käivitatud (systemd üksus rakvere-job; masinas: journalctl -u rakvere-job -f)"
