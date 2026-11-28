"""Google Cloudi spot-GPU töölaud: üks käsk paneb masina püsti, teeb töö ära ja kustutab masina.

Käivita repo juurest (Windows PowerShell, Git Bash, WSL või Google Cloud Shell):

    python cloud/gpu.py setup                     # API-d, bucket, teenusekonto (ühekordne)
    python cloud/gpu.py quota                     # kas GPU kvoot on olemas
    python cloud/gpu.py upload C:/fotod/tarvas tarvas
    python cloud/gpu.py run photogrammetry tarvas --mode bounded
    python cloud/gpu.py logs tarvas               # jälgi logi
    python cloud/gpu.py download tarvas           # -> cloud_out/tarvas/
    python cloud/gpu.py run blender scene1 --hero tarvas
    python cloud/gpu.py status                    # mis masinad praegu käivad
    python cloud/gpu.py delete --all              # hädapidur

Iga käsk võtab ``--dry-run``: siis prinditakse gcloud käsud välja ja midagi ei käivitata.

Seaded: cloud/config.local.json (koopia failist cloud/config.example.json).
Kõik Google Cloudi tegevused käivad gcloud CLI kaudu, mis peab olema sisse logitud
(``gcloud auth login``). Pythoni lisapakette pole vaja.

Kaitse krediidi jaoks (vt docs/pilv_gpu.md):
  * ainult spot-masinad, ``--max-run-duration`` (vaikimisi 6 h) kustutab masina igal juhul;
  * masin kustutab end ise, kui töö on valmis;
  * valvur kustutab masina, kui GPU ja SSH on ``idle_minutes`` jooksul jõude.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLOUD = ROOT / "cloud"
CONFIG_LOCAL = CLOUD / "config.local.json"
CONFIG_EXAMPLE = CLOUD / "config.example.json"

# Masina ja GPU kombinatsioonid. G2 masinal on L4 sisse ehitatud, N1 vajab eraldi kiirendit.
GPUS = {
    "l4": {"machine": "g2-standard-8", "accelerator": None, "vram_gb": 24},
    "t4": {"machine": "n1-standard-8", "accelerator": "nvidia-tesla-t4", "vram_gb": 16},
}

JOBS = ("photogrammetry", "blender", "shell")

# Mis läheb koodipakki (masin ei saa privaatset repot kloonida, seega pakk läheb bucketisse).
CODE_PATHS = ("cloud", "blender", "rakvere", "config", "data", "origin.json", "requirements.txt")
CODE_EXCLUDE = re.compile(r"(__pycache__|\.pyc$|config\.local\.json$|\.blend1$)")

DEFAULTS = {
    "project": "",
    "region": "europe-west4",
    "zones": ["europe-west4-a", "europe-west4-b", "europe-west4-c"],
    "gpu": "l4",
    "machine": "",
    "bucket": "",
    "disk_gb": 150,
    "max_run_hours": 6,
    "idle_minutes": 20,
    "image": "",
    "image_project": "deeplearning-platform-release",
    # Deep Learning VM perekonnad eelistuse järjekorras (CUDA 12, Ubuntu 22.04, NVIDIA draiver sees).
    # Nimed: https://cloud.google.com/deep-learning-vm/docs/images
    "image_families": [
        "common-cu129-ubuntu-2204-nvidia-580",
        "common-cu128-ubuntu-2204-nvidia-570",
        "common-cu129-ubuntu-2404-nvidia-580",
    ],
    "blender_series": "4.5",
    "service_account": "rakvere-gpu",
}


# -----------------------------------------------------------------------------
class Config(dict):
    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        cfg = cls(DEFAULTS)
        path = path or (CONFIG_LOCAL if CONFIG_LOCAL.exists() else None)
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            cfg.update({k: v for k, v in data.items() if not k.startswith("_")})
        if os.environ.get("RAKVERE_GCP_PROJECT"):
            cfg["project"] = os.environ["RAKVERE_GCP_PROJECT"]
        return cfg

    @property
    def bucket_name(self) -> str:
        return self["bucket"] or f"{self['project']}-rakvere"

    @property
    def gs(self) -> str:
        return f"gs://{self.bucket_name}"

    @property
    def sa_email(self) -> str:
        return f"{self['service_account']}@{self['project']}.iam.gserviceaccount.com"

    def gpu_spec(self) -> dict:
        g = str(self["gpu"]).lower()
        if g not in GPUS:
            raise SystemExit(f"Tundmatu gpu '{g}'. Valikud: {', '.join(GPUS)}")
        spec = dict(GPUS[g])
        if self.get("machine"):
            spec["machine"] = self["machine"]
        return spec

    def require_project(self) -> None:
        if not self["project"] or self["project"].startswith("SINU-"):
            raise SystemExit(
                "Google Cloudi projekt on seadistamata.\n"
                f"  Kopeeri {CONFIG_EXAMPLE.relative_to(ROOT)} -> {CONFIG_LOCAL.relative_to(ROOT)} ja pane 'project' paika,\n"
                "  või anna keskkonnamuutuja RAKVERE_GCP_PROJECT."
            )


class Runner:
    """Käivitab gcloud käske või (``dry``) prindib need välja."""

    def __init__(self, dry: bool = False):
        self.dry = dry
        self.log: list[list[str]] = []

    def gcloud_bin(self) -> str:
        exe = shutil.which("gcloud")
        if exe is None:
            if self.dry:
                return "gcloud"
            raise SystemExit("gcloud puudub. Paigalda Google Cloud CLI: https://cloud.google.com/sdk/docs/install")
        return exe

    def run(self, args: list[str], check: bool = True, capture: bool = False, mutating: bool = True) -> subprocess.CompletedProcess:
        cmd = [self.gcloud_bin()] + args
        self.log.append(["gcloud"] + args)
        if self.dry and mutating:
            print("[dry-run] gcloud " + " ".join(shlex.quote(a) for a in args))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if self.dry and shutil.which("gcloud") is None:
            print("[dry-run] gcloud " + " ".join(shlex.quote(a) for a in args))
            return subprocess.CompletedProcess(cmd, 1, "", "")
        r = subprocess.run(cmd, text=True, capture_output=capture)
        if check and r.returncode != 0:
            if capture and r.stderr:
                sys.stderr.write(r.stderr)
            raise SystemExit(f"Käsk ebaõnnestus ({r.returncode}): gcloud {' '.join(args[:4])} ...")
        return r


# -----------------------------------------------------------------------------
def vm_name(job: str, data: str, stamp: str | None = None) -> str:
    """GCE nimi: väiketähed, numbrid, sidekriipsud, max 63, algab tähega."""
    stamp = stamp or time.strftime("%m%d-%H%M")
    base = re.sub(r"[^a-z0-9-]+", "-", f"rk-{job[:5]}-{data}".lower()).strip("-")
    base = re.sub(r"-+", "-", base)[: 63 - len(stamp) - 1].rstrip("-")
    return f"{base}-{stamp}"


def data_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_.")
    if not n:
        raise SystemExit(f"Sobimatu andmekogu nimi: {name!r}")
    return n


def label_value(s: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", s.lower())[:63]


def build_code_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in CODE_PATHS:
            p = ROOT / rel
            if not p.exists():
                continue
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                arc = f.relative_to(ROOT).as_posix()
                if CODE_EXCLUDE.search(arc):
                    continue
                info = tar.gettarinfo(str(f), arcname=arc)
                # Windowsist tulevad failid: skriptid käivitatavaks, reavahetused LF
                data = f.read_bytes()
                if arc.endswith((".sh", ".py")):
                    data = data.replace(b"\r\n", b"\n")
                    info.mode = 0o755
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def resolve_image(cfg: Config, r: Runner) -> str:
    if cfg["image"]:
        return cfg["image"]
    families = cfg["image_families"]
    if isinstance(families, str):
        families = [families]
    errors = []
    for fam in families:
        res = r.run(
            ["compute", "images", "describe-from-family", fam, f"--project={cfg['image_project']}",
             "--format=value(name)"],
            capture=True, check=False, mutating=False,
        )
        name = (res.stdout or "").strip().splitlines()
        if res.returncode == 0 and name:
            return name[0]
        last = (res.stderr or "").strip().splitlines()
        errors.append(f"  {fam}: {last[-1] if last else 'tühi vastus'}")
    if r.dry:
        return f"<uusim-{families[0]}>"
    raise SystemExit(
        "Ei leidnud sobivat Deep Learning VM image't. Proovitud perekonnad:\n" + "\n".join(errors)
        + "\nPane 'image' või 'image_families' config.local.json faili käsitsi "
        "(vt gcloud compute images list --project deeplearning-platform-release --no-standard-images)."
    )


def create_args(cfg: Config, name: str, zone: str, image: str, job: dict, startup: Path, job_file: Path) -> list[str]:
    spec = cfg.gpu_spec()
    args = [
        "compute", "instances", "create", name,
        f"--project={cfg['project']}", f"--zone={zone}",
        f"--machine-type={spec['machine']}",
    ]
    if spec["accelerator"]:
        args.append(f"--accelerator=type={spec['accelerator']},count=1")
    args += [
        "--provisioning-model=SPOT",
        "--instance-termination-action=DELETE",
        f"--max-run-duration={int(cfg['max_run_hours'])}h",
        "--maintenance-policy=TERMINATE",
        f"--image={image}", f"--image-project={cfg['image_project']}",
        f"--boot-disk-size={int(cfg['disk_gb'])}GB", "--boot-disk-type=pd-balanced",
        f"--service-account={cfg.sa_email}", "--scopes=cloud-platform",
        "--metadata=" + ",".join([
            "install-nvidia-driver=True",
            f"rakvere-bucket={cfg.bucket_name}",
            f"rakvere-idle-minutes={int(cfg['idle_minutes'])}",
            f"rakvere-blender-series={cfg['blender_series']}",
        ]),
        f"--metadata-from-file=startup-script={startup},rakvere-job={job_file}",
        "--labels=" + ",".join([
            "app=rakvere", f"job={label_value(job['job'])}", f"data={label_value(job['data'])}",
        ]),
    ]
    return args


# -----------------------------------------------------------------------------
def cmd_setup(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    p = f"--project={cfg['project']}"
    print(f"Projekt {cfg['project']}: API-d, bucket {cfg.gs}, teenusekonto {cfg.sa_email}")
    r.run(["services", "enable", "compute.googleapis.com", "storage.googleapis.com", "iam.googleapis.com", p])

    have_bucket = r.run(["storage", "buckets", "describe", cfg.gs, p, "--format=value(name)"],
                        check=False, capture=True, mutating=False).returncode == 0
    if not have_bucket:
        r.run(["storage", "buckets", "create", cfg.gs, p, f"--location={cfg['region']}",
               "--uniform-bucket-level-access", "--public-access-prevention"])
    # vahemälu ja logid aeguvad iseenesest (bucketi hoiukulu)
    lifecycle = {"rule": [
        {"action": {"type": "Delete"}, "condition": {"age": 30, "matchesPrefix": ["logs/"]}},
        {"action": {"type": "Delete"}, "condition": {"age": 60, "matchesPrefix": ["cache/"]}},
    ]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(lifecycle, f)
    r.run(["storage", "buckets", "update", cfg.gs, p, f"--lifecycle-file={f.name}"])

    have_sa = r.run(["iam", "service-accounts", "describe", cfg.sa_email, p, "--format=value(email)"],
                    check=False, capture=True, mutating=False).returncode == 0
    if not have_sa:
        r.run(["iam", "service-accounts", "create", cfg["service_account"], p,
               "--display-name=Rakvere GPU masin (iseenda kustutamine, bucket)"])
    member = f"--member=serviceAccount:{cfg.sa_email}"
    # Masin peab saama ennast kustutada ja logisid kirjutada; bucketisse kirjutab ta ainult meie bucketit.
    for role in ("roles/compute.instanceAdmin.v1", "roles/logging.logWriter"):
        r.run(["projects", "add-iam-policy-binding", cfg["project"], member, f"--role={role}",
               "--condition=None", "--quiet", "--format=none"])
    # instanceAdmin vajab masina kustutamiseks ka õigust "tegutseda" oma teenusekontona
    r.run(["iam", "service-accounts", "add-iam-policy-binding", cfg.sa_email, member,
           "--role=roles/iam.serviceAccountUser", p, "--format=none"])
    r.run(["storage", "buckets", "add-iam-policy-binding", cfg.gs, member, "--role=roles/storage.objectAdmin", p,
           "--format=none"])
    cmd_push_code(cfg, r, a)
    print("\nValmis. Järgmisena kontrolli GPU kvooti:  python cloud/gpu.py quota")


def _quota_rows(cfg: Config, r: Runner) -> list[tuple[str, str, float, float]]:
    rows = []
    res = r.run(["compute", "project-info", "describe", f"--project={cfg['project']}", "--format=json(quotas)"],
                capture=True, check=False, mutating=False)
    if res.returncode == 0 and res.stdout:
        for q in json.loads(res.stdout).get("quotas", []):
            if q["metric"] == "GPUS_ALL_REGIONS":
                rows.append(("global", q["metric"], q["limit"], q["usage"]))
    res = r.run(["compute", "regions", "describe", cfg["region"], f"--project={cfg['project']}", "--format=json(quotas)"],
                capture=True, check=False, mutating=False)
    if res.returncode == 0 and res.stdout:
        for q in json.loads(res.stdout).get("quotas", []):
            if any(k in q["metric"] for k in ("L4_GPUS", "T4_GPUS")):
                rows.append((cfg["region"], q["metric"], q["limit"], q["usage"]))
    return rows


def cmd_quota(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    rows = _quota_rows(cfg, r)
    if not rows:
        print("Kvooti ei õnnestunud lugeda (kas Compute Engine API on sees? käivita 'setup').")
        return
    need = {"l4": "PREEMPTIBLE_NVIDIA_L4_GPUS", "t4": "PREEMPTIBLE_NVIDIA_T4_GPUS"}[str(cfg["gpu"]).lower()]
    ok = True
    for where, metric, limit, usage in rows:
        mark = ""
        if metric in ("GPUS_ALL_REGIONS", need):
            mark = "  <- vajalik"
            ok &= limit >= 1
        print(f"  {where:<14} {metric:<32} limiit {limit:>4.0f}  kasutuses {usage:>3.0f}{mark}")
    if ok:
        print("\nKvoot on korras.")
    else:
        print("\nGPU kvoot on 0. Taotle see (vt docs/pilv_gpu.md, samm 3):\n"
              f"  https://console.cloud.google.com/iam-admin/quotas?project={cfg['project']}\n"
              f"  'GPUs (all regions)' = 1  ja  '{need}' piirkonnas {cfg['region']} = 1")


def cmd_push_code(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    data = build_code_tarball()
    with tempfile.TemporaryDirectory() as td:
        tgz = Path(td) / "rakvere.tar.gz"
        tgz.write_bytes(data)
        r.run(["storage", "cp", str(tgz), f"{cfg.gs}/code/rakvere.tar.gz", "--quiet"])
    print(f"Kood -> {cfg.gs}/code/rakvere.tar.gz ({len(data) / 1024:.0f} KB)")


def cmd_upload(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    src = Path(a.local)
    if not src.exists() and not r.dry:
        raise SystemExit(f"Kausta pole: {src}")
    # nimi võib sisaldada alamkausta: "scene1/out"
    parts = [data_name(x) for x in re.split(r"[\\/]+", a.name) if x]
    dst = f"{cfg.gs}/input/{'/'.join(parts)}"
    r.run(["storage", "rsync", str(src), dst, "--recursive", "--exclude=.*\\.(tmp|db|ini)$"])
    print(f"Üles laaditud: {src} -> {dst}")


def cmd_download(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    name = data_name(a.name)
    dst = Path(a.local) if a.local else ROOT / "cloud_out" / name
    dst.mkdir(parents=True, exist_ok=True)
    src = f"{cfg.gs}/output/{name}"
    args = ["storage", "rsync", src, str(dst), "--recursive"]
    if not a.all:
        # vaheandmed (COLMAP andmebaas, 2DGS punktipilved) jäävad pilve, kui pole --all
        args.append(r"--exclude=(.*database\.db$|.*/point_cloud/iteration_\d+/.*|.*/work/.*)")
    r.run(args)
    print(f"Alla laaditud: {src} -> {dst}")


def cmd_run(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    name = data_name(a.name)
    params: dict = {}
    if a.job == "photogrammetry":
        params = {"mode": a.mode, "matcher": a.matcher, "iterations": a.iterations, "resolution": a.resolution,
                  "video_fps": a.video_fps, "drop_blurry": a.drop_blurry, "georef": not a.no_georef,
                  "mesh_res": a.mesh_res}
    elif a.job == "blender":
        params = {"hero": [data_name(h) for h in (a.hero or [])], "steps": a.steps, "bake_res": a.bake_res,
                  "preview_res": a.preview_res, "preview_samples": a.preview_samples,
                  "cage": a.cage, "export": a.export}
    elif a.job == "shell":
        if not a.command:
            raise SystemExit("shell töö vajab --command '...'")
        params = {"command": a.command}
    job = {"job": a.job, "data": name, "params": params, "auto_delete": not a.keep,
           "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")}

    cmd_push_code(cfg, r, a)
    image = resolve_image(cfg, r)
    zones = [a.zone] if a.zone else list(cfg["zones"])
    vm = vm_name(a.job, name)
    startup = CLOUD / "vm" / "startup.sh"
    with tempfile.TemporaryDirectory() as td:
        job_file = Path(td) / "job.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        for i, zone in enumerate(zones):
            args = create_args(cfg, vm, zone, image, job, startup, job_file)
            res = r.run(args, check=False, capture=True)
            if res.returncode == 0:
                break
            err = res.stderr or ""
            retry = any(k in err for k in ("ZONE_RESOURCE_POOL_EXHAUSTED", "STOCKOUT", "does not have enough resources",
                                           "not available in zone", "unsupported"))
            sys.stderr.write(err)
            if "QUOTA" in err.upper():
                raise SystemExit("GPU kvoot puudub või on täis. Vaata: python cloud/gpu.py quota")
            if not retry or i == len(zones) - 1:
                raise SystemExit("Masina loomine ebaõnnestus.")
            print(f"Tsoonis {zone} pole praegu vaba spot-GPU-d, proovin järgmist ...")
    hrs = cfg["max_run_hours"]
    print(f"\nMasin {vm} käivitub ({cfg['gpu'].upper()} spot, kustub hiljemalt {hrs} h pärast).\n"
          f"  Esimene käivitus paigaldab tarkvara (~15-25 min), järgmised võtavad selle vahemälust (~3 min).\n"
          f"  Logi:     python cloud/gpu.py logs {name}\n"
          f"  Tulemus:  python cloud/gpu.py download {name}   (kui logis on 'TÖÖ VALMIS')")


def _instances(cfg: Config, r: Runner) -> list[dict]:
    res = r.run(["compute", "instances", "list", f"--project={cfg['project']}", "--filter=labels.app=rakvere",
                 "--format=json(name,zone,status,creationTimestamp,labels,machineType)"],
                capture=True, check=False, mutating=False)
    if res.returncode != 0 or not res.stdout:
        return []
    return json.loads(res.stdout)


def _find_vm(cfg: Config, r: Runner, key: str) -> dict:
    vms = _instances(cfg, r)
    exact = [v for v in vms if v["name"] == key]
    hits = exact or [v for v in vms if v.get("labels", {}).get("data") == label_value(key)]
    if not hits:
        raise SystemExit(f"Ühtegi töötavat masinat '{key}' jaoks ei leitud. (python cloud/gpu.py status)")
    return sorted(hits, key=lambda v: v["creationTimestamp"])[-1]


def cmd_status(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    vms = _instances(cfg, r)
    if not vms:
        print("Ühtegi rakvere masinat ei tööta. (Krediiti ei kulu peale bucketi hoiukulu.)")
    for v in vms:
        zone = v["zone"].rsplit("/", 1)[-1]
        print(f"  {v['name']:<40} {v['status']:<11} {zone:<16} alates {v['creationTimestamp'][:16]}")
    res = r.run(["storage", "ls", f"{cfg.gs}/output/"], capture=True, check=False, mutating=False)
    if res.returncode == 0 and res.stdout.strip():
        print("\nTulemused bucketis:")
        for line in res.stdout.split():
            print("  " + line.rstrip("/").rsplit("/", 1)[-1])


def cmd_logs(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    if a.serial:
        v = _find_vm(cfg, r, a.name)
        r.run(["compute", "instances", "get-serial-port-output", v["name"], f"--zone={v['zone'].rsplit('/', 1)[-1]}",
               f"--project={cfg['project']}"], mutating=False)
        return
    res = r.run(["storage", "ls", f"{cfg.gs}/logs/"], capture=True, check=False, mutating=False)
    logs = [l for l in (res.stdout or "").split() if l.endswith(".log")]
    key = label_value(a.name)
    pick = [l for l in logs if key in l.rsplit("/", 1)[-1]]
    if not pick:
        raise SystemExit(f"Logi pole veel (masin laeb ~2 min). Proovi: python cloud/gpu.py logs {a.name} --serial")
    res = r.run(["storage", "cat", sorted(pick)[-1]], capture=True, check=False, mutating=False)
    lines = (res.stdout or "").splitlines()
    print("\n".join(lines[-a.tail:]))


def cmd_ssh(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    v = _find_vm(cfg, r, a.name)
    r.run(["compute", "ssh", v["name"], f"--zone={v['zone'].rsplit('/', 1)[-1]}", f"--project={cfg['project']}"],
          check=False)


def cmd_delete(cfg: Config, r: Runner, a) -> None:
    cfg.require_project()
    vms = _instances(cfg, r) if a.all else [_find_vm(cfg, r, a.name)]
    if not vms:
        print("Midagi pole kustutada.")
        return
    by_zone: dict[str, list[str]] = {}
    for v in vms:
        by_zone.setdefault(v["zone"].rsplit("/", 1)[-1], []).append(v["name"])
    for zone, names in by_zone.items():
        r.run(["compute", "instances", "delete", *names, f"--zone={zone}", f"--project={cfg['project']}", "--quiet"])
    print("Kustutatud: " + ", ".join(n for ns in by_zone.values() for n in ns))


# -----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python cloud/gpu.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, help="seadete fail (vaikimisi cloud/config.local.json)")
    ap.add_argument("--dry-run", action="store_true", help="prindi gcloud käsud, ära käivita")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="API-d, bucket, teenusekonto, kood bucketisse (ühekordne)")
    sub.add_parser("quota", help="näita GPU kvooti")
    sub.add_parser("push-code", help="laadi repo skriptid bucketisse (run teeb seda ise)")

    p = sub.add_parser("upload", help="kohalik kaust -> gs://<bucket>/input/<nimi>/")
    p.add_argument("local")
    p.add_argument("name")

    p = sub.add_parser("download", help="gs://<bucket>/output/<nimi>/ -> cloud_out/<nimi>/")
    p.add_argument("name")
    p.add_argument("local", nargs="?")
    p.add_argument("--all", action="store_true", help="ka vaheandmed (COLMAP andmebaas, 2DGS punktipilved)")

    p = sub.add_parser("run", help="loo spot-GPU masin, tee töö, kustuta masin")
    p.add_argument("job", choices=JOBS)
    p.add_argument("name", help="andmekogu nimi (sama mis upload'il)")
    p.add_argument("--zone", help="sunni kindel tsoon")
    p.add_argument("--keep", action="store_true",
                   help="ära kustuta masinat kohe pärast tööd (SSH jaoks); valvur kustutab selle jõudeolekus")
    g = p.add_argument_group("photogrammetry")
    g.add_argument("--mode", choices=("bounded", "unbounded"), default="bounded",
                   help="bounded = üksik objekt (Tarvas), unbounded = tänav/fassaadid")
    g.add_argument("--matcher", choices=("auto", "exhaustive", "sequential"), default="auto")
    g.add_argument("--iterations", type=int, default=30000)
    g.add_argument("--resolution", type=int, default=-1, help="2DGS -r (−1 = automaatne, ≤1600 px)")
    g.add_argument("--video-fps", type=float, default=1.0, help="360° video kaadrisagedus")
    g.add_argument("--drop-blurry", type=float, default=0.15, help="mitu % udusemaid kaadreid välja visata")
    g.add_argument("--no-georef", action="store_true", help="ära joonda GPS-i järgi origin.json raami")
    g.add_argument("--mesh-res", type=int, default=1024)
    g = p.add_argument_group("blender")
    g.add_argument("--hero", nargs="*", help="fotogrammeetria tulemused (nimed), mida küpsetada")
    g.add_argument("--steps", default="build,track,bake,city,street,export,render,kn5",
                   help="build, track (teepinnad, maastik, AC objektid), bake, city (katused, fassaadid, puud), "
                        "street (teemärgistus, valgustid, märgid), export (FBX), render, kn5 (valmis AC rada)")
    g.add_argument("--preview-res", default="1920x1080")
    g.add_argument("--preview-samples", type=int, default=96)
    g.add_argument("--bake-res", type=int, default=4096)
    g.add_argument("--cage", type=float, default=0.5, help="küpsetuse kiirte ulatus seinast (m)")
    g.add_argument("--export", default="Rada,MaRu,Puud,Seinad,Margid,Inventar,Fassaadid,Hero,AC", help="AC FBX-i kollektsioonid")
    g = p.add_argument_group("shell")
    g.add_argument("--command", help="suvaline käsk masinas (andmed: $RK_IN, tulemus: $RK_OUT)")

    p = sub.add_parser("status", help="töötavad masinad ja tulemused")

    p = sub.add_parser("logs", help="töö logi")
    p.add_argument("name")
    p.add_argument("--tail", type=int, default=60)
    p.add_argument("--serial", action="store_true", help="masina jadapordi väljund (alglaadimise vead)")

    p = sub.add_parser("ssh", help="SSH masinasse (kasuta koos run --keep)")
    p.add_argument("name")

    p = sub.add_parser("delete", help="kustuta masin(ad)")
    p.add_argument("name", nargs="?")
    p.add_argument("--all", action="store_true", help="kõik rakvere masinad (hädapidur)")
    return ap


COMMANDS = {
    "setup": cmd_setup, "quota": cmd_quota, "push-code": cmd_push_code, "upload": cmd_upload,
    "download": cmd_download, "run": cmd_run, "status": cmd_status, "logs": cmd_logs, "ssh": cmd_ssh,
    "delete": cmd_delete,
}


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if a.cmd == "delete" and not (a.all or a.name):
        raise SystemExit("Anna masina/andmekogu nimi või --all")
    cfg = Config.load(a.config)
    COMMANDS[a.cmd](cfg, Runner(dry=a.dry_run), a)


if __name__ == "__main__":
    main()
