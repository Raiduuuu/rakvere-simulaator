"""Pilve töölaua (cloud/gpu.py) ja VM skriptide kontroll ilma Google Cloudita."""
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# laadi failist (Blenderi bpy-l on oma moodul nimega "gpu")
_spec = importlib.util.spec_from_file_location("rakvere_cloud_gpu", ROOT / "cloud" / "gpu.py")
gpu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gpu)


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"project": "minu-proj-123", "gpu": "l4"}))
    return gpu.Config.load(p)


def test_vm_name_is_valid_gce_name():
    n = gpu.vm_name("photogrammetry", "Pikk_Tänav.lõik1" * 5, stamp="1127-0930")
    assert len(n) <= 63
    assert n[0].isalpha() and n.endswith("1127-0930")
    assert all(c.islower() or c.isdigit() or c == "-" for c in n)


def test_config_defaults_and_bucket(cfg):
    assert cfg.bucket_name == "minu-proj-123-rakvere"
    assert cfg.sa_email == "rakvere-gpu@minu-proj-123.iam.gserviceaccount.com"
    assert cfg.gpu_spec()["machine"] == "g2-standard-8"


def test_example_config_requires_project():
    c = gpu.Config.load(gpu.CONFIG_EXAMPLE)
    with pytest.raises(SystemExit):
        c.require_project()


@pytest.mark.parametrize("g,accel", [("l4", None), ("t4", "nvidia-tesla-t4")])
def test_create_args_spot_and_safety(cfg, g, accel, tmp_path):
    cfg["gpu"] = g
    job = {"job": "photogrammetry", "data": "tarvas"}
    args = gpu.create_args(cfg, "rk-x", "europe-west4-a", "img", job, tmp_path / "s.sh", tmp_path / "j.json")
    s = " ".join(args)
    assert "--provisioning-model=SPOT" in s
    assert "--instance-termination-action=DELETE" in s
    assert "--max-run-duration=6h" in s
    assert "app=rakvere" in s and "data=tarvas" in s
    assert ("--accelerator=type=nvidia-tesla-t4,count=1" in s) == (accel is not None)
    assert "rakvere-bucket=minu-proj-123-rakvere" in s


def test_code_tarball_contents():
    data = gpu.build_code_tarball()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        names = set(tar.getnames())
        info = tar.getmember("cloud/vm/startup.sh")
        assert info.mode & 0o111
        assert b"\r\n" not in tar.extractfile(info).read()
    assert {"origin.json", "cloud/vm/run_job.sh", "blender/headless/bake_facades.py", "rakvere/coords.py"} <= names
    assert not any("__pycache__" in n or n.startswith(("raw/", "out/", "tests/")) for n in names)


def test_dry_run_run_prints_and_creates_nothing(cfg, capsys, monkeypatch):
    monkeypatch.setattr(gpu.Config, "load", classmethod(lambda c, p=None: cfg))
    gpu.main(["--dry-run", "run", "photogrammetry", "tarvas", "--mode", "bounded"])
    out = capsys.readouterr().out
    assert "[dry-run] gcloud compute instances create rk-photo-tarvas-" in out
    assert "storage cp" in out


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash puudub")
def test_vm_scripts_bash_syntax():
    scripts = sorted((ROOT / "cloud" / "vm").rglob("*.sh"))
    assert len(scripts) >= 7
    for s in scripts:
        r = subprocess.run(["bash", "-n", str(s)], capture_output=True, text=True)
        assert r.returncode == 0, f"{s.name}: {r.stderr}"


def test_georef_tool(tmp_path):
    pytest.importorskip("PIL")
    pytest.importorskip("pyproj")
    from PIL import Image

    sys.path.insert(0, str(ROOT / "cloud" / "vm" / "tools"))
    import georef

    img = Image.new("RGB", (8, 8))
    exif = Image.Exif()
    # origin.json WGS84 viitepunkt: 59.3465786 N, 26.3526351 E
    exif[0x8825] = {1: "N", 2: (59.0, 20.0, 47.68296), 3: "E", 4: (26.0, 21.0, 9.48636), 6: 85.0}
    (tmp_path / "a").mkdir()
    img.save(tmp_path / "a" / "x.jpg", exif=exif)
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        georef.main([str(tmp_path), str(ROOT / "origin.json")])
    finally:
        sys.stdout = old
    name, x, y, z = buf.getvalue().split()
    assert name == "a/x.jpg"
    assert abs(float(x)) < 30 and abs(float(y)) < 30  # viitepunkt on nullpunkti lähedal
    assert float(z) == pytest.approx(5.0)


def test_flatten_colmap_for_2dgs(tmp_path):
    sys.path.insert(0, str(ROOT / "cloud" / "vm" / "tools"))
    import flatten_colmap

    dense = tmp_path / "dense"
    (dense / "sparse" / "0").mkdir(parents=True)
    for d in ("video_vasak", "video_parem"):
        (dense / "images" / d).mkdir(parents=True)
        (dense / "images" / d / "f_00001.jpg").write_bytes(b"x")
    (dense / "images" / "top.jpg").write_bytes(b"x")
    (dense / "sparse" / "0" / "images.txt").write_text(
        "# Image list\n# header\n"
        "1 1 0 0 0 0 0 0 1 video_vasak/f_00001.jpg\n10 20 3\n"
        "2 1 0 0 0 0 0 0 2 video_parem/f_00001.jpg\n\n"
        "3 1 0 0 0 0 0 0 3 top.jpg\n1 2 -1\n"
    )
    flatten_colmap.main([str(dense)])
    txt = (dense / "sparse" / "0" / "images.txt").read_text()
    assert "video_vasak__f_00001.jpg" in txt and "video_parem__f_00001.jpg" in txt and " top.jpg" in txt
    assert "10 20 3" in txt and "1 2 -1" in txt
    assert sorted(p.name for p in (dense / "images").iterdir()) == [
        "top.jpg", "video_parem__f_00001.jpg", "video_vasak__f_00001.jpg"]


class _FakeRunner:
    """Vastab describe-from-family päringutele etteantud sõnastikust."""

    def __init__(self, images):
        self.images, self.dry, self.calls = images, False, []

    def run(self, args, check=True, capture=False, mutating=True):
        self.calls.append(args)
        fam = args[args.index("describe-from-family") + 1]
        if fam in self.images:
            return subprocess.CompletedProcess(args, 0, self.images[fam] + "\n", "")
        return subprocess.CompletedProcess(args, 1, "", f"ERROR: family {fam} not found\n")


def test_resolve_image_falls_back_through_families(cfg):
    r = _FakeRunner({"common-cu128-ubuntu-2204-nvidia-570": "common-cu128-ubuntu-2204-nvidia-570-v20261101"})
    assert gpu.resolve_image(cfg, r) == "common-cu128-ubuntu-2204-nvidia-570-v20261101"
    assert [c[3] for c in r.calls] == cfg["image_families"][:2]
    assert all("--project=deeplearning-platform-release" in c for c in r.calls)


def test_resolve_image_reports_tried_families(cfg):
    with pytest.raises(SystemExit) as e:
        gpu.resolve_image(cfg, _FakeRunner({}))
    assert "common-cu129-ubuntu-2204-nvidia-580: ERROR: family" in str(e.value)


def test_resolve_image_explicit_override(cfg):
    cfg["image"] = "minu-image"
    assert gpu.resolve_image(cfg, _FakeRunner({})) == "minu-image"
