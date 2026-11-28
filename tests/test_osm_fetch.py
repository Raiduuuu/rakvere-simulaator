import io
import json
import urllib.error

import pytest

from rakvere import osm_features

BBOX = (659000.0, 6580000.0, 660000.0, 6581000.0)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_falls_back_to_mirror(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("timed out")
        return _Resp(json.dumps({"elements": []}).encode())

    monkeypatch.setattr(osm_features.urllib.request, "urlopen", fake_urlopen)
    out = tmp_path / "objektid.json"
    data = osm_features.fetch(BBOX, out)
    assert calls == list(osm_features.OVERPASS_MIRRORS[:2])
    assert data["elements"] == [] and "ODbL" in data["source"] and out.exists()


def test_fetch_raises_when_all_fail(tmp_path, monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(osm_features.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="Overpass"):
        osm_features.fetch(BBOX, tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()
