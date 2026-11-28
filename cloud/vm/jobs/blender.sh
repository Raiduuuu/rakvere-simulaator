#!/bin/bash
# Headless Blender: torustiku väljund + hero-meshid -> .blend, fassaadide küpsetus, AC FBX.
#
# Sisend gs://<bucket>/input/<nimi>/ :
#   raw/          (valikuline) MaRu toorlehed (dtm/ orto/ lidar/ lod2/) -> masin jooksutab ise `python -m rakvere all`
#   out/          python -m rakvere all väljund (dtm_local.obj, lod2_hooned_local.obj, teelint_local.obj ...)
#   hero/         (valikuline) oma meshid: obj/ply/fbx/glb, juba origin.json raamis
#   scene.blend   (valikuline) alusstseen, nt käsitsi joondatud hero-objektidega
# --hero tarvas pikk1  -> lisaks output/tarvas/mesh/*_2dgs.ply jne fotogrammeetria tulemustest
#
# Väljund gs://<bucket>/output/<nimi>/ :
#   rakvere.blend, textures/*.png, ac/*.fbx (+ ac/kontroll.txt, ac/data/surfaces.ini), eelvaated/*.png
set -euo pipefail
. "$(dirname "$0")/../lib.sh"
P() { jq_get "$RK_JOB_JSON" "params.$1" "$2"; }
HERO=$(P hero ""); STEPS=$(P steps build,track,bake,city,street,export,render); RES=$(P bake_res 4096)
CAGE=$(P cage 0.5); EXPORT=$(P export Rada,MaRu,Puud,Seinad,Margid,Inventar,Fassaadid,Hero,AC)
PRES=$(P preview_res 1920x1080); PSAMP=$(P preview_samples 96)

BL=$RK_SW/blender/blender
HB=$RK_ROOT/repo/blender/headless
gs_exists "input/$RK_DATA" && gs_down "input/$RK_DATA" "$RK_IN"
for h in $HERO; do
  log "hero $h <- output/$h/mesh"
  gs_down "output/$h/mesh" "$RK_IN/hero/$h"
  # täismesh on küpsetuse allikas; lihtsustatud koopia läheb ka stseeni
done
OUTDIR=$RK_IN/out
RAWDIR=$RK_IN/raw
# sisend võib olla ka toorlehed ise (input/<nimi>/dtm, lod2, ...)
if [ ! -d "$RAWDIR" ] && { [ -d "$RK_IN/dtm" ] || [ -d "$RK_IN/lod2" ]; }; then
  RAWDIR=$RK_IN
fi
if [ ! -d "$OUTDIR" ] && { [ -d "$RAWDIR/dtm" ] || [ -d "$RAWDIR/lod2" ]; }; then
  log "andmetorustik: raw/ -> out/ (python -m rakvere all)"
  PY=$RK_WORK/pyenv
  /usr/bin/python3 -m venv "$PY"
  "$PY/bin/pip" install -q --upgrade pip
  "$PY/bin/pip" install -q -r "$RK_ROOT/repo/requirements.txt"
  rm -rf "$RK_ROOT/repo/raw"; ln -sfn "$RAWDIR" "$RK_ROOT/repo/raw"
  ( cd "$RK_ROOT/repo" && "$PY/bin/python" -m rakvere all )
  # tänavainventar OSM-ist (masinal on internet; kui Overpass ei vasta, paigutatakse protseduuriliselt)
  ( cd "$RK_ROOT/repo" && "$PY/bin/python" -m rakvere osm-objects ) || log "OSM objektid: Overpass ei vastanud, jätkan ilma"
  if [ -f "$RK_ROOT/repo/data/osm/objektid.json" ]; then
    mkdir -p "$RK_OUT/osm" && cp "$RK_ROOT/repo/data/osm/objektid.json" "$RK_OUT/osm/"
  fi
  OUTDIR=$RK_ROOT/repo/out
  # torustiku väljund ka tulemusse (järgmine kord saab kasutada input/<nimi>/out/)
  mkdir -p "$RK_OUT/out" && cp -r "$OUTDIR"/. "$RK_OUT/out/"
fi
[ -d "$OUTDIR" ] || OUTDIR=$RK_IN
BLEND=$RK_OUT/rakvere.blend
BASE=()
[ -f "$RK_IN/scene.blend" ] && BASE=("$RK_IN/scene.blend")

if [[ $STEPS == *build* ]]; then
  log "Blender: stseen"
  "$BL" -b "${BASE[@]}" --python-exit-code 1 -P "$HB/build_scene.py" -- \
    --out "$OUTDIR" --hero "$RK_IN/hero" --save "$BLEND"
else
  cp "${BASE[0]:?build sammu pole, aga scene.blend puudub}" "$BLEND"
fi
if [[ $STEPS == *track* ]]; then
  log "Blender: rada (teepinnad, maastik tee alla, AC objektid)"
  "$BL" -b "$BLEND" --python-exit-code 1 -P "$HB/track_ac.py" -- \
    --out "$OUTDIR" --textures "$RK_OUT/textures" --ac-dir "$RK_OUT/ac" --save "$BLEND"
fi
if [[ $STEPS == *bake* ]]; then
  log "Blender: fassaadide küpsetus ($RES px, kiir $CAGE m)"
  "$BL" -b "$BLEND" --python-exit-code 1 -P "$HB/bake_facades.py" -- \
    --res "$RES" --cage "$CAGE" --textures "$RK_OUT/textures" --save "$BLEND"
fi
if [[ $STEPS == *city* ]]; then
  log "Blender: linn (katused ortofotolt, fassaadid, puud)"
  "$BL" -b "$BLEND" --python-exit-code 1 -P "$HB/dress_city.py" -- \
    --out "$OUTDIR" --textures "$RK_OUT/textures" --save "$BLEND"
fi
if [[ $STEPS == *street* ]]; then
  log "Blender: teemärgistus ja tänavainventar"
  "$BL" -b "$BLEND" --python-exit-code 1 -P "$HB/street_ac.py" -- \
    --out "$OUTDIR" --textures "$RK_OUT/textures" --save "$BLEND"
fi
if [[ $STEPS == *export* ]]; then
  log "Blender: AC eksport ($EXPORT)"
  "$BL" -b "$BLEND" --python-exit-code 1 -P "$HB/export_ac.py" -- \
    --collections "$EXPORT" --out "$RK_OUT/ac"
fi
if [[ $STEPS == *render* ]]; then
  ROUTE=$OUTDIR/route_centerline_3301.geojson
  if [ -f "$ROUTE" ]; then
    log "Blender: eelvaated ($PRES, $PSAMP samplit)"
    "$BL" -b "$BLEND" --python-exit-code 1 -P "$HB/render_preview.py" -- \
      --out "$RK_OUT/eelvaated" --route "$ROUTE" --origin "$RK_ROOT/repo/origin.json" \
      --res "$PRES" --samples "$PSAMP"
    if [ -f "$RK_OUT/eelvaated/01_ylevaade.png" ] && [ -d "$RK_OUT/ac" ]; then
      mkdir -p "$RK_OUT/ac/ui" && cp "$RK_OUT/eelvaated/01_ylevaade.png" "$RK_OUT/ac/ui/preview.png"
    fi
  else
    log "eelvaated vahele: $ROUTE puudub"
  fi
fi
rm -f "$RK_OUT"/*.blend1
# valmis AC pakk: rakvere_ac.zip, mille sees kaust rakvere/ (lahti pakkida content/tracks/ alla)
if [ -d "$RK_OUT/ac" ]; then
  python3 - "$RK_OUT/ac" "$RK_OUT/rakvere_ac.zip" <<'PYZIP'
import sys, zipfile
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(src.rglob("*")):
        if f.is_file():
            z.write(f, Path("rakvere") / f.relative_to(src))
print(f"AC pakk {dst.name}: {dst.stat().st_size / 1e6:.0f} MB")
PYZIP
fi
