#!/bin/bash
# Fotod/360° video -> COLMAP poosid -> 2DGS -> värviline mesh (+ lihtsustatud koopia).
#
# Sisend gs://<bucket>/input/<nimi>/ : fotod (jpg/png, võivad olla alamkaustades; üks
# alamkaust = üks kaamera) ja/või videod (mp4/mov). Equirect 360° video (laius = 2 x kõrgus)
# lõigatakse neljaks perspektiivvaateks nagu docs/valitood.md samm 4.1.
#
# Väljund gs://<bucket>/output/<nimi>/ :
#   mesh/<nimi>_2dgs.ply        täismesh tipuvärvidega (küpsetuse allikas)
#   mesh/<nimi>_25k.ply         lihtsustatud (AC hero-objekt)
#   colmap/sparse/0/            kaamerapoosid (taaskäivitusel kasutatakse uuesti)
#   colmap/points.ply           hõre punktipilv
#   colmap/georef.txt + GEOREF  kas mudel on origin.json raamis
#   model/                      2DGS mudel (splatid: --all allalaadimisel)
set -euo pipefail
. "$(dirname "$0")/../lib.sh"
P() { jq_get "$RK_JOB_JSON" "params.$1" "$2"; }
MODE=$(P mode bounded); MATCHER=$(P matcher auto); ITERS=$(P iterations 30000)
RES=$(P resolution -1); VFPS=$(P video_fps 1.0); DROP=$(P drop_blurry 0.15)
GEOREF=$(P georef 1); MESH_RES=$(P mesh_res 1024)

export QT_QPA_PLATFORM=offscreen
COLMAP=$RK_SW/colmap/bin/colmap
PY=$RK_SW/gs2d/bin/python
GS=$RK_SW/gs2d/src
W=$RK_WORK; IMG=$W/images; C=$W/colmap
mkdir -p "$IMG" "$C" "$RK_OUT/colmap" "$RK_OUT/mesh"

log "sisend gs://$RK_BUCKET/input/$RK_DATA"
gs_down "input/$RK_DATA" "$RK_IN"

# --- 1. pildid -------------------------------------------------------------------
n_video=0
while IFS= read -r -d '' f; do
  rel=${f#"$RK_IN"/}
  if [[ ${f,,} =~ \.(jpg|jpeg|png|tif|tiff)$ ]]; then
    mkdir -p "$IMG/$(dirname "$rel")"; cp "$f" "$IMG/$rel"
  elif [[ ${f,,} =~ \.(mp4|mov)$ ]]; then
    n_video=$((n_video + 1))
    stem=$(basename "${rel%.*}" | tr -c 'A-Za-z0-9_\n-' '_')
    wh=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "$f")
    w=${wh%,*}; h=${wh#*,}
    if [ "$w" -eq $((2 * h)) ]; then
      log "360° video $rel ($w x $h) -> 4 vaadet, $VFPS kaadrit/s"
      for v in vasak:-90 parem:90 vdiag:-45 pdiag:45; do
        mkdir -p "$IMG/${stem}_${v%%:*}"
        ffmpeg -loglevel error -i "$f" -vf "fps=$VFPS,v360=e:flat:yaw=${v##*:}:pitch=5:h_fov=90:v_fov=70:w=1920:h=1440" \
          -q:v 2 "$IMG/${stem}_${v%%:*}/f_%05d.jpg"
      done
    else
      log "video $rel ($w x $h), $VFPS kaadrit/s"
      mkdir -p "$IMG/$stem"
      ffmpeg -loglevel error -i "$f" -vf "fps=$VFPS" -q:v 2 "$IMG/$stem/f_%05d.jpg"
    fi
  fi
done < <(find "$RK_IN" -type f -print0 | sort -z)

"$PY" "$VMDIR/tools/filter_blurry.py" "$IMG" --drop "$DROP"
N=$(find "$IMG" -type f | wc -l)
log "$N pilti"
[ "$N" -ge 10 ] || { log "VIGA: liiga vähe pilte ($N)"; exit 3; }

# --- 2. COLMAP ---------------------------------------------------------------------
# Lipunimed muutusid COLMAP 3.12-s (Sift* -> Feature*): tuvasta.
opt() { "$COLMAP" "$1" -h 2>&1 | grep -q -- "--$2\." && echo "$2" || echo "$3"; }
EXT=$(opt feature_extractor FeatureExtraction SiftExtraction)
MAT=$(opt exhaustive_matcher FeatureMatching SiftMatching)
log "COLMAP: $($COLMAP -h 2>&1 | grep -m1 -i 'colmap') (lipud $EXT/$MAT)"

if gs_exists "output/$RK_DATA/colmap/sparse/0/images.bin"; then
  log "COLMAP poosid on juba olemas (eelmine jooks) -> kasutan neid"
  gs_down "output/$RK_DATA/colmap" "$C"
else
  "$COLMAP" feature_extractor --database_path "$C/database.db" --image_path "$IMG" \
    --ImageReader.camera_model OPENCV --ImageReader.single_camera_per_folder 1 \
    --$EXT.use_gpu 1 --$EXT.max_image_size 3200
  if [ "$MATCHER" = auto ]; then
    if [ "$n_video" -gt 0 ] || [ "$N" -gt 400 ]; then MATCHER=sequential; else MATCHER=exhaustive; fi
  fi
  log "sobitamine: $MATCHER"
  if [ "$MATCHER" = sequential ]; then
    "$COLMAP" sequential_matcher --database_path "$C/database.db" --$MAT.use_gpu 1 \
      --SequentialMatching.overlap 20 --SequentialMatching.quadratic_overlap 1
  else
    "$COLMAP" exhaustive_matcher --database_path "$C/database.db" --$MAT.use_gpu 1
  fi
  mkdir -p "$C/sparse_raw"
  "$COLMAP" mapper --database_path "$C/database.db" --image_path "$IMG" --output_path "$C/sparse_raw"
  # suurim mudel (kõige rohkem pilte)
  best=$(for d in "$C"/sparse_raw/*/; do echo "$(stat -c %s "$d/images.bin") $d"; done | sort -n | tail -1 | cut -d' ' -f2)
  [ -f "${best%/}/images.bin" ] || { log "VIGA: COLMAP ei suutnud mudelit luua"; exit 4; }
  nmod=$(ls -d "$C"/sparse_raw/*/ | wc -l)
  [ "$nmod" -gt 1 ] && log "HOIATUS: COLMAP jagas pildid $nmod mudeliks, kasutan suurimat ($best)"

  mkdir -p "$C/sparse/0"
  echo "ei" > "$C/GEOREF"
  if [ "$GEOREF" = 1 ]; then
    "$PY" "$VMDIR/tools/georef.py" "$IMG" "$RK_ROOT/repo/origin.json" > "$C/georef.txt" || true
    ng=$(wc -l < "$C/georef.txt")
    if [ "$ng" -ge 3 ] && "$COLMAP" model_aligner --input_path "$best" --output_path "$C/sparse/0" \
         --ref_images_path "$C/georef.txt" --ref_is_gps 0 --alignment_type custom \
         --alignment_max_error 5 2>&1 | tee "$C/georef.log"; then
      if [ -f "$C/sparse/0/images.bin" ]; then
        echo "jah ($ng GPS pilti, origin.json raam, täpsus ~GPS)" > "$C/GEOREF"
        log "mudel joondatud origin.json raami ($ng GPS pilti)"
      fi
    else
      log "georef: GPS-iga pilte $ng, joondust ei tehtud (mudel jääb COLMAP-i suvalisse raami)"
    fi
  fi
  [ -f "$C/sparse/0/images.bin" ] || cp "$best"/*.bin "$C/sparse/0/"
  "$COLMAP" model_converter --input_path "$C/sparse/0" --output_path "$C/points.ply" --output_type PLY
  # poosid kohe bucketisse: kui spot-masin katkestatakse, ei pea COLMAP-i kordama
  rsync -a --exclude database.db --exclude sparse_raw "$C/" "$RK_OUT/colmap/"
  gs_up "$RK_OUT/colmap" "output/$RK_DATA/colmap"
fi
cp "$C/GEOREF" "$RK_OUT/colmap/GEOREF" 2>/dev/null || true

log "moonutuse eemaldus"
rm -rf "$W/dense"
"$COLMAP" image_undistorter --image_path "$IMG" --input_path "$C/sparse/0" --output_path "$W/dense" \
  --output_type COLMAP --max_image_size 2400
mkdir -p "$W/dense/sparse/0" && mv "$W/dense/sparse/"*.bin "$W/dense/sparse/0/"
# 2DGS loeb pildi kui images/<basename>: alamkaustad (video, 360° vaated) -> lamedad nimed, mudel TXT kujule
"$COLMAP" model_converter --input_path "$W/dense/sparse/0" --output_path "$W/dense/sparse/0" --output_type TXT
rm -f "$W/dense/sparse/0/"*.bin
"$PY" "$VMDIR/tools/flatten_colmap.py" "$W/dense"

# --- 3. 2DGS -------------------------------------------------------------------------
if [ "$MODE" = unbounded ]; then DR=0; UNB=--unbounded; else DR=1; UNB=""; fi
log "2DGS treening: $ITERS iteratsiooni, režiim $MODE"
cd "$GS"
"$PY" train.py -s "$W/dense" -m "$W/model" -r "$RES" --depth_ratio "$DR" --iterations "$ITERS" \
  --save_iterations "$ITERS" --test_iterations "$ITERS" --quiet
log "2DGS mesh (TSDF, mesh_res $MESH_RES)"
"$PY" render.py -s "$W/dense" -m "$W/model" --skip_test --skip_train --depth_ratio "$DR" \
  --mesh_res "$MESH_RES" $UNB
mesh=$(ls -t "$W"/model/train/ours_*/fuse*_post.ply 2>/dev/null | head -1)
[ -n "$mesh" ] || { log "VIGA: mesh puudub"; exit 5; }
cp "$mesh" "$RK_OUT/mesh/${RK_DATA}_2dgs.ply"
"$PY" "$VMDIR/tools/decimate.py" "$mesh" "$RK_OUT/mesh/${RK_DATA}_25k.ply" 25000
rsync -a --exclude 'train/' "$W/model/" "$RK_OUT/model/"
log "mesh: $(du -h "$RK_OUT/mesh/${RK_DATA}_2dgs.ply" | cut -f1), georef: $(cat "$C/GEOREF")"
