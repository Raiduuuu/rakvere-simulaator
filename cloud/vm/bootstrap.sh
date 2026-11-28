#!/bin/bash
# Paigaldab tööks vajaliku tarkvara kausta /opt/rakvere/sw.
# Iga komponent pakitakse pärast esimest paigaldust bucketisse (cache/), järgmistel
# kordadel tuleb see sealt ~1-3 minutiga. Võti sisaldab selle faili räsi: kui skripti
# muuta, ehitatakse komponent uuesti.
#
#   bootstrap.sh photogrammetry   -> apt, colmap, gs2d
#   bootstrap.sh blender          -> apt, blender
set -euo pipefail
. "$(dirname "$0")/lib.sh"
JOB=${1:-photogrammetry}
mkdir -p "$RK_SW"
KEY=$(sha1sum "$0" | cut -c1-10)

apt_base() {
  [ -f "$RK_SW/.apt" ] && return 0
  log "apt paketid"
  export DEBIAN_FRONTEND=noninteractive
  apt-get -qq update
  apt-get -qq install -y zstd ffmpeg git rsync build-essential python3-venv python3-dev \
    libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libxxf86vm1 libxfixes3 libegl1 >/dev/null
  touch "$RK_SW/.apt"
}

micromamba_bin() {
  if [ ! -x "$RK_SW/bin/micromamba" ]; then
    mkdir -p "$RK_SW/bin"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$RK_SW" bin/micromamba
  fi
  export MAMBA_ROOT_PREFIX=$RK_SW/mamba
  echo "$RK_SW/bin/micromamba"
}

# cached <nimi> <paigaldusfunktsioon>
cached() {
  local name=$1 fn=$2 tarball="cache/sw-$1-$KEY.tar.zst"
  if [ -f "$RK_SW/.$name" ]; then return 0; fi
  if gs_exists "$tarball"; then
    log "$name: vahemälust"
    gcloud storage cp -q "gs://$RK_BUCKET/$tarball" "/tmp/$name.tar.zst"
    tar -I zstd -xf "/tmp/$name.tar.zst" -C "$RK_SW" && rm -f "/tmp/$name.tar.zst"
  else
    log "$name: paigaldan (esimene kord, see võtab aega)"
    $fn
    log "$name: pakin vahemällu"
    tar -I "zstd -T0 -3" -cf "/tmp/$name.tar.zst" -C "$RK_SW" "$name"
    gcloud storage cp -q "/tmp/$name.tar.zst" "gs://$RK_BUCKET/$tarball" || log "HOIATUS: vahemällu ei läinud"
    rm -f "/tmp/$name.tar.zst"
  fi
  touch "$RK_SW/.$name"
}

# --- COLMAP (conda-forge CUDA build) -----------------------------------------
install_colmap() {
  local mm; mm=$(micromamba_bin)
  "$mm" create -y -q -p "$RK_SW/colmap" -c conda-forge "colmap=*=*cuda*" \
    || { log "HOIATUS: CUDA-ga COLMAP-i ei leitud, võtan CPU versiooni (SIFT on aeglasem)";
         "$mm" create -y -q -p "$RK_SW/colmap" -c conda-forge colmap; }
  "$RK_SW/colmap/bin/colmap" -h | head -2
}

# --- 2D Gaussian Splatting (hbb1/2d-gaussian-splatting) ----------------------
install_gs2d() {
  local mm; mm=$(micromamba_bin)
  "$mm" create -y -q -p "$RK_SW/gs2d" -c conda-forge python=3.10 pip
  local py=$RK_SW/gs2d/bin/python
  # DLVM image'il on CUDA 12.x tööriistad /usr/local/cuda all; torch cu124 sobib CUDA 12 peaversiooniga
  export CUDA_HOME=/usr/local/cuda
  if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
    log "nvcc puudub, paigaldan CUDA 12.4 tööriistad keskkonda"
    "$mm" install -y -q -p "$RK_SW/gs2d" -c nvidia/label/cuda-12.4.1 cuda-toolkit
    export CUDA_HOME=$RK_SW/gs2d
  fi
  export PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST="7.5;8.9"
  "$py" -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
  "$py" -m pip install -q "numpy<2" plyfile tqdm "open3d==0.18.0" trimesh mediapy scikit-image \
    opencv-python-headless lpips ninja pyproj pillow scipy
  git clone -q --recursive https://github.com/hbb1/2d-gaussian-splatting "$RK_SW/gs2d/src"
  (cd "$RK_SW/gs2d/src" && git log -1 --format='2DGS commit %h %cs')
  "$py" -m pip install -q --no-build-isolation "$RK_SW/gs2d/src/submodules/diff-surfel-rasterization" \
    "$RK_SW/gs2d/src/submodules/simple-knn"
  "$py" -c "import torch, diff_surfel_rasterization, simple_knn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
}

# --- Blender (ametlik Linuxi pakk, Cycles OptiX/CUDA) -------------------------
install_blender() {
  local series=${RK_BLENDER_SERIES:-4.5} url file
  file=$(curl -s "https://download.blender.org/release/Blender$series/" \
         | grep -o "blender-$series\.[0-9]*-linux-x64\.tar\.xz" | sort -uV | tail -1)
  [ -n "$file" ] || { log "VIGA: Blender $series pakki ei leitud"; return 1; }
  url="https://download.blender.org/release/Blender$series/$file"
  log "laen $url"
  curl -sL "$url" -o /tmp/blender.tar.xz
  mkdir -p "$RK_SW/blender"
  tar -xJf /tmp/blender.tar.xz -C "$RK_SW/blender" --strip-components=1
  rm -f /tmp/blender.tar.xz
  "$RK_SW/blender/blender" -b --version | head -1
}

apt_base
case "$JOB" in
  photogrammetry) cached colmap install_colmap; cached gs2d install_gs2d ;;
  blender)        cached blender install_blender ;;
  shell)          : ;;
  *) log "tundmatu töö $JOB"; exit 2 ;;
esac
log "tarkvara valmis"
