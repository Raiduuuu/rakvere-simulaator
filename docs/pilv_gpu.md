# Pilve-GPU (Google Cloud): fotogrammeetria, 2DGS ja Blender

`cloud/gpu.py` paneb ühe käsuga püsti **spot-GPU masina** (NVIDIA L4 või T4), teeb töö
ära, laeb tulemuse bucketisse ja **kustutab masina ise**. Sinu arvutis jooksevad ainult
`gcloud` käsud. Tööd:

| Töö | Mida teeb | Sisend | Väljund |
|---|---|---|---|
| `photogrammetry` | 360° video → kaadrid, udusate väljaviskamine, COLMAP poosid, GPS-iga joondus `origin.json` raami, 2DGS treening, värviline mesh + 25k koopia | fotod ja/või `.mp4` | `mesh/<nimi>_2dgs.ply`, `mesh/<nimi>_25k.ply`, `colmap/`, `model/` |
| `blender` | headless Blender 4.5: torustiku import, hero-meshid, fassaadide küpsetus LOD2 seintele (Cycles, *Selected to Active*), AC FBX eksport | `out/` (+ `hero/`, `scene.blend`) | `rakvere.blend`, `textures/*.png`, `ac/*.fbx`, `ac/kontroll.txt` |
| `shell` | suvaline käsk masinas | mis tahes | `$RK_OUT` sisu |

Käsitööna jääb sinu kätte: hero-objektide peenjoondus LiDAR-i vastu, ristmike õmblemine,
KN5 tegemine ksEditoris/FTE-s ning AC tühjad objektid (`AC_START_0` jne).

---

## Kulud ja krediit

Sul on ~52 € Google Developer Programi krediiti (6 × ~8,7 €). Hinnad on **hinnangud**:
kontrolli [GPU hinnakirja](https://cloud.google.com/compute/gpus-pricing) ja
[spot-hindu](https://cloud.google.com/spot-vms/pricing) piirkonnas `europe-west4`.

| Kulu | Hinnang |
|---|---|
| L4 spot (`g2-standard-8`, 24 GB VRAM) | ~0,30–0,45 €/h |
| T4 spot (`n1-standard-8`, 16 GB VRAM) | ~0,20–0,30 €/h |
| 150 GB ketas masina eluajal | ~0,02 €/h (masin kustutatakse, ketas koos sellega) |
| Bucket (fotod, tulemused) | ~0,02 € / GB kuus |
| Allalaadimine arvutisse | ~0,10 € / GB |

| Töö | Aeg L4-ga (hinnang) | Hind |
|---|---|---|
| Esimene käivitus (tarkvara paigaldus, läheb vahemällu) | +15–25 min | ~0,15 € |
| Tarvas, 150 fotot | ~45–60 min | ~0,30 € |
| Pika tn lõik, 300 m 360° video (~1200 kaadrit) | ~1,5–2 h | ~0,70 € |
| Blender: stseen + 4K küpsetus + eksport | ~10–20 min | ~0,10 € |

Seega jätkub krediiti kümneteks GPU-tundideks. **Kaks asja kontrolli kohe:**

1. Billing → Credits → ava iga rea nool: **aegumiskuupäev** ja **Usage scope**
   (kas Compute Engine ja Cloud Storage on kaetud). Kuised krediidid võivad aeguda enne välitöid.
2. Pane eelarve hoiatus (allpool, samm 4). Hoiatus ei peata kulu, kui krediit otsa saab,
   hakatakse kaarti debiteerima.

### Kaitse, mis on skriptidesse sisse ehitatud

* Ainult **spot**-masinad (60–90% odavamad). Google võib masina igal hetkel ära võtta: siis
  masin kustub, töö katkeb. COLMAP poosid salvestatakse kohe bucketisse, korduskäivitus jätkab 2DGS-ist.
* `--max-run-duration` (vaikimisi **6 h**): Google kustutab masina igal juhul.
* Töö lõpus kustutab masin ennast ise (`gcloud compute instances delete`).
* Valvur kontrollib iga 2 min: kui tööd ei käi, SSH-d pole ja GPU koormus < 5%
  `idle_minutes` (20) jooksul, kustutab masina.
* Hädapidur: `python cloud/gpu.py delete --all` või Console → Compute Engine → VM instances.
* Bucketi `logs/` aegub 30 päeva, `cache/` 60 päeva pärast.

---

## 1. Ühekordne seadistus

**Google Cloud CLI** Windowsile: <https://cloud.google.com/sdk/docs/install> (installer), siis PowerShellis:

```powershell
gcloud init                 # logi sisse, vali või loo projekt
gcloud auth login
```

Alternatiiv: [Cloud Shell](https://shell.cloud.google.com) brauseris (gcloud on seal valmis,
kloonid repo sinna). Fotod on mugavam üles laadida oma arvutist.

**Projekt.** Console → projekti valik → *New project* (nt `rakvere-sim`). Seo see arveldusega,
millel krediit on (Billing → *Link a billing account*). GPU vajab tasulist arveldust:
tasuta prooviperioodi kontoga GPU-d ei saa.

**Seaded:**

```powershell
copy cloud\config.example.json cloud\config.local.json
# ava config.local.json ja pane "project": "<sinu projekti ID>"
```

| Võti | Vaikimisi | Tähendus |
|---|---|---|
| `region`, `zones` | `europe-west4` (Holland), a/b/c | L4 ja T4 on seal olemas; kui tsoonis pole vaba spot-GPU-d, proovitakse järgmist |
| `gpu` | `l4` | `l4` (24 GB, kiirem) või `t4` (16 GB, odavam) |
| `disk_gb` | 150 | masina ketas |
| `max_run_hours` | 6 | kõva ülempiir ühe masina elueale |
| `idle_minutes` | 20 | jõudeolek enne kustutamist |
| `image` | tühi | tühi = uusim Deep Learning VM perekonnast `image_families` (vaikimisi common-cu129-ubuntu-2204-nvidia-580, CUDA 12.9, Ubuntu 22.04) |
| `blender_series` | `4.5` | Blenderi LTS seeria (avaneb ka uuemas Blenderis) |

## 2. API-d, bucket, teenusekonto

```powershell
python cloud/gpu.py setup
```

Lülitab sisse Compute Engine / Storage / IAM API, loob privaatse bucketi
`gs://<projekt>-rakvere` (samas piirkonnas, siis andmeliiklus masinaga on tasuta) ja
teenusekonto `rakvere-gpu`, mis tohib ainult masinaid hallata (ennast kustutada), logisid
kirjutada ja sellesse bucketisse kirjutada. Iga käsku saab enne proovida `--dry-run`-iga.

## 3. GPU kvoot (tee kohe, kinnitus võib võtta päeva)

Uutel projektidel on GPU kvoot **0**.

```powershell
python cloud/gpu.py quota
```

Kui seal on 0:

1. Ava Console → **IAM & Admin → Quotas & System Limits**
   (<https://console.cloud.google.com/iam-admin/quotas>).
2. Filtris otsi **GPUs (all regions)** (`compute.googleapis.com/gpus_all_regions`) → märgi rida → **Edit** → uus väärtus **1**.
3. Sama piirkonna kohta: **Preemptible NVIDIA L4 GPUs**, *region: europe-west4* → **1**
   (T4 jaoks *Preemptible NVIDIA T4 GPUs*). Kui see on juba ≥ 1, jäta vahele.
4. Põhjenduseks: *"Photogrammetry / 3D reconstruction for a hobby driving-simulator track, 1 spot GPU at a time."*
5. Kinnitus tuleb e-postiga (minutid kuni ~2 päeva). Uue arvelduskonto puhul võib Google
   küsida maksete ajalugu; siis aitab ainult ootamine.

## 4. Eelarve hoiatus

Console → **Billing → Budgets & alerts → Create budget**:

1. *Scope*: projektid = sinu projekt, teenused = kõik.
2. **Credits: võta linnuke maha** (*Discounts* jäta). Siis loeb eelarve kulu enne krediiti
   ja hoiatus tuleb enne, kui krediit otsa saab.
3. *Time range*: **Custom range** täna kuni krediidi viimane aegumiskuupäev (või *Yearly*).
4. *Amount*: **50 €**.
5. *Thresholds*: 25%, 50%, 90%, 100% → e-post arveldusadministraatoritele.

Kui hoiatus tuleb: `python cloud/gpu.py status`, siis vajadusel `delete --all`.

---

## Töövoog

### Fotogrammeetria (Tarvas, linnus, Pika tn)

```powershell
# fotod: üks alamkaust = üks kaamera; 360° video: Insta360 Studio-st eksporditud equirect .mp4
python cloud/gpu.py upload D:\valitood\tarvas tarvas
python cloud/gpu.py run photogrammetry tarvas --mode bounded
python cloud/gpu.py logs tarvas            # korda; lõpus "TÖÖ VALMIS"
python cloud/gpu.py download tarvas        # -> cloud_out\tarvas\

python cloud/gpu.py upload D:\valitood\pikk_loik1 pikk1
python cloud/gpu.py run photogrammetry pikk1 --mode unbounded
```

| Valik | Vaikimisi | Millal muuta |
|---|---|---|
| `--mode` | `bounded` | `unbounded` tänavale/fassaadidele (2DGS `depth_ratio 0`, piiramata TSDF) |
| `--matcher` | `auto` | auto = `sequential` videole või > 400 pildi korral, muidu `exhaustive` |
| `--iterations` | 30000 | 7000 kiireks prooviks |
| `--video-fps` | 1 | 2, kui kõnnid kiiremini kui ~4 km/h |
| `--drop-blurry` | 0.15 | 0, kui fotod on käsitsi valitud |
| `--no-georef` | | ära joonda GPS-i järgi |
| `--mesh-res` | 1024 | 2048 detailsema meshi jaoks (rohkem mälu) |

**Joondus.** Kui fotodel on EXIF GPS (telefon, droon), joondatakse COLMAP mudel
`model_aligner`-iga otse `origin.json` raami (`colmap/GEOREF` ütleb tulemuse). Telefoni GPS
on ~3–5 m täpne: mõõtkava ja suund tulevad õiged, nihe korrigeeri Blenderis
`lidar_ground_local.ply` vastu. 360°-videost lõigatud kaadritel GPS-i pole: mudel jääb
suvalisse raami ja joondad käsitsi (vt allpool *scene.blend*).

**Katkestus.** Kui spot-masin võeti ära, käivita sama käsk uuesti: COLMAP poosid võetakse
bucketist ja alustatakse 2DGS-ist.

### Blender: küpsetus ja AC eksport

```powershell
# torustiku väljund (python -m rakvere all) bucketisse
python cloud/gpu.py upload out scene1/out
python cloud/gpu.py run blender scene1 --hero tarvas pikk1
python cloud/gpu.py download scene1
```

Masinas: `build_scene.py` → `track_ac.py` → `bake_facades.py` → `dress_city.py` → `street_ac.py` → `export_ac.py` → `render_preview.py` → `kn5_ac.py`
(kaustas `blender/headless/`).

* **track**: teelindile tekstuurid (asfalt, graniitsillutis, äärekivi, kõnnitee; diffuse + normal,
  korduvad 4 m järel nagu teelindi UV), DTM surutakse tee alla (−0,25 m, servast 3 m üleminek) ja
  nimetatakse `1GRASS_maastik`, kollektsiooni **AC** tulevad `AC_START_0`, `AC_PIT_0`,
  `AC_HOTLAP_START_0`, `AC_TIME_0_L/R` (keskjoone algusest, Y-telg sõidusuunas).
  Ilma hero-objektideta jääb bake lihtsalt vahele.
  Lisaks: nähtamatud põrkeseinad `1WALL_*` (kollektsioon **Seinad**, kõnnitee taga),
  4 stardi- ja boksikohta ning `ac/ui/ui_track.json`, `ac/ui/outline.png`, `ac/map.png`, `ac/data/map.ini`.
* **city** (`dress_city.py`, pärast bake'i): nähtavate LOD2 hoonete katused saavad ortofoto.
  Hoone tüüp tuleb kujust: kirik/torn, paneelmaja, puitmaja või krohvitud kivimaja. Seinad
  lõigatakse esimese korruse kõrguselt: all on sokkel, uks ja aknad, üleval korduvad korrused.
  `out/trees_local.csv` (torustik leiab puud LiDAR-ist) -> kollektsioon **Puud**; välja
  jäetakse puud tee peal ja hoonetes.
* **street** (`street_ac.py`): teemärgistus kollektsiooni **Margid** (katkendlik keskjoon
  asfaldil laiusega >= 5,5 m, sebrad OSM-i ülekäiguradadel, kabemustriga start-finiš).
  Tänavainventar kollektsiooni **Inventar**: valgustid (vanalinnas laternad), liiklusmärgid,
  foorid, pingid, prügikastid ning aiad, müürid ja hekid. Andmed tulevad failist
  `out/osm_objektid_local.json` (`python -m rakvere osm-objects`; pilvemasin pärib selle ise
  Overpassist). Ilma OSM-ita pannakse valgustid iga 30 m järel paremale kõnniteele.

* `--hero` võtab fotogrammeetria tulemused: `*_2dgs.ply` läheb kollektsiooni **HeroHigh**
  (küpsetuse allikas, ei ekspordita), `*_25k.ply` kollektsiooni **Hero**.
* Küpsetus: iga allika jaoks valitakse LOD2 hooned, mille seinad jäävad selle ümbrisesse,
  tehakse koopiad → `Fassaadid/FASSAAD_<nimi>` (seinad, UV atlas, `<nimi>_diffuse.png`) ja
  `KATUS_<nimi>`. Algsed LOD2 hooned peidetakse. EMIT režiim: valgus ei küpseta sisse.
  Kohad, kuhu fotodelt infot pole (hoovid), saavad neutraalse halli.
* Valikud: `--bake-res 4096`, `--cage 0.5` (kiire ulatus seinast, m; suurenda, kui joondus on ebatäpne),
  `--steps build,track,bake,city,street,export,render,kn5`,
  `--export Rada,MaRu,Puud,Seinad,Margid,Inventar,Fassaadid,Hero,AC`.
* Eksport tükeldab liiga suured meshid (DTM) 100 m ruutudeks (`--tile`) ja paneb `ac/data/surfaces.ini` kõrvale.
* **kn5** (`kn5_ac.py`): KN5 otse Blenderist, ksEditorit pole vaja. Kirjutajaks on
  [moppius/blender-assetto-corsa-tools](https://github.com/moppius/blender-assetto-corsa-tools)
  (GPL-3, masin kloonib selle kindla commit'iga, repos seda pole). Rada on mooduliteks
  `models.ini` kaudu: `rakvere.kn5` (Rada, Seinad, Margid, AC ankrud; nimi peab võrduma raja kausta nimega, muidu AC ütleb "TRACK NOT FOUND"), `rakvere_linn.kn5`
  (MaRu, Fassaadid, Hero) ja `rakvere_inventar.kn5` (Puud, Inventar). Shader: normal map'iga
  materjal `ksPerPixelNM`, muu `ksPerPixel`; tekstuurita materjal saab 4x4 PNG põhivärvist.
  `1WALL_*` on nähtamatud. Tulemus on `rada/rakvere/`, aruanne `rada/kn5_kontroll.txt`.
* Valmis AC pakk on `output/<nimi>/rakvere_ac.zip` (sees kaust `rakvere/`): paki lahti
  `assettocorsa/content/tracks/` alla, kõik muu on valmis. Kui KN5 samm ebaõnnestub, on zip-is
  FBX-id ksEditori jaoks. AI joon (`ai/fast_lane.ai`) tuleb mängus salvestada.
* `ac/kontroll.txt` märgib AC probleemid: mesh > 65 535 tipu, valesti nimetatud sõidetavad pinnad, puuduv materjal.

**Käsitsi joondatud stseen.** Kui hero-objekt vajab peenjoondust, tee see oma Blenderis,
salvesta `scene.blend` ja pane see sisendisse:

```powershell
python cloud/gpu.py upload C:\rakvere\pilve scene1   # sisaldab out\ ja scene.blend
python cloud/gpu.py run blender scene1 --steps build,track,bake,export
```

Sama nimega objektid jäävad `scene.blend`-ist alles (ei imporditud üle).

Samu skripte saab käivitada ka oma arvutis:
`blender -b scene.blend -P blender/headless/bake_facades.py -- --textures tex --save scene.blend`.

### Interaktiivne masin

```powershell
python cloud/gpu.py run shell proov --keep --command "nvidia-smi"
python cloud/gpu.py ssh proov
```

`--keep` jätab masina pärast tööd alles; valvur kustutab selle 20 min pärast, kui SSH on
suletud. Masinas: tarkvara `/opt/rakvere/sw/`, repo `/opt/rakvere/repo/`, töö `/mnt/work/`.

## Käsud

| Käsk | |
|---|---|
| `setup` | API-d, bucket, teenusekonto, kood bucketisse |
| `quota` | GPU kvoot |
| `upload <kaust> <nimi>` | → `gs://<bucket>/input/<nimi>/` |
| `run <töö> <nimi> [valikud]` | loo masin, tee töö, kustuta masin |
| `logs <nimi> [--serial]` | töö logi (`--serial`: alglaadimise väljund) |
| `download <nimi> [kaust] [--all]` | `output/<nimi>/` → `cloud_out/<nimi>/` (`--all` ka vaheandmed) |
| `status` | töötavad masinad ja tulemused |
| `ssh <nimi>` | SSH |
| `delete <nimi>` / `delete --all` | kustuta masin(ad) |

## Tõrked

| Sümptom | Põhjus / lahendus |
|---|---|
| `Quota 'GPUS_ALL_REGIONS' exceeded` | samm 3 |
| `ZONE_RESOURCE_POOL_EXHAUSTED` kõigis tsoonides | spot-GPU-sid pole vabu: proovi hiljem, `--zone europe-west1-b` või `"gpu": "t4"` |
| logi pole 5 min jooksul | `logs <nimi> --serial`; DLVM paigaldab esimesel käivitusel NVIDIA draiveri |
| `COLMAP jagas pildid N mudeliks` | kattuvus on puudulik: rohkem fotosid üleminekutel, `--matcher exhaustive` |
| 2DGS `CUDA out of memory` | `--resolution 2` või T4 asemel L4 |
| `status` näitab `TERMINATED` masinat | iseenda kustutamine ebaõnnestus: `delete --all` (seisev ketas maksab) |
