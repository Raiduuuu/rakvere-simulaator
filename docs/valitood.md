# Välitööd (hilisem etapp)

> Allikas: Raidu ja Gemini plaan, 27.11.2026. Torustikku selle jaoks veel ei ehitata.
> Kõik välitööde tulemused joondatakse samasse `origin.json` raami.

Kaks püüdmisrežiimi:

* **Pikk tänav**: pikk fassaadikoridor → 360°-video (aeg ja kattuvus).
* **Tarvas ja ordulinnus**: hero-objektid → üksikfotod (teravam geomeetria ja tekstuur).

## 1. Ilm ja kellaaeg

* Ainult ühtlane lauspilvisus. Otsene päike küpsetab varjud tekstuuri ja AC-s
  liikuva päikese all reedavad need fotoallika.
* Kuiv kate, lumeta päev. Märjad pinnad annavad peegeldusi, mida fotogrammeetria
  ja 3DGS tõlgendavad hõljuva geomeetriana.
* Pühapäeva hommik kell 07–09: kõige vähem liiklust, jalakäijaid ja pargitud autosid.
* Lukusta valge tasakaal (5500–6000 K) ja säritus kõigil kaameratel.

## 2. Kaamera

| | Pikk tänav (360°) | Tarvas, linnus (fotod) |
|---|---|---|
| Seade | 360°-kaamera (nt Insta360 X4/X5) | peegel-/hübriidkaamera, iPhone ProRAW või droon |
| Formaat | 8K 30 fps, kõrgeim bitrate, Standard-profiil | täisresolutsiooniga fotod, mitte video |
| Säriaeg | kõndides ≥ 1/500 s, autoga (≤ 15 km/h) ≥ 1/1000 s | käsitsi ≥ 1/250 s, droonil ≥ 1/500 s |
| Ava / ISO | fikseeritud ava, ISO 100–400 (max 800) | f/5.6–f/8, ISO 100–400 |
| Valge tasakaal | lukus 5500–6000 K | lukus 5500–6000 K |
| Muu | horisondilukk sees, digisuum keelatud | fikseeritud fookus 24–35 mm ekv., digisuum keelatud |
| Kinnitus | 2,2–2,5 m statiivipulk (üle autokatuste) | käsitsi + 2–3 m monopod või droon |
| Liikumine | ~3–4 km/h, kaks läbimist (mõlema kõnnitee servas) | 3 ringi (75–80% kattuvus): üld-, 45° lähi- ja ülemine ring |

## 3. Marsruut ja kohalikud nüansid

* **Pikk tänav** (~0,9 km trassi osa): 3–4 klippi à ~300 m, vähemalt 15 m ülekattega.
  Kõnni mõlemas servas.
* **Tarvas**: tume pronks on madala mikrokontrastiga. 120–180 fotot + lähivõtted
  sarvedest, jalgadest, aluse servadest. Ülemised kaadrid monopodi või drooniga
  (avatud kategooria nõuded, kontrolli ajutisi lennupiiranguid).
* **Ordulinnus**: sõitja näeb seda Tõusu ja Vallikraavi tänavalt. Pildista
  välismüürid, lõuna- ja läänekülg, väravatornid; sisehoovi pole vaja.
* **Mõõtkava ankur**: mõõda üks pikk sirge (Tarva aluse külg või ukseava)
  sentimeetri täpsusega.

## 4. Töötlus

1. **360° → perspektiivkaadrid** (1 kaader/s, 4 suunda):
   ```bash
   ffmpeg -i pikk_tn_loik1.mp4 -vf "fps=1,v360=e:flat:yaw=-90:pitch=5:h_fov=90:v_fov=70:w=1920:h=1440" -q:v 2 frames_vasak/f_%05d.jpg
   ffmpeg -i pikk_tn_loik1.mp4 -vf "fps=1,v360=e:flat:yaw=90:pitch=5:h_fov=90:v_fov=70:w=1920:h=1440"  -q:v 2 frames_parem/f_%05d.jpg
   ffmpeg -i pikk_tn_loik1.mp4 -vf "fps=1,v360=e:flat:yaw=-45:pitch=5:h_fov=90:v_fov=70:w=1920:h=1440" -q:v 2 frames_vdiag/f_%05d.jpg
   ffmpeg -i pikk_tn_loik1.mp4 -vf "fps=1,v360=e:flat:yaw=45:pitch=5:h_fov=90:v_fov=70:w=1920:h=1440"  -q:v 2 frames_pdiag/f_%05d.jpg
   ```
2. **Filtreeri**: Laplace'i dispersiooniga välja 15–20% kõige udusemaid kaadreid;
   autodele/inimestele maskid (SAM 2 / SegFormer); kerge varjude tõstmine (+20–30%).
3. **Rekonstruktsioon**:
   * RealityScan (Tarvas, linnus, nurgamajad): Align → Define Distance (mõõdetud
     ankur) → Normal Detail → Simplify (Tarvas 15–25k, nurgamaja 2–5k kolmnurka)
     → UV + Texture Reprojection (Tarvas 4K, maja 2K) → FBX/OBJ, meetrid, Z-üles.
   * 3DGS → mesh (keerulised tänavalõigud): poosid COLMAP-ist või RealityScanist,
     2DGS või SuGaR, siis polügoonide vähendamine Blenderis.
4. **Joondamine Blenderis**: hero-objektid `lidar_ground_local.ply` (või kogu
   pilve) peale, alt kattuvad LOD2 mahud eemaldada. Pika tänava fassaadid:
   fotogrammeetria high-poly → Cycles Bake (Selected to Active) diffuse + normal
   LOD2 seintele.

## 5. Jõudlus

* Paki 150–200 m järjestikuste majade fassaadid ühele 4K atlasele; lõpus `.dds`
  (BC1 ilma alfata, BC3 alfaga).
* 2DGS/SuGaR vajab NVIDIA CUDA GPU-d (≥ 12 GB VRAM). Selleks on Google Cloudi
  spot-GPU torustik: COLMAP + 2DGS ja Blenderi küpsetus ühe käsuga, vt
  [pilv_gpu.md](pilv_gpu.md).
