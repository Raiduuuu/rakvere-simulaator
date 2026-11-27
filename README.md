# Rakvere simulaator

Rakvere vanalinna ring Assetto Corsale (CSP), hiljem samast Blenderi failist ka BeamNG.
See repo sisaldab **andmetorustikku**: MaRu avaandmed + OSM → ühine lokaalne
koordinaadiraam → Blender → teelint.

## Trass (MVP)

Kontrollitud OSM-i pealt 27.11.2026 (`data/osm/route_ways.json`):

Sõidusuund on valitud nii, et kogu ring on liikluseeskirja järgi läbitav.

| Lõik | Kate | Pikkus |
|---|---|---|
| Tallinna tn (Pikk → Kreutzwaldi) | asfalt | 43 m |
| F. R. Kreutzwaldi tn | asfalt | 181 m |
| Vallikraavi tn (lõuna suunas, läänepoolne haru) | asfalt | 432 m |
| Tõusu tn (üle Vallimäe, allamäge Pikale) | asfalt | 564 m |
| Pikk tn (Tõusu → Tallinna) | graniitsillutis (`SETT`) | 861 m |
| **Kokku (suletud ring)** | | **≈ 2,08 km** |

Tähelepanekud OSM-ist:

* **Ring on 2,08 km, mitte 2,3–2,5 km.** Tallinna tn jääb ringi vaid 43 m
  ulatuses: Kreutzwaldi suubub Tallinnasse otse Pika ristmiku kõrval.
  Tallinna lõik Lai tänavast Pikani (~230 m) ei ole ringi osa. Kui seda tahta,
  peaks see olema eraldi stardisirge või ring peaks olema pikem.
* **Tõusu põhjapoolne lõik (way 4594390) on ühesuunaline Vallikraavilt lõunasse.**
  Esialgses suunas (Pikk lõunasse → Tõusu üles → Vallikraavi põhja) sõidaks
  sellel ~256 m lõigul vastu liiklust, seetõttu sõidetakse ringi vastupidi.
  `tests/test_coords_route.py` kontrollib mõlemat varianti.
* Parkali ja Vallimäe tee ei ole trassis (jalakäijate tänavad).

Trass on kirjas failis `config/route.json`: OSM way + algus- ja lõppsõlm iga lõigu
kohta. Skript kontrollib, et lõigud jagavad päriselt sama OSM-sõlme.

## Paigaldus

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

GDAL-i käsurida pole vaja (kaardilehed liidetakse `rasterio`-ga).

## Kasutus

```bash
python -m rakvere route      # trass, ala piirid, origin.json (lukustub)
python -m rakvere prepare    # raw/ lehed -> out/ (DTM, orto, LiDAR, LOD2)
python -m rakvere ribbon     # teelint DTM-i põhjal
python -m rakvere all        # kõik järjest
python -m rakvere osm-fetch  # värskenda OSM-i andmeid
```

Toorfailid pane kausta `raw/` (vt `raw/README.md` ja
[docs/andmete_allalaadimine.md](docs/andmete_allalaadimine.md)).

Blenderis: Scripting → ava `blender/import_rakvere.py` → Run Script.
Skript tühjendab ainult oma kollektsioonid `MaRu` ja `Rada`, muu stseen jääb alles.

## Koordinaadid

* `origin.json` on **lukustatud** nullpunkt: E 633 830, N 6 581 070, Z 80,0 m
  (EH2000). See on trassi piirkasti kese, ümardatud 10 m täpsusega. Seda ei
  muudeta: iga hilisem fail (fotogrammeetria, kaamerapoosid, AC rada) sõltub sellest.
* Sisemiselt alati (Easting, Northing, kõrgus). Teljevahetus (N, E) tuvastatakse
  automaatselt väärtusvahemike järgi (LAZ päis, CityGML, OBJ veerud).
* Nihutused tehakse float64-s; Blenderisse jõuavad ainult väikesed lokaalsed
  arvud (|x|, |y| < 700 m).
* Lokaalne raam: +X ida, +Y põhi, +Z üles, meetrid. Blenderi OBJ import:
  `forward_axis='Y'`, `up_axis='Z'`.
* GPS/kaamera punktide jaoks: `Origin.wgs84_to_local(lat, lon, z)`.

## Mis muutus Gemini mustandiga võrreldes

| Probleem | Lahendus |
|---|---|
| MaRu annab andmed kaardilehtedena | `raw/<kiht>/` võib sisaldada suvalise arvu lehti; rastrid liidetakse + lõigatakse korraga, LAZ lehti loetakse järjest ja ala välised jäetakse vahele |
| 1,2 × 1,2 km fikseeritud ruut | ala = trass + 150 m puhver (≈ 630 × 1160 m) |
| Keskväljaku ankur | Gemini punkt (59.3464, 26.3555) asub tegelikult Pika tn lõunaosas. Nullpunkt on nüüd trassi kese, mis on float32 täpsuse jaoks parim |
| `read_factory_settings` Blenderis | eemaldatud; skript puhastab ainult oma kollektsioonid |
| LOD2 OBJ teljed | veergude tuvastus (E,N,Z / N,E,Z / Y-up E,Z,−N); juba nihutatud OBJ annab selge vea. Eelistatud on CityGML |
| 16-bit ortofoto + `astype(uint8)` | skaleerimine ühiste protsentiilidega (värvitasakaal säilib) + suuruse piir |
| DTM 0,5 m, aeglane Pythoni tsükkel | vaikimisi 1 m, OBJ kirjutatakse vektoriseeritult |
| Teljekontroll ainult 1. punkti järgi | mediaan + vahemiku kontroll, keeldub, kui andmed ei ole L-EST97 |
| Teed lamedalt Z=5 m | asendatud päris teelindiga (allpool) |
| `mtllib` viitas puuduvale failile | LOD2 väljund kirjutab oma `.mtl` |

## Teelint

`python -m rakvere ribbon` → `out/teelint_local.obj`, `out/teelint_keskjoon.csv`,
`out/teelint_stats.json`.

* Keskjoon 1 m jaamadeks, kerge XY silumine (Savitzky-Golay, 15 m aken).
* Kõrgus DTM-ist kolmest punktist üle tee laiuse, pikiprofiil silutud
  Savitzky-Golay filtriga (41 m aken, 2. järk). Statistikas on max kalle enne ja pärast silumist.
* Ristprofiil: 2,5% kahepoolne põikkalle, 12 cm äärekivi, 2 m kõnnitee.
* Objektid ~100 m tükkidena, AC pinnavõtmete järgi:
  `1ROAD_*` (asfalt), `1SETT_*` (graniitsillutis), `1KERB_*`, `1SIDEWALK_*`.
  `SETT` ja `SIDEWALK` on kohandatud pinnad, vt `config/ac/surfaces.ini`.
* Ristmikel teravates nurkades kattub sisekurvi profiil iseendaga. Skript
  ütleb need kohad välja (`s = … m`) ja need õmmeldakse Blenderis käsitsi.
* Laiused `config/route.json` failis on esialgsed hinnangud: mõõda ortofotolt üle.

## Pilve-GPU (fotogrammeetria, 2DGS, Blender)

`cloud/gpu.py` käivitab Google Cloudis spot-GPU masina (L4/T4), teeb töö ära ja kustutab
masina ise. Juhend, kulud, GPU kvoodi taotlemine ja eelarve hoiatus:
[docs/pilv_gpu.md](docs/pilv_gpu.md).

```bash
python cloud/gpu.py setup                                   # ühekordne
python cloud/gpu.py upload D:/valitood/tarvas tarvas
python cloud/gpu.py run photogrammetry tarvas               # COLMAP + 2DGS -> mesh
python cloud/gpu.py upload out scene1/out
python cloud/gpu.py run blender scene1 --hero tarvas        # .blend, fassaadide küpsetus, AC FBX
python cloud/gpu.py download scene1
```

Headless Blenderi skriptid (`blender/headless/`) töötavad ka kohalikus Blenderis.

## Testid

```bash
pytest
```

`tests/test_blender_headless.py` jookseb ainult siis, kui `bpy` on paigaldatud
(`pip install bpy==4.5.*`, Python 3.11), muidu jäetakse vahele.

Testid kasutavad päris OSM trassi ja sünteetilisi MaRu-laadseid andmeid
(DTM lehed, LAZ lehed koos teljevahetusega, CityGML, Y-up OBJ, 16-bit orto).
Päris MaRu failidega pole torustikku veel käivitatud.

## Litsentsid

* OSM andmed: © OpenStreetMap kaastöölised, ODbL 1.0.
* MaRu avaandmed: Maa- ja Ruumiameti avaandmete litsents (viide allikale
  rajal/modi kirjelduses).
