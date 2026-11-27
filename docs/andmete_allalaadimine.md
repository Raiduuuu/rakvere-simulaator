# MaRu andmete allalaadimine

Vajalik ala (trass + 150 m puhver), L-EST97 / EPSG:3301:

| | min | max |
|---|---|---|
| Easting (E) | 633 514 | 634 143 |
| Northing (N) | 6 580 489 | 6 581 651 |

WGS84: 59.3415…59.3517 N, 26.3467…26.3585 E (≈ 630 × 1160 m).
Täpsed piirid kirjutab `python -m rakvere route` faili `out/bbox_3301.json`.

## Kust

Maa- ja Ruumiameti geoportaal (`geoportaal.maaamet.ee`), avaandmete
allalaadimise rakendused. Menüüde nimed võivad muutuda, aga põhimõte on sama:
kaardil vali **kõik kaardilehed, mis ülaltoodud ala puudutavad** (tõenäoliselt 2–4
lehte, sest ala on piki põhja-lõuna telge pikk).

| Kiht | Mida valida | Kuhu panna |
|---|---|---|
| Kõrgusmudel (DTM) | maapinna mudel, **1 m**, GeoTIFF | `raw/dtm/` |
| Ortofoto | värviline ortofoto, GeoTIFF (uusim kevadine lend) | `raw/orto/` |
| LiDAR | klassifitseeritud punktipilv, `.laz` (uusim lend) | `raw/lidar/` |
| 3D hooned | LOD2, **CityGML** (OBJ ainult siis, kui GML-i pole) | `raw/lod2/` |

Märkused:

* Failinimesid ei pea muutma. Skript loeb kõik kaustas olevad failid ja liidab need.
* DTM: 0,5 m pole MVP jaoks vaja. Sõidupind tuleb teelindist, maastik on taust.
  Kui laadisid 0,5 m, teeb `prepare --dtm-res 1.0` selle 1 m peale.
* LiDAR-ist võetakse vaikimisi ainult maapinna punktid (klass 2). Kui
  Blender jääb punktipilvega aeglaseks, kasuta `prepare --ply-every 4`.
* Kui LOD2 OBJ annab vea "juba nihutatud", on eksportija teinud oma nihke:
  kasuta CityGML-i.

## Pärast allalaadimist

```bash
python -m rakvere prepare
python -m rakvere ribbon
```

Seejärel Blenderis `blender/import_rakvere.py`.
