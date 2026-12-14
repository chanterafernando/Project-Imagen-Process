"""PASO 2b - Exporta desde Earth Engine SOLO la lluvia acumulada en varias ventanas (1, 2, 3, 4, 5, 6 y 7 días).

Es mucho más liviano que el paso 2 (no toca Sentinel-1 ni Sentinel-2), así que tarda minutos y no horas.
Cada ventana termina el último día de cada mes, igual que la lluvia de 72 h y 7 días del panel principal.
Las ventanas se cambian en config.py (LLUVIA_VENTANAS_DIAS).

Salida en Google Drive/EarthEngine -> descárguela a datos/real/:
  lluvia_celdas_2019.csv ... lluvia_celdas_2026.csv

    python 02b_ee_exportar_lluvia.py                 (todos los años)
    python 02b_ee_exportar_lluvia.py --anios 2023    (solo algunos años, para probar)
"""
import argparse

import ee

import config
import ee_utils


def lanzar_tareas(anios=None):
    ee_utils.iniciar()
    aoi = ee_utils.cargar_area()
    grid = ee_utils.construir_malla(aoi)
    print(f"Celdas: {grid.size().getInfo():,} | ventanas de lluvia (días): {config.LLUVIA_VENTANAS_DIAS}")
    por_anio = {}
    for i, m in enumerate(ee_utils.meses_python()):
        por_anio.setdefault(m.year, []).append(i)
    if anios:
        por_anio = {a: v for a, v in por_anio.items() if a in anios}
    columnas = ["lon", "lat", "fecha"] + [f"lluvia_{d}d" for d in config.LLUVIA_VENTANAS_DIAS]
    tareas = []
    for anio, indices_mes in por_anio.items():
        def celdas_mes(i):
            ini = ee.Date(config.INICIO).advance(ee.Number(i), "month")
            img = ee_utils.bandas_lluvia_ventanas(ini, config.LLUVIA_VENTANAS_DIAS)
            # CHIRPS mide unos 5 km: reducir a 1000 m basta y es rápido
            r = img.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), scale=1000, tileScale=4)
            return r.map(lambda f: f.set("fecha", ini.format("YYYY-MM")))
        fc = ee.FeatureCollection(ee.List(indices_mes).map(celdas_mes)).flatten()
        tareas.append(ee.batch.Export.table.toDrive(collection=fc, description=f"lluvia_celdas_{anio}",
                                                    fileNamePrefix=f"lluvia_celdas_{anio}", folder=config.CARPETA_DRIVE,
                                                    fileFormat="CSV", selectors=columnas))
    for t in tareas:
        t.start()
    print(f"{len(tareas)} tareas enviadas ({sorted(por_anio)}).")
    return tareas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anios", type=int, nargs="*", help="solo estos años, por ejemplo --anios 2023 2024")
    args, _ = ap.parse_known_args()
    tareas = lanzar_tareas(args.anios)
    print("Estado cada 30 segundos:")
    ee_utils.esperar(tareas)
    print(f"\nListo. Descargue lluvia_celdas_*.csv desde Google Drive/{config.CARPETA_DRIVE} a datos/real/")
