"""PASO 2 (solo modo real) - Exporta desde Earth Engine el panel celda x mes con todas las variables.

Para cada celda de CELDA_M metros y cada mes calcula:
  * NDVI, NDMI, BSI (principales) y MSAVI, GVMI (extensión) de Sentinel-2, con máscara Cloud Score+ y mediana mensual;
  * VV y VH de Sentinel-1 (dB, siempre la misma órbita);
  * lluvia acumulada de 72 horas, 7 y 30 días al final del mes (CHIRPS o GPM);
y, una sola vez, la pendiente y la altitud (SRTM).

RECOMENDACIÓN: empiece con VENTANA_KM = 10 en config.py (unas 400 celdas). Cuando funcione, ponga VENTANA_KM = None.
Verificación: el script imprime el área de la primera celda; debe ser cercana a CELDA_M**2 (250 000 m2 para 500 m).

Salida en Google Drive/EarthEngine -> descárguela a datos/real/:
  malla_celdas.geojson, estaticas_celdas.csv y panel_celdas_AAAA.csv (uno por año)
Además necesita su inventario de deslizamientos en datos/real/eventos.csv (columnas: fecha, lon, lat).
"""
import argparse

import ee

import config
import ee_utils


def lanzar_tareas(solo_panel=False, anios=None):
    ee_utils.iniciar()
    aoi = ee_utils.cargar_area()
    s2, s1 = ee_utils.coleccion_s2(aoi), ee_utils.coleccion_s1(aoi)
    grid = ee_utils.construir_malla(aoi)
    n_celdas = grid.size().getInfo()
    area = grid.first().geometry().area(1).getInfo()
    print(f"Celdas: {n_celdas:,} | área de la primera celda: {area:,.0f} m2 (esperado ~{config.CELDA_M ** 2:,})")

    est = ee_utils.imagen_estatica().reduceRegions(collection=grid, reducer=ee.Reducer.mean(), scale=30, tileScale=4)
    tareas = [] if solo_panel else [
        ee.batch.Export.table.toDrive(collection=grid.select(["lon", "lat"]), description="malla_celdas", fileNamePrefix="malla_celdas",
                                      folder=config.CARPETA_DRIVE, fileFormat="GeoJSON"),
        ee.batch.Export.table.toDrive(collection=est, description="estaticas_celdas", fileNamePrefix="estaticas_celdas",
                                      folder=config.CARPETA_DRIVE, fileFormat="CSV", selectors=["lon", "lat", "pendiente", "altitud"]),
    ]
    por_anio = {}
    for i, m in enumerate(ee_utils.meses_python()):
        por_anio.setdefault(m.year, []).append(i)
    columnas = ["lon", "lat", "fecha"] + ee_utils.INDICES_S2 + ee_utils.BANDAS_RADAR + ee_utils.BANDAS_LLUVIA
    if anios:
        por_anio = {a: v for a, v in por_anio.items() if a in anios}
    for anio, indices_mes in por_anio.items():
        def celdas_mes(i):
            ini = ee.Date(config.INICIO).advance(ee.Number(i), "month")
            r = ee_utils.imagen_mes(s2, s1, ini).reduceRegions(collection=grid, reducer=ee.Reducer.mean(), scale=config.ESCALA_M, tileScale=4)
            return r.map(lambda f: f.set("fecha", ini.format("YYYY-MM")))
        fc = ee.FeatureCollection(ee.List(indices_mes).map(celdas_mes)).flatten()
        tareas.append(ee.batch.Export.table.toDrive(collection=fc, description=f"panel_celdas_{anio}", fileNamePrefix=f"panel_celdas_{anio}",
                                                    folder=config.CARPETA_DRIVE, fileFormat="CSV", selectors=columnas))
    for t in tareas:
        t.start()
    print(f"{len(tareas)} tareas enviadas ({'' if solo_panel else 'malla + estáticas + '}{len(por_anio)} años: {sorted(por_anio)}).")
    return tareas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-panel", action="store_true", help="no vuelve a exportar la malla ni las estáticas")
    ap.add_argument("--anios", type=int, nargs="*", help="solo estos años, por ejemplo --anios 2019 2020")
    args, _ = ap.parse_known_args()
    tareas = lanzar_tareas(args.solo_panel, args.anios)
    print("Estado cada 30 segundos:")
    ee_utils.esperar(tareas)
    print(f"\nListo. Descargue los archivos desde Google Drive/{config.CARPETA_DRIVE} a datos/real/")
