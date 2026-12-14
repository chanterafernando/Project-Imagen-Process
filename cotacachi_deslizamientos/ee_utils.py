"""Funciones de Earth Engine del paso 2.

AVISO: este código se escribió siguiendo la documentación de Earth Engine, pero no se pudo ejecutar
con su cuenta. Empiece con VENTANA_KM = 10 y revise que las columnas del CSV coincidan con lo esperado.
"""
import time

import ee
import pandas as pd

import config

INDICES_S2 = config.INDICES_PRINCIPALES + config.INDICES_EXTENSION
BANDAS_RADAR = ["VV", "VH"]
BANDAS_LLUVIA = ["lluvia_72h", "lluvia_7d", "lluvia_30d"]
DIAS_LLUVIA = {"lluvia_72h": 3, "lluvia_7d": 7, "lluvia_30d": 30}


def iniciar():
    """Conecta con Earth Engine. La primera vez abre el navegador para autorizar."""
    try:
        ee.Initialize(project=config.PROYECTO_EE)
    except Exception:
        print("Primera vez: se abrirá el navegador para autorizar Earth Engine...")
        ee.Authenticate()
        ee.Initialize(project=config.PROYECTO_EE)
    print("Earth Engine listo. Proyecto:", config.PROYECTO_EE)


def area_cotacachi():
    """Polígono del cantón: el asset de ASSET_AREA o, si es None, el shapefile local datos/area/Cotacachi.shp."""
    if config.ASSET_AREA:
        return ee.FeatureCollection(config.ASSET_AREA).geometry()
    import geopandas as gpd
    g = gpd.read_file(config.RUTA_SHP).to_crs(4326)
    geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
    return ee.Geometry(geom.__geo_interface__, None, False)     # geodésico = False: coordenadas planas lon/lat


def cargar_area():
    """Geometría de estudio: el área completa o una ventana de prueba."""
    aoi = area_cotacachi()
    if config.VENTANA_KM:
        lon, lat = config.CENTRO_VENTANA or aoi.centroid(1).coordinates().getInfo()
        d = config.VENTANA_KM / 2 / 111.32                       # kilómetros a grados (cerca del ecuador)
        aoi = aoi.intersection(ee.Geometry.Rectangle([lon - d, lat - d, lon + d, lat + d]), 1)
        print(f"Ventana de prueba de {config.VENTANA_KM} km centrada en ({lon:.4f}, {lat:.4f})")
    else:
        print("Área: completa")
    return aoi


def construir_malla(aoi):
    """Malla de celdas de CELDA_M metros, con el centro (lon, lat) de cada celda como propiedades."""
    grid = aoi.coveringGrid(ee.Projection(config.EPSG_CELDA), config.CELDA_M)

    def centro(f):
        c = f.geometry().centroid(1).coordinates()
        return f.set({"lon": c.get(0), "lat": c.get(1)})

    return grid.map(centro)


def meses_python():
    return pd.date_range(config.INICIO, pd.Timestamp(config.FIN) - pd.offsets.MonthBegin(1), freq="MS")


def imagen_vacia(nombres):
    """Imagen totalmente enmascarada: evita errores en meses sin imágenes."""
    return ee.Image.constant([0] * len(nombres)).rename(nombres).toFloat().updateMask(ee.Image(0))


# ---------------------------------------------------------------- Sentinel-2: índices ópticos
def calcular_indices(img):
    """Enmascara nubes con Cloud Score+ y calcula los cinco índices (reflectancia = DN / 10000)."""
    img = img.updateMask(img.select("cs_cdf").gte(config.UMBRAL_CLOUD_SCORE))
    b2, b4, b8, b11, b12 = [img.select(b).divide(10000) for b in ("B2", "B4", "B8", "B11", "B12")]
    ndvi = b8.subtract(b4).divide(b8.add(b4)).rename("NDVI")
    ndmi = b8.subtract(b11).divide(b8.add(b11)).rename("NDMI")
    bsi = b11.add(b4).subtract(b8.add(b2)).divide(b11.add(b4).add(b8.add(b2))).rename("BSI")
    t = b8.multiply(2).add(1)
    msavi = t.subtract(t.pow(2).subtract(b8.subtract(b4).multiply(8)).sqrt()).divide(2).rename("MSAVI")
    gvmi = b8.add(0.1).subtract(b12.add(0.02)).divide(b8.add(0.1).add(b12.add(0.02))).rename("GVMI")
    return ndvi.addBands([ndmi, bsi, msavi, gvmi]).toFloat().copyProperties(img, ["system:time_start"])


def coleccion_s2(aoi):
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate(config.INICIO, config.FIN)
    if config.FILTRO_ESCENA_NUBES is not None:
        col = col.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.FILTRO_ESCENA_NUBES))
    return col.linkCollection(csp, ["cs_cdf"]).map(calcular_indices)


def compuesto_s2(col, ini):
    """Mediana de las observaciones válidas del mes (imagen vacía si el mes no tiene escenas).

    No se mezcla la imagen vacía con la colección: Earth Engine exige que todas las bandas tengan el mismo tipo
    y falla con «Mismatched type for band 'GVMI'». Se elige una u otra con ee.Algorithms.If.
    """
    mes = col.filterDate(ini, ini.advance(1, "month")).select(INDICES_S2)
    return ee.Image(ee.Algorithms.If(mes.size().gt(0), mes.median().toFloat(), imagen_vacia(INDICES_S2)))


# ---------------------------------------------------------------- Sentinel-1: VV y VH (misma órbita siempre)
def coleccion_s1(aoi):
    return (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi).filterDate(config.INICIO, config.FIN)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.eq("orbitProperties_pass", config.S1_ORBITA))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(BANDAS_RADAR))


def compuesto_s1(col, ini):
    """Promedio mensual en decibelios (se promedia en escala lineal y luego se pasa a dB).

    El ruido granulado (speckle) se reduce además al promediar todos los píxeles de la celda.
    """
    mes = col.filterDate(ini, ini.advance(1, "month"))
    lineal = mes.map(lambda i: ee.Image(10).pow(i.divide(10)).copyProperties(i, ["system:time_start"]))
    db = lineal.mean().log10().multiply(10).rename(BANDAS_RADAR).toFloat()
    return ee.Image(ee.Algorithms.If(mes.size().gt(0), db, imagen_vacia(BANDAS_RADAR)))


# ---------------------------------------------------------------- lluvia acumulada hasta el final de cada mes
def lluvia_acumulada(fin, dias):
    """Lluvia (mm) de los `dias` días anteriores a `fin` (no usa lluvia posterior)."""
    ini = fin.advance(-dias, "day")
    if config.LLUVIA_FUENTE == "CHIRPS":
        return ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(ini, fin).select("precipitation").sum()
    gpm = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").filterDate(ini, fin).select("precipitation")
    return gpm.sum().multiply(0.5)                                  # mm/h cada 30 min -> mm


def bandas_lluvia_ventanas(ini_mes, dias_lista):
    """Lluvia acumulada (mm) en cada ventana de `dias_lista` días que termina el último día del mes."""
    fin = ini_mes.advance(1, "month")
    return ee.Image.cat([lluvia_acumulada(fin, d).rename(f"lluvia_{d}d") for d in dias_lista]).toFloat()


def bandas_lluvia(ini_mes):
    fin = ini_mes.advance(1, "month")
    return ee.Image.cat([lluvia_acumulada(fin, d).rename(n) for n, d in DIAS_LLUVIA.items()]).toFloat()


# ---------------------------------------------------------------- imágenes que se resumen por celda
def imagen_mes(col_s2, col_s1, ini):
    return ee.Image.cat([compuesto_s2(col_s2, ini), compuesto_s1(col_s1, ini), bandas_lluvia(ini)])


def imagen_estatica():
    """Pendiente (grados) y altitud (m) de SRTM a 30 m. Alternativa: COPERNICUS/DEM/GLO30."""
    srtm = ee.Image("USGS/SRTMGL1_003")
    return ee.Image.cat([ee.Terrain.slope(srtm).rename("pendiente"), srtm.select("elevation").rename("altitud")])


def esperar(tareas, cada=30):
    """Espera a que terminen las tareas de exportación y muestra su estado."""
    pendientes = list(tareas)
    while pendientes:
        time.sleep(cada)
        for t in list(pendientes):
            st = t.status()
            print(time.strftime("%H:%M:%S"), st.get("description"), st["state"])
            if st["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
                if st["state"] != "COMPLETED":
                    print("   Error:", st.get("error_message"))
                pendientes.remove(t)
