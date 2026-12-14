"""PASO 1 - Conocer el área de estudio: el cantón Cotacachi.

Lee el shapefile del cantón (datos/area/Cotacachi.shp), calcula sus medidas y dibuja el contorno.
Con la opción --ee también consulta Earth Engine: área geodésica, rango de altitud (SRTM) y
número de escenas Sentinel-2 disponibles.

    python 01_area_estudio.py          (solo con el shapefile local)
    python 01_area_estudio.py --ee     (agrega la consulta a Earth Engine)
"""
import argparse
import sys

import geopandas as gpd
import matplotlib

if "ipykernel" not in sys.modules:      # en Jupyter se deja el modo normal para ver las figuras
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely

import config


def unir(gs):
    return gs.union_all() if hasattr(gs, "union_all") else gs.unary_union


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ee", action="store_true", help="consulta Earth Engine (altitud y escenas)")
    args, _ = ap.parse_known_args()     # ignora los argumentos que agrega Jupyter

    salida = config.RAIZ / "resultados"
    salida.mkdir(exist_ok=True)
    if not config.RUTA_SHP.exists():
        print(f"No se encontró {config.RUTA_SHP}\n"
              "Deben estar en datos/area/ los archivos Cotacachi.shp, .shx, .dbf, .prj y .cpg.")
        return

    g = gpd.read_file(config.RUTA_SHP)
    print(f"Capa: {len(g)} polígono(s) | columnas: {list(g.columns)} | CRS: {g.crs}")
    g4326 = g.to_crs(4326)
    gutm = g.to_crs(config.EPSG_CELDA)
    geom = unir(gutm.geometry)

    area_km2 = geom.area / 1e6
    perim_km = geom.length / 1000
    minx, miny, maxx, maxy = g4326.total_bounds
    cen = gpd.GeoSeries([geom.centroid], crs=config.EPSG_CELDA).to_crs(4326).iloc[0]
    n_vert = int(shapely.get_num_coordinates(geom))
    n_celdas = area_km2 / (config.CELDA_M / 1000) ** 2

    lineas = [
        "ÁREA DE ESTUDIO: CANTÓN COTACACHI (provincia de Imbabura, Ecuador)",
        "",
        f"Superficie (proyección {config.EPSG_CELDA}) : {area_km2:,.1f} km2",
        f"Perímetro                                 : {perim_km:,.1f} km",
        f"Extensión  longitud {minx:.4f} a {maxx:.4f} | latitud {miny:.4f} a {maxy:.4f}",
        f"Centroide  longitud {cen.x:.4f} | latitud {cen.y:.4f}",
        f"Vértices del contorno                     : {n_vert:,}",
        "",
        f"Con celdas de {config.CELDA_M} m el cantón se divide en unas {n_celdas:,.0f} celdas.",
        f"Con celdas de 100 m serían unas {area_km2 / 0.01:,.0f}: demasiado para Earth Engine con 93 meses y las 10 bandas del panel.",
        f"Cada celda de {config.CELDA_M} m tiene {(config.CELDA_M / config.ESCALA_M) ** 2:,.0f} píxeles de {config.ESCALA_M} m,"
        " suficientes para una mediana mensual estable.",
        "",
        "Por qué importa para el proyecto:",
        "  * El cantón va de la zona andina (volcán Cotacachi) hacia Intag y el Chocó: mucho gradiente de altitud y clima.",
        "  * La nubosidad es alta y reduce las imágenes útiles, sobre todo en la temporada lluviosa (octubre a mayo).",
        "  * Por eso los índices se analizan como anomalías respecto al mes del año y por celda, no como promedios del cantón.",
    ]

    if args.ee:
        import ee

        import ee_utils
        ee_utils.iniciar()
        aoi = ee_utils.area_cotacachi()
        area_geo = aoi.area(1).divide(1e6).getInfo()
        srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
        est = srtm.reduceRegion(
            reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), sharedInputs=True),
            geometry=aoi, scale=250, maxPixels=1e9, bestEffort=True).getInfo()
        escenas = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
                   .filterDate(config.INICIO, config.FIN)
                   .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.FILTRO_ESCENA_NUBES or 100)).size().getInfo())
        lineas += [
            "",
            "Consulta a Earth Engine:",
            f"  Área geodésica del asset : {area_geo:,.1f} km2",
            f"  Altitud (SRTM)           : mínima {est.get('elevation_min')} m | media {est.get('elevation_mean', float('nan')):.0f} m | máxima {est.get('elevation_max')} m",
            f"  Escenas Sentinel-2 L2A entre {config.INICIO} y {config.FIN} (nubes de la tesela < {config.FILTRO_ESCENA_NUBES}%): {escenas}",
            "  (cuenta teselas, no fechas ni observaciones válidas)",
        ]

    texto = "\n".join(lineas)
    print("\n" + texto)
    (salida / "01_resumen_area.txt").write_text(texto, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    g4326.plot(ax=ax, facecolor="#d9ead3", edgecolor="darkgreen", linewidth=1.2)
    if config.RUTA_PARROQUIAS.exists():
        par = gpd.read_file(config.RUTA_PARROQUIAS).to_crs(4326)
        par.boundary.plot(ax=ax, color="darkgreen", linewidth=0.5, linestyle="--")
        for _, r in par.iterrows():
            pt = r.geometry.representative_point()
            ax.annotate(r["parroquia"], (pt.x, pt.y), fontsize=7, ha="center", color="#244")
    ax.plot(cen.x, cen.y, "r*", ms=12, label="centroide")
    ax.set_title(f"Cantón Cotacachi: {area_km2:,.0f} km²")
    ax.set_xlabel("longitud")
    ax.set_ylabel("latitud")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    import cartografia
    cartografia.marcar_mapa(ax, cen.y)
    cartografia.preparar(fig)
    fig.savefig(salida / "01_area_cotacachi.png", dpi=cartografia.DPI)
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
