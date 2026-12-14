"""PASO 0 - Convierte un inventario descargado (por ejemplo, NASA COOLR / Global Landslide Catalog) en datos/real/eventos.csv.

Reconoce automáticamente las columnas de fecha, latitud y longitud (event_date, latitude, longitude, fecha, lat, lon, x, y...),
deja solo los deslizamientos que caen dentro del cantón Cotacachi y escribe fecha, lon, lat (+ las columnas útiles que encuentre).

    python 00_preparar_eventos.py  ruta/al/archivo_descargado.csv
    python 00_preparar_eventos.py  archivo1.csv archivo2.csv      (une varias fuentes y quita duplicados)
"""
import sys

import geopandas as gpd
import pandas as pd

import config

NOMBRES = {
    "fecha": ["fecha", "event_date", "date", "fecha_evento", "event_time"],
    "lon": ["lon", "longitude", "longitud", "x", "long"],
    "lat": ["lat", "latitude", "latitud", "y"],
}
EXTRA = ["tipo", "landslide_category", "event_title", "location_description", "location_accuracy", "fuente", "event_import_source"]


def buscar(cols, opciones):
    bajos = {c.lower().strip(): c for c in cols}
    return next((bajos[o] for o in opciones if o in bajos), None)


def leer(ruta):
    d = pd.read_csv(ruta, sep=None, engine="python", encoding_errors="replace")
    c = {k: buscar(d.columns, v) for k, v in NOMBRES.items()}
    if not c["lon"] or not c["lat"]:
        raise ValueError(f"{ruta}: no encontré columnas de longitud/latitud. Columnas: {list(d.columns)}")
    out = pd.DataFrame({
        "fecha": pd.to_datetime(d[c["fecha"]], errors="coerce", format="mixed", dayfirst=False).dt.strftime("%Y-%m-%d") if c["fecha"] else pd.NA,
        "lon": pd.to_numeric(d[c["lon"]], errors="coerce"),
        "lat": pd.to_numeric(d[c["lat"]], errors="coerce"),
    })
    for e in EXTRA:
        col = buscar(d.columns, [e])
        if col:
            out[e] = d[col]
    out["archivo_origen"] = str(ruta)
    return out.dropna(subset=["lon", "lat"])


def main(rutas):
    ev = pd.concat([leer(r) for r in rutas], ignore_index=True)
    canton = gpd.read_file(config.RUTA_SHP).to_crs(4326)
    poly = canton.geometry.union_all() if hasattr(canton.geometry, "union_all") else canton.geometry.unary_union
    g = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["lon"], ev["lat"]), crs=4326)
    dentro = pd.DataFrame(g[g.within(poly)].drop(columns="geometry"))
    clave = dentro["fecha"].astype(str) + dentro["lon"].round(4).astype(str) + dentro["lat"].round(4).astype(str)
    dentro = dentro[~clave.duplicated()]
    sin_fecha = int(dentro["fecha"].isna().sum())
    dentro.sort_values("fecha").to_csv(config.RUTA_EVENTOS, index=False, encoding="utf-8")
    print(f"Leídos {len(ev)} registros; {len(dentro)} caen dentro del cantón Cotacachi -> {config.RUTA_EVENTOS}")
    if sin_fecha:
        print(f"Aviso: {sin_fecha} no tienen fecha (sirven para el mapa de calor, no para el modelo mensual).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        main(sys.argv[1:])
