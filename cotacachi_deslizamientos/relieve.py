"""Imágenes en relieve y acercamientos (paso 9). No reemplaza ningún mapa anterior: solo agrega imágenes nuevas.

* 09a_relieve_cotacachi.png      imagen satelital (Sentinel-2, época seca) con sombreado del relieve, el contorno del
                                 cantón, las parroquias, los deslizamientos, las celdas más empinadas y los recuadros
                                 numerados de los acercamientos.
* 09b_relieve_3d.png             vista en 3D del cantón (relieve SRTM exagerado, con la imagen satelital encima).
* 09c_acercamientos_pendiente.png  acercamientos a las celdas más empinadas (separadas entre sí).
* 09d_acercamientos_inventario.png acercamientos a los puntos del inventario (centro de cada parroquia con eventos).
* 09e_acercamientos_propios.png  acercamientos a coordenadas propias (config.ZOOM_PUNTOS), si las define.

Los acercamientos usan la imagen satelital de alta resolución de Esri (World Imagery) con el paquete `contextily`
(pip install contextily). Si no está instalado o no hay internet, usan Sentinel-2 a 10 m desde Earth Engine.
Lo descargado se guarda en datos/real/cache_relieve/, así que la segunda vez no hace falta internet.
"""
import io
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import cartografia
import config

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Parámetros (se pueden poner en config.py con el mismo nombre; si no están, se usan estos)
EXAGERACION = getattr(config, "RELIEVE_EXAGERACION", 2.0)          # exageración vertical del relieve
MESES_SECOS = getattr(config, "RELIEVE_MESES", (6, 9))             # meses del compuesto Sentinel-2 (junio a septiembre)
PENDIENTE_ALTA = getattr(config, "RELIEVE_PENDIENTE_ALTA", 30)     # grados: celdas que se marcan como muy empinadas
N_ACERCAMIENTOS = getattr(config, "ZOOM_N", 8)                     # número de acercamientos por grupo
ZOOM_RADIO_M = getattr(config, "ZOOM_RADIO_M", 1500)               # medio lado del acercamiento (m): 1500 = 3 x 3 km
ZOOM_NIVEL = getattr(config, "ZOOM_NIVEL", 16)                     # nivel de zoom de la imagen de Esri (15 a 17)
ZOOM_PUNTOS = getattr(config, "ZOOM_PUNTOS", [])                   # [("nombre", lon, lat), ...] para 09e
SEPARACION_KM = 4                                                   # distancia mínima entre acercamientos

CACHE = config.RAIZ / "datos" / "real" / "cache_relieve"


# ================================================================ apoyo
# Este módulo NO importa utils, mapas ni analisis: así corre en un Python que solo tenga
# earthengine-api, geopandas, matplotlib, requests y (opcional) contextily, sin scikit-learn.
def _carpeta_datos():
    return config.RAIZ / "datos" / "real"


def _paso_celda(est):
    lat0 = float(est["lat"].mean())
    return config.CELDA_M / (111320 * np.cos(np.radians(lat0))), config.CELDA_M / 110574


def _guardar(fig, nombre):
    carpeta = config.RAIZ / "resultados"
    carpeta.mkdir(exist_ok=True)
    cartografia.preparar(fig)                                   # idioma, norte, escala y sistema de coordenadas
    fig.savefig(carpeta / nombre, dpi=cartografia.DPI, bbox_inches="tight")
    print("   figura guardada:", f"resultados/{nombre}")
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


def _leer_eventos():
    if not config.RUTA_EVENTOS.exists():
        return None
    ev = pd.read_csv(config.RUTA_EVENTOS).dropna(subset=["lon", "lat"])
    return ev if len(ev) else None


def _canton():
    import geopandas as gpd
    c = gpd.read_file(config.RUTA_SHP).to_crs(4326)
    par = gpd.read_file(config.RUTA_PARROQUIAS).to_crs(4326) if config.RUTA_PARROQUIAS.exists() else None
    return c, par


def _limites(c, margen=0.01):
    x0, y0, x1, y1 = c.total_bounds
    return x0 - margen, y0 - margen, x1 + margen, y1 + margen


def _tamano(lims, ancho):
    x0, y0, x1, y1 = lims
    lat0 = (y0 + y1) / 2
    alto = int(round(ancho * (y1 - y0) / ((x1 - x0) * np.cos(np.radians(lat0)))))
    return ancho, max(alto, 10)


def _cache(nombre):
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / f"{nombre}.npy"


def _thumb_ee(img, lims, ancho, alto):
    """Descarga una miniatura PNG de Earth Engine (EPSG:4326) y la devuelve como arreglo RGB uint8."""
    import ee
    import requests
    from PIL import Image
    region = ee.Geometry.Rectangle(list(lims), None, False)
    url = img.getThumbURL({"region": region, "dimensions": f"{ancho}x{alto}", "format": "png", "crs": "EPSG:4326"})
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    return np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))


def _ee_iniciado():
    import ee_utils
    ee_utils.iniciar()


def _compuesto_rgb(aoi):
    """Mediana Sentinel-2 de la época seca, sin nubes (Cloud Score+), bandas B4, B3, B2."""
    import ee
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate(config.INICIO, config.FIN)
           .filter(ee.Filter.calendarRange(MESES_SECOS[0], MESES_SECOS[1], "month"))
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
           .linkCollection(csp, ["cs_cdf"])
           .map(lambda i: i.updateMask(i.select("cs_cdf").gte(config.UMBRAL_CLOUD_SCORE))))
    return col.select(["B4", "B3", "B2"]).median()


def _imagen_relieve(aoi):
    """Imagen satelital con sombreado del relieve (hillshade de SRTM, luz desde el noroeste)."""
    import ee
    dem = ee.Image("USGS/SRTMGL1_003")
    sombra = ee.Terrain.hillshade(dem.multiply(EXAGERACION), 315, 35).divide(255).multiply(0.75).add(0.35)
    rgb = _compuesto_rgb(aoi).visualize(bands=["B4", "B3", "B2"], min=0, max=2500, gamma=1.2)
    return rgb.multiply(sombra).min(255).visualize(min=0, max=255)


def _obtener_relieve(lims, ancho, nombre):
    """RGB con relieve del rectángulo `lims` (cache en datos/real/cache_relieve)."""
    f = _cache(nombre)
    if f.exists():
        return np.load(f)
    import ee
    import ee_utils
    _ee_iniciado()
    a, h = _tamano(lims, ancho)
    arr = _thumb_ee(_imagen_relieve(ee_utils.area_cotacachi()), lims, a, h)
    np.save(f, arr)
    return arr


def _obtener_dem(lims, ancho, nombre):
    """Elevación (m) del rectángulo `lims` como arreglo 2D (cache)."""
    f = _cache(nombre)
    if f.exists():
        return np.load(f)
    import ee
    _ee_iniciado()
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    region = ee.Geometry.Rectangle(list(lims), None, False)
    mm = dem.reduceRegion(ee.Reducer.minMax(), region, scale=90, bestEffort=True).getInfo()
    zmin, zmax = float(mm["elevation_min"]), float(mm["elevation_max"])
    a, h = _tamano(lims, ancho)
    gris = _thumb_ee(dem.visualize(min=zmin, max=zmax), lims, a, h)[..., 0].astype(float)
    z = zmin + gris / 255.0 * (zmax - zmin)
    np.save(f, z)
    return z


def _celdas_y_eventos():
    est = pd.read_csv(_carpeta_datos() / "estaticas_celdas.csv")
    return est, _leer_eventos()


def _elegir_separados(df, n, col_orden, km=SEPARACION_KM):
    """Toma las filas con mayor `col_orden` que estén al menos a `km` unas de otras."""
    lat0 = df["lat"].mean()
    elegidos = []
    for _, r in df.sort_values(col_orden, ascending=False).iterrows():
        ok = all(np.hypot((r.lon - e.lon) * 111.32 * np.cos(np.radians(lat0)), (r.lat - e.lat) * 110.574) >= km for e in elegidos)
        if ok:
            elegidos.append(r)
        if len(elegidos) >= n:
            break
    return pd.DataFrame(elegidos)


def objetivos_pendiente(n=None):
    est, _ = _celdas_y_eventos()
    t = _elegir_separados(est, n or N_ACERCAMIENTOS, "pendiente")
    return [{"nombre": f"Celda empinada {i + 1}", "lon": r.lon, "lat": r.lat,
             "detalle": f"pendiente media {r.pendiente:.0f}°, altitud {r.altitud:.0f} m"} for i, r in enumerate(t.itertuples())]


def objetivos_inventario(n=None):
    _, ev = _celdas_y_eventos()
    if ev is None or ev.empty:
        return []
    g = ev.assign(lo=ev["lon"].round(4), la=ev["lat"].round(4))
    nombre = "parroquia" if "parroquia" in g else None
    filas = []
    for (lo, la), d in g.groupby(["lo", "la"]):
        etiqueta = str(d[nombre].iloc[0]) if nombre else f"{lo:.3f}, {la:.3f}"
        if len(d) == 1 and "sector" in d:                                  # un solo evento: se nombra por su sector
            etiqueta = f"{etiqueta}: {str(d['sector'].iloc[0])[:38]}"
        filas.append({"nombre": etiqueta, "lon": lo, "lat": la, "n": len(d),
                      "detalle": f"{len(d)} evento(s) del inventario · ubicación aprox.: "
                                 + (str(d["precision_ubicacion"].iloc[0]) if "precision_ubicacion" in d else "centro de parroquia")})
    filas.sort(key=lambda r: -r["n"])
    return filas[: (n or N_ACERCAMIENTOS)]


# ================================================================ 09a: mapa en relieve
def mapa_relieve(ancho=1800):
    c, par = _canton()
    lims = _limites(c)
    rgb = _obtener_relieve(lims, ancho, f"relieve_canton_{ancho}")
    est, ev = _celdas_y_eventos()
    x0, y0, x1, y1 = lims
    lat0 = (y0 + y1) / 2
    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.imshow(rgb, extent=[x0, x1, y0, y1], interpolation="bilinear")
    if par is not None:
        par.boundary.plot(ax=ax, color="white", linewidth=0.7, linestyle="--", alpha=0.8)
        for _, r in par.iterrows():
            pt = r.geometry.representative_point()
            ax.annotate(r["parroquia"], (pt.x, pt.y), fontsize=8, ha="center", color="white", weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.35))
    c.boundary.plot(ax=ax, color="yellow", linewidth=1.6)
    dlon, dlat = _paso_celda(est)
    empinadas = est[est["pendiente"] >= PENDIENTE_ALTA]
    for lo, la in zip(empinadas["lon"], empinadas["lat"]):
        ax.add_patch(Rectangle((lo - dlon / 2, la - dlat / 2), dlon, dlat, fill=False, edgecolor="#ff4d4d", linewidth=0.6, alpha=0.9))
    if ev is not None and len(ev):
        ax.scatter(ev["lon"], ev["lat"], s=40, facecolor="black", edgecolor="white", linewidth=1, zorder=5,
                   label=f"deslizamientos del inventario ({len(ev)})")
    for i, o in enumerate(objetivos_pendiente()):
        rd = ZOOM_RADIO_M / (111320 * np.cos(np.radians(lat0)))
        ax.add_patch(Rectangle((o["lon"] - rd, o["lat"] - rd), 2 * rd, 2 * rd, fill=False, edgecolor="cyan", linewidth=1.4))
        ax.annotate(str(i + 1), (o["lon"] + rd, o["lat"] + rd), color="cyan", fontsize=11, weight="bold")
    ax.plot([], [], color="#ff4d4d", lw=1, label=f"celdas de 1 km con pendiente media ≥ {PENDIENTE_ALTA}° ({len(empinadas)})")
    ax.plot([], [], color="cyan", lw=1.4, label="acercamientos a celdas empinadas (09c)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.85)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.set_xlabel("longitud"); ax.set_ylabel("latitud")
    cartografia.marcar_mapa(ax, lat0)
    ax.set_title(f"Cotacachi en relieve: Sentinel-2 (meses {MESES_SECOS[0]}–{MESES_SECOS[1]}, sin nubes) con sombreado SRTM "
                 f"(exageración ×{EXAGERACION:g})", fontsize=12)
    _guardar(fig, "09a_relieve_cotacachi.png")


# ================================================================ 09b: vista 3D
def mapa_relieve_3d(ancho=360, elev=38, azim=-100):
    c, par = _canton()
    lims = _limites(c)
    z = _obtener_dem(lims, ancho, f"dem_canton_{ancho}")
    rgb = _obtener_relieve(lims, ancho, f"relieve_canton_{ancho}")
    h = min(z.shape[0], rgb.shape[0]); w = min(z.shape[1], rgb.shape[1])
    z, rgb = z[:h, :w], rgb[:h, :w]
    x0, y0, x1, y1 = lims
    lat0 = (y0 + y1) / 2
    kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.574
    lon = np.linspace(x0, x1, w); lat = np.linspace(y1, y0, h)            # fila 0 = norte
    X, Y = np.meshgrid((lon - x0) * kx, (lat - y0) * ky)
    Zk = z / 1000.0
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.plot_surface(X, Y, Zk, facecolors=rgb / 255.0, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)

    def zen(lo, la):
        i = np.clip(np.round((y1 - np.asarray(la)) / (y1 - y0) * (h - 1)).astype(int), 0, h - 1)
        j = np.clip(np.round((np.asarray(lo) - x0) / (x1 - x0) * (w - 1)).astype(int), 0, w - 1)
        return Zk[i, j]

    geom = c.geometry.iloc[0]
    partes = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for pgn in partes:
        xs, ys = np.asarray(pgn.exterior.xy)
        ax.plot((xs - x0) * kx, (ys - y0) * ky, zen(xs, ys) + 0.05, color="yellow", linewidth=1.2, zorder=5)
    _, ev = _celdas_y_eventos()
    if ev is not None and len(ev):
        ax.scatter((ev["lon"] - x0) * kx, (ev["lat"] - y0) * ky, zen(ev["lon"], ev["lat"]) + 0.12, s=30, c="black",
                   edgecolors="white", depthshade=False, zorder=6, label=f"deslizamientos ({len(ev)})")
        ax.legend(loc="upper left", fontsize=9)
    rango = (Zk.max() - Zk.min()) * EXAGERACION
    try:
        ax.set_box_aspect((X.max(), Y.max(), rango), zoom=1.2)
    except TypeError:                                                      # matplotlib antiguo, sin zoom
        ax.set_box_aspect((X.max(), Y.max(), rango))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(f"Cotacachi en 3D: relieve SRTM (exageración vertical ×{EXAGERACION:g}) con la imagen Sentinel-2 encima. "
                 f"Altitud de {z.min():.0f} a {z.max():.0f} m", fontsize=12)
    _guardar(fig, "09b_relieve_3d.png")


# ================================================================ 09c-e: acercamientos
def _acercamiento_esri(ax, o):
    """Dibuja el acercamiento con la imagen de alta resolución de Esri (contextily). Devuelve False si no se pudo."""
    try:
        import contextily as cx
        from pyproj import Transformer
    except Exception:                                                      # noqa: BLE001
        return False
    f = _cache(f"esri_{o['lon']:.4f}_{o['lat']:.4f}_{ZOOM_RADIO_M}_{ZOOM_NIVEL}")
    t = Transformer.from_crs(4326, 3857, always_xy=True)
    cx_, cy_ = t.transform(o["lon"], o["lat"])
    r = ZOOM_RADIO_M / np.cos(np.radians(o["lat"]))                         # metros de Mercator equivalentes
    ext = [cx_ - r, cx_ + r, cy_ - r, cy_ + r]
    try:
        if f.exists():
            img = np.load(f)
        else:
            img, e2 = cx.bounds2img(ext[0], ext[2], ext[1], ext[3], zoom=ZOOM_NIVEL, source=cx.providers.Esri.WorldImagery, ll=False)
            img = img[..., :3]
            # recorta exactamente al recuadro pedido
            hh, ww = img.shape[:2]
            xa, xb, ya, yb = e2[0], e2[1], e2[2], e2[3]
            j0 = int((ext[0] - xa) / (xb - xa) * ww); j1 = int((ext[1] - xa) / (xb - xa) * ww)
            i0 = int((yb - ext[3]) / (yb - ya) * hh); i1 = int((yb - ext[2]) / (yb - ya) * hh)
            img = img[max(i0, 0):i1, max(j0, 0):j1]
            np.save(f, img)
    except Exception as e:                                                 # noqa: BLE001
        print(f"   (Esri no disponible para {o['nombre']}: {type(e).__name__}; se usa Sentinel-2)")
        return False
    ax.imshow(img, extent=ext, interpolation="bilinear")
    _dibujar_celda(ax, o, crs3857=t)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    cartografia.marcar_mapa(ax, mercator_lat=o["lat"], mostrar_crs=False)
    ax.text(0.99, 0.01, "Imagen: Esri, Maxar, Earthstar Geographics", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, color="white", bbox=dict(fc="black", ec="none", alpha=0.4, pad=1))
    return True


def _acercamiento_s2(ax, o):
    """Respaldo: Sentinel-2 a 10 m con sombreado del relieve, desde Earth Engine."""
    rd_lon = ZOOM_RADIO_M / (111320 * np.cos(np.radians(o["lat"])))
    rd_lat = ZOOM_RADIO_M / 110574
    lims = (o["lon"] - rd_lon, o["lat"] - rd_lat, o["lon"] + rd_lon, o["lat"] + rd_lat)
    ancho = int(2 * ZOOM_RADIO_M / 10)                                      # 10 m por píxel
    try:
        img = _obtener_relieve(lims, ancho, f"s2_{o['lon']:.4f}_{o['lat']:.4f}_{ZOOM_RADIO_M}")
    except Exception as e:                                                 # noqa: BLE001
        ax.text(0.5, 0.5, f"Sin imagen\n({type(e).__name__})", ha="center", va="center", transform=ax.transAxes)
        return
    ax.imshow(img, extent=[lims[0], lims[2], lims[1], lims[3]], interpolation="bilinear")
    _dibujar_celda(ax, o, crs3857=None)
    ax.set_xlim(lims[0], lims[2]); ax.set_ylim(lims[1], lims[3])
    ax.set_aspect(1 / np.cos(np.radians(o["lat"])))
    cartografia.marcar_mapa(ax, o["lat"], mostrar_crs=False)
    ax.text(0.99, 0.01, "Sentinel-2 (10 m) + relieve SRTM", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, color="white", bbox=dict(fc="black", ec="none", alpha=0.4, pad=1))


def _dibujar_celda(ax, o, crs3857=None):
    """Marca la celda de 1 km (cuadro) y el punto central."""
    import geopandas as gpd
    from shapely.geometry import Point
    p = gpd.GeoSeries([Point(o["lon"], o["lat"])], crs=4326).to_crs(config.EPSG_CELDA)
    caja = p.buffer(config.CELDA_M / 2, cap_style=3)
    destino = 3857 if crs3857 is not None else 4326
    caja.to_crs(destino).boundary.plot(ax=ax, color="cyan", linewidth=1.3)
    q = p.to_crs(destino).iloc[0]
    ax.scatter([q.x], [q.y], s=60, marker="+", color="cyan", linewidths=1.8, zorder=6)


def acercamientos(objetivos, nombre_archivo, titulo):
    if not objetivos:
        print(f"   (sin objetivos para {nombre_archivo})")
        return
    n = len(objetivos)
    ncol = min(4, n); nfil = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nfil, ncol, figsize=(4.6 * ncol, 5.3 * nfil), squeeze=False)
    fuente = set()
    for i, (ax, o) in enumerate(zip(axs.ravel(), objetivos)):
        if _acercamiento_esri(ax, o):
            fuente.add("Esri World Imagery")
        else:
            _acercamiento_s2(ax, o)
            fuente.add("Sentinel-2")
        ax.set_title(f"{i + 1}. {o['nombre']}\n{o['detalle']}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    lado = 2 * ZOOM_RADIO_M / 1000
    fig.suptitle(f"{titulo} · recuadros de {lado:g} × {lado:g} km; cuadro celeste = celda de {config.CELDA_M / 1000:g} km "
                 f"({', '.join(sorted(fuente))})", fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.88 if nfil > 1 else 0.8, wspace=0.05, hspace=0.32)
    src = "WGS 84 / Pseudo-Mercator (EPSG:3857)" if "Esri World Imagery" in fuente else cartografia.SRC_GEOGRAFICO
    fig.text(0.01, 0.005, src, fontsize=8, ha="left", va="bottom")
    _guardar(fig, nombre_archivo)


def todos():
    """Genera las imágenes 09a a 09e. Cada una se intenta por separado: si una falla, siguen las demás."""
    pasos = [("09a relieve", mapa_relieve), ("09b relieve 3D", mapa_relieve_3d),
             ("09c acercamientos a celdas empinadas",
              lambda: acercamientos(objetivos_pendiente(), "09c_acercamientos_pendiente.png", "Acercamientos a las celdas más empinadas")),
             ("09d acercamientos al inventario",
              lambda: acercamientos(objetivos_inventario(), "09d_acercamientos_inventario.png",
                                    "Acercamientos a los puntos del inventario (centro de parroquia, no el punto exacto)"))]
    if ZOOM_PUNTOS:
        obj = [{"nombre": n, "lon": lo, "lat": la, "detalle": f"{la:.4f}, {lo:.4f}"} for n, lo, la in ZOOM_PUNTOS]
        pasos.append(("09e acercamientos propios", lambda: acercamientos(obj, "09e_acercamientos_propios.png", "Acercamientos a puntos elegidos")))
    for nombre, f in pasos:
        try:
            f()
        except Exception as e:                                             # noqa: BLE001
            print(f"   No se pudo hacer {nombre}: {type(e).__name__}: {e}")
