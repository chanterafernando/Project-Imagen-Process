"""Mapas del cantón Cotacachi.

* mapa_calor_deslizamientos(): el polígono del cantón coloreado de amarillo a rojo según dónde han ocurrido más
  deslizamientos (solo necesita datos/real/eventos.csv; no necesita Earth Engine).
* mapa_indices(), mapa_riesgo(), mapa_riesgo_acumulado(), mapa_evento(): mapas por celda de los índices y del
  riesgo del modelo (necesitan el panel exportado en el paso 2).

Colores: amarillo = poco, rojo = mucho. Los círculos negros son deslizamientos del inventario y los cuadros
negros son las celdas en alerta (el 10 % con mayor puntaje). Siempre se dibuja el contorno del cantón
(config.RUTA_SHP); con `fondo=True` y el paquete `contextily` se agrega una imagen satelital.
"""
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import analisis
import cartografia
import config
import utils

warnings.filterwarnings("ignore", category=RuntimeWarning)
CMAP = matplotlib.colormaps["YlOrRd"].copy()
CMAP.set_bad("#d0d0d0")      # celdas sin dato (nubes): gris
# Sentido en que el índice indica "más cambio": se invierte el NDVI y el NDMI porque su CAÍDA es la señal
SIGNO_PERDIDA = {"NDVI": -1, "NDMI": -1, "BSI": +1, "MSAVI": -1, "GVMI": -1}
ETIQUETA = {"NDVI": "Pérdida de vegetación (NDVI)", "NDMI": "Pérdida de humedad de la vegetación (NDMI)",
            "BSI": "Suelo expuesto (BSI)", "MSAVI": "Pérdida de vegetación (MSAVI)", "GVMI": "Pérdida de humedad (GVMI)"}


# ================================================================ base: dibujar valores por celda
def _geometria(est):
    lat0 = float(est["lat"].mean())
    dlon = config.CELDA_M / (111320 * np.cos(np.radians(lat0)))
    dlat = config.CELDA_M / 110574
    return dlon, dlat


def _rejilla(est, valores):
    """Pasa una serie indexada por celda_id a una matriz 2D (NaN donde no hay celda) y su extensión geográfica."""
    dlon, dlat = _geometria(est)
    try:                                   # la malla de Earth Engine está en UTM: se indexa en metros para no perder filas
        import geopandas as gpd
        p = gpd.GeoSeries(gpd.points_from_xy(est["lon"], est["lat"]), crs=4326).to_crs(config.EPSG_CELDA)
        ix = np.round((p.x - p.x.min()) / config.CELDA_M).astype(int).to_numpy()
        iy = np.round((p.y - p.y.min()) / config.CELDA_M).astype(int).to_numpy()
    except Exception:                                                      # noqa: BLE001
        ix = np.round((est["lon"] - est["lon"].min()) / dlon).astype(int).to_numpy()
        iy = np.round((est["lat"] - est["lat"].min()) / dlat).astype(int).to_numpy()
    m = np.full((iy.max() + 1, ix.max() + 1), np.nan)
    m[iy, ix] = est["celda_id"].map(valores).to_numpy(dtype=float)
    ext = [est["lon"].min() - dlon / 2, est["lon"].min() + (ix.max() + 0.5) * dlon,
           est["lat"].min() - dlat / 2, est["lat"].min() + (iy.max() + 0.5) * dlat]
    return m, ext


def _contorno(ax):
    """Dibuja el contorno del cantón Cotacachi sin cambiar el encuadre del mapa."""
    if config.RUTA_SHP.exists():
        try:
            import geopandas as gpd
            lim = ax.get_xlim(), ax.get_ylim()
            gpd.read_file(config.RUTA_SHP).to_crs(4326).boundary.plot(ax=ax, color="#333333", linewidth=1.2)
            ax.set_xlim(*lim[0])
            ax.set_ylim(*lim[1])
        except Exception:                                                  # noqa: BLE001
            pass


def _fondo(ax, ext):
    try:
        import contextily as cx
        cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.Esri.WorldImagery, attribution_size=6)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        return 0.65
    except Exception as e:                                                 # noqa: BLE001
        print("   (sin imagen de fondo:", type(e).__name__ + "; instale 'contextily' y use internet)")
        return 1.0


def dibujar(ax, est, valores, titulo, vmin=None, vmax=None, eventos=None, alerta=None, etiqueta_barra="", fondo=False):
    """Dibuja un mapa de celdas coloreadas. `eventos` es un DataFrame con lon y lat; `alerta` es una lista de celda_id."""
    m, ext = _rejilla(est, valores)
    alpha = _fondo(ax, ext) if fondo else 1.0
    im = ax.imshow(m, origin="lower", extent=ext, cmap=CMAP, vmin=vmin, vmax=vmax, alpha=alpha, interpolation="nearest", aspect="auto")
    _contorno(ax)
    dlon, dlat = _geometria(est)
    if alerta is not None and len(alerta):
        e = est.set_index("celda_id").loc[list(alerta)]
        for lo, la in zip(e["lon"], e["lat"]):
            ax.add_patch(Rectangle((lo - dlon / 2, la - dlat / 2), dlon, dlat, fill=False, edgecolor="black", linewidth=1.3))
    if eventos is not None and len(eventos):
        ax.scatter(eventos["lon"], eventos["lat"], s=55, facecolor="black", edgecolor="white", linewidth=1.2, zorder=5, label=f"deslizamientos ({len(eventos)})")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)          # arriba a la derecha va el norte
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("longitud")
    ax.set_ylabel("latitud")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(etiqueta_barra, fontsize=8)
    ax.set_aspect(1 / np.cos(np.radians(est["lat"].mean())))
    cartografia.marcar_mapa(ax, float(est["lat"].mean()))
    return im


# ================================================================ mapa de calor de deslizamientos en el polígono
def leer_eventos():
    """Lee datos/real/eventos.csv (columnas fecha, lon, lat) y devuelve un GeoDataFrame."""
    import geopandas as gpd
    if not config.RUTA_EVENTOS.exists():
        raise FileNotFoundError(f"Falta {config.RUTA_EVENTOS}: una fila por deslizamiento con las columnas fecha, lon, lat.")
    ev = pd.read_csv(config.RUTA_EVENTOS)
    faltan = {"lon", "lat"} - set(ev.columns)
    if faltan:
        raise ValueError(f"A eventos.csv le faltan las columnas {sorted(faltan)}.")
    ev = ev.dropna(subset=["lon", "lat"])
    if ev.empty:
        raise ValueError(f"{config.RUTA_EVENTOS.name} está vacío: agregue una fila por deslizamiento (fecha, lon, lat).")
    if "fecha" in ev:
        ev["fecha"] = pd.to_datetime(ev["fecha"], errors="coerce")
    return gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["lon"], ev["lat"]), crs=4326)


def mapa_calor_deslizamientos(radio_km=None, resolucion_m=None, fondo=False, nombre="01b_mapa_calor_deslizamientos.png"):
    """Polígono del cantón Cotacachi coloreado según la densidad de deslizamientos (rojo = donde han ocurrido más).

    La densidad se calcula con un núcleo gaussiano de `radio_km` (deslizamientos por km²) y se recorta al polígono.
    También guarda el conteo por parroquia en resultados/01b_deslizamientos_por_parroquia.csv.
    """
    import geopandas as gpd
    import shapely
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.spatial import cKDTree

    radio_km = radio_km or config.CALOR_RADIO_KM
    res = resolucion_m or config.CALOR_RESOLUCION_M
    canton = gpd.read_file(config.RUTA_SHP).to_crs(4326)
    poly = canton.geometry.union_all() if hasattr(canton.geometry, "union_all") else canton.geometry.unary_union
    par = gpd.read_file(config.RUTA_PARROQUIAS).to_crs(4326) if config.RUTA_PARROQUIAS.exists() else None
    ev = leer_eventos()
    dentro = ev[ev.within(poly)].copy()
    if len(ev) - len(dentro):
        print(f"   {len(ev) - len(dentro)} de {len(ev)} deslizamientos caen fuera del cantón y no se usan.")
    if dentro.empty:
        raise ValueError("Ningún deslizamiento de eventos.csv cae dentro del cantón Cotacachi (revise lon/lat).")

    # --- malla regular en lon/lat; las distancias se miden en metros (UTM 17N)
    minx, miny, maxx, maxy = poly.bounds
    lat0 = (miny + maxy) / 2
    dx, dy = res / (111320 * np.cos(np.radians(lat0))), res / 110574
    xs, ys = np.arange(minx, maxx + dx, dx), np.arange(miny, maxy + dy, dy)
    gx, gy = np.meshgrid(xs, ys)
    dentro_poly = shapely.contains_xy(poly, gx, gy)
    utm = gpd.GeoSeries(gpd.points_from_xy(gx[dentro_poly], gy[dentro_poly]), crs=4326).to_crs(config.EPSG_CELDA)
    pts = np.c_[utm.x, utm.y]
    ev_utm = dentro.to_crs(config.EPSG_CELDA)
    sig = radio_km * 1000
    arbol = cKDTree(np.c_[ev_utm.geometry.x, ev_utm.geometry.y])
    dens = np.zeros(len(pts))
    for i, vecinos in enumerate(arbol.query_ball_point(pts, r=4 * sig)):
        if vecinos:
            d2 = ((arbol.data[vecinos] - pts[i]) ** 2).sum(axis=1)
            dens[i] = np.exp(-d2 / (2 * sig ** 2)).sum()
    dens = dens / (2 * np.pi * (sig / 1000) ** 2)                     # deslizamientos por km²
    m = np.full(gx.shape, np.nan)
    m[dentro_poly] = dens
    vmax = float(np.nanpercentile(dens[dens > 0], 99.5)) if (dens > 0).any() else 1.0
    m_vis = np.where(m < 0.03 * vmax, np.nan, m)                       # casi cero: se ve el fondo del polígono

    # --- conteo por parroquia
    tabla = None
    if par is not None:
        capa = par[["parroquia", "geometry"]].rename(columns={"parroquia": "_parroquia_mapa"})
        j = gpd.sjoin(dentro[["geometry"]], capa, how="left", predicate="within")
        cuenta = j["_parroquia_mapa"].value_counts()
        par_utm = par.to_crs(config.EPSG_CELDA)
        tabla = pd.DataFrame({"parroquia": par["parroquia"], "area_km2": (par_utm.area / 1e6).round(1).to_numpy()})
        tabla["deslizamientos"] = tabla["parroquia"].map(cuenta).fillna(0).astype(int)
        tabla["por_100_km2"] = (100 * tabla["deslizamientos"] / tabla["area_km2"]).round(2)
        tabla = tabla.sort_values("deslizamientos", ascending=False).reset_index(drop=True)
        analisis.guardar_tabla(tabla, "01b_deslizamientos_por_parroquia.csv")

    # --- figura
    cmap = LinearSegmentedColormap.from_list("calor", ["#fff7a8", "#fed24c", "#fd8d3c", "#e31a1c", "#99000d"])
    cmap.set_bad((0, 0, 0, 0))
    con_barras = tabla is not None
    fig = plt.figure(figsize=(14 if con_barras else 10, 8))
    ax = fig.add_axes([0.04, 0.08, 0.62, 0.82] if con_barras else [0.06, 0.08, 0.86, 0.82])
    ext = [xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2]
    if fondo:
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        _fondo(ax, ext)
    else:
        canton.plot(ax=ax, facecolor="#eef3e8", edgecolor="none")
    im = ax.imshow(m_vis, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=vmax, interpolation="bilinear",
                   alpha=0.85 if fondo else 1.0, zorder=2)
    if par is not None:
        par.boundary.plot(ax=ax, color="#555555", linewidth=0.6, linestyle="--", zorder=3)
        for _, r in par.iterrows():
            pt = r.geometry.representative_point()
            n = int(tabla.set_index("parroquia").loc[r["parroquia"], "deslizamientos"])
            ax.annotate(f"{r['parroquia']}\n({n})", (pt.x, pt.y), fontsize=7.5, ha="center", va="center", zorder=6,
                        color="#1d1d1d", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6))
    canton.boundary.plot(ax=ax, color="#222222", linewidth=1.6, zorder=4)
    ax.scatter(dentro.geometry.x, dentro.geometry.y, s=9, c="black", edgecolor="white", linewidth=0.4, zorder=5,
               label=f"deslizamiento del inventario ({len(dentro)})")
    ax.set_xlim(minx - 0.01, maxx + 0.01)
    ax.set_ylim(miny - 0.01, maxy + 0.01)
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.set_xlabel("longitud")
    ax.set_ylabel("latitud")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8, framealpha=0.9)
    cartografia.marcar_mapa(ax, lat0)                       # norte, escala y sistema de coordenadas al guardar
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.55, pad=0.09, aspect=35)
    cb.set_label(f"densidad de deslizamientos por km² (suavizado de {radio_km:g} km) · amarillo = pocos, rojo = muchos", fontsize=8)
    periodo = ""
    if "fecha" in dentro and dentro["fecha"].notna().any():
        periodo = f", {dentro['fecha'].min():%Y-%m} a {dentro['fecha'].max():%Y-%m}"
    ax.set_title(f"Cantón Cotacachi: dónde han ocurrido más deslizamientos ({len(dentro)} eventos{periodo})", fontsize=12)
    if con_barras:
        ab = fig.add_axes([0.78, 0.12, 0.2, 0.74])
        t = tabla.iloc[::-1]
        colores = cmap(np.clip(t["deslizamientos"] / max(t["deslizamientos"].max(), 1), 0.05, 1))
        ab.barh(t["parroquia"], t["deslizamientos"], color=colores, edgecolor="#555555", linewidth=0.5)
        for yv, (n, r) in enumerate(zip(t["deslizamientos"], t["por_100_km2"])):
            ab.text(n, yv, f" {n}  ({r:g}/100 km²)", va="center", fontsize=7.5)
        ab.set_xlim(0, max(t["deslizamientos"].max(), 1) * 1.6)
        ab.set_title("Deslizamientos por parroquia", fontsize=10)
        ab.tick_params(labelsize=8)
        ab.spines[["top", "right"]].set_visible(False)
    utils.guardar_figura(fig, nombre)
    return tabla


# ================================================================ datos de apoyo
def _mes_por_defecto(df, h):
    """Mes con más deslizamientos en el mes siguiente dentro del periodo de prueba."""
    tr, te = utils.particion_temporal(df, h)
    d = df.loc[te].groupby("fecha")[f"y_h{h}"].sum()
    return d.idxmax()


def _normalizar_mes(df, h, mes):
    if mes is None:
        return _mes_por_defecto(df, h)
    mes = pd.Timestamp(mes[:7] + "-01") if isinstance(mes, str) else pd.Timestamp(mes)
    if mes not in set(df["fecha"]):
        raise ValueError(f"El mes {mes:%Y-%m} no está en los datos ({df['fecha'].min():%Y-%m} a {df['fecha'].max():%Y-%m}).")
    return mes


def _puntajes():
    """Entrena una vez el Random Forest (periodo de entrenamiento) y puntúa todas las filas del periodo de prueba."""
    if "puntajes" not in analisis._CACHE:
        df, ev, h, tr, te, y, me = analisis._datos_horizonte()
        feats = utils.variables_propuesta()
        rf = utils.entrenar_rf(df.loc[tr, feats], y[tr], 0)
        sc = np.full(len(df), np.nan)
        sc[te] = rf.predict_proba(df.loc[te, feats])[:, 1]
        analisis._CACHE["puntajes"] = sc
    return analisis._CACHE["puntajes"]


# ================================================================ mapas
def mapa_indices(mes=None, fondo=False):
    """Cuatro mapas de un mes: pérdida de vegetación, pérdida de humedad, suelo expuesto y pendiente (anomalías z)."""
    df, est, ev = analisis.preparar()
    h = config.HORIZONTE_MESES
    mes = _normalizar_mes(df, h, mes)
    d = df[df["fecha"] == mes].set_index("celda_id")
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    for a, k in zip(ax.ravel()[:3], ("NDVI", "NDMI", "BSI")):
        v = SIGNO_PERDIDA[k] * d[f"{k}_anomalia"]
        dibujar(a, est, v, f"{ETIQUETA[k]}: anomalía de {mes:%Y-%m}\n(rojo = más cambio respecto a lo normal del mes; gris = sin dato por nubes)",
                vmin=0, vmax=3, etiqueta_barra="anomalía z (0 a 3)", fondo=fondo)
    dibujar(ax[1, 1], est, d["pendiente"], "Pendiente del terreno (grados)", etiqueta_barra="grados", fondo=fondo)
    fig.suptitle(f"¿Dónde se ven más los índices? Mes {mes:%Y-%m}", fontsize=13)
    fig.tight_layout()
    utils.guardar_figura(fig, "08a_mapa_indices.png")


def mapa_riesgo(mes=None, fondo=False):
    """Riesgo que da el modelo para el mes siguiente, con las celdas en alerta y los deslizamientos que ocurrieron."""
    df, est, ev = analisis.preparar()
    h = config.HORIZONTE_MESES
    mes = _normalizar_mes(df, h, mes)
    sc = _puntajes()
    f = df["fecha"] == mes
    s = pd.Series(sc[f.to_numpy()], index=df.loc[f, "celda_id"])
    if s.isna().all():
        raise ValueError("Ese mes está en el periodo de entrenamiento. Elija un mes del periodo de prueba "
                         f"(desde {pd.Timestamp(str(config.ANIO_FIN_ENTRENAMIENTO + 1) + '-01-01'):%Y-%m}).")
    pct = s.rank(pct=True) * 100
    k = int(np.ceil(config.K_ALERTA_PCT / 100 * len(s)))
    alerta = s.index[np.argsort(utils.rango_desempatado(np.zeros(len(s)), s.to_numpy()))][:k]   # empates al azar
    sig = mes + pd.offsets.MonthBegin(h)
    ev_m = ev[ev["mes"] == sig]
    aciertos = int(ev_m["celda_id"].isin(alerta).sum())
    fig, a = plt.subplots(figsize=(8.5, 7.5))
    dibujar(a, est, pct, f"Riesgo del modelo para {sig:%Y-%m} (calculado con los datos hasta {mes:%Y-%m})\n"
                         f"Cuadros negros: el {config.K_ALERTA_PCT} % de celdas con más riesgo. Deslizamientos en alerta: {aciertos} de {len(ev_m)}",
            vmin=0, vmax=100, eventos=ev_m, alerta=alerta, etiqueta_barra="percentil del puntaje (100 = mayor riesgo)", fondo=fondo)
    fig.tight_layout()
    utils.guardar_figura(fig, "08b_mapa_riesgo_mes.png")


def mapa_riesgo_acumulado(fondo=False):
    """Riesgo promedio del periodo de prueba con todos los deslizamientos de ese periodo: ¿caen en las zonas rojas?"""
    df, est, ev = analisis.preparar()
    h = config.HORIZONTE_MESES
    sc = _puntajes()
    d = df.assign(sc=sc).dropna(subset=["sc"])
    prom = d.groupby("celda_id")["sc"].mean()
    tr, te = utils.particion_temporal(df, h)
    meses_te = set(utils.mes_etiqueta(df, h)[te])
    ev_te = ev[ev["mes"].isin(meses_te)]
    k = int(np.ceil(config.K_ALERTA_PCT / 100 * len(prom)))
    zona = set(prom.index[np.argsort(utils.rango_desempatado(np.zeros(len(prom)), prom.to_numpy()))][:k])   # empates al azar
    en_zona = int(ev_te["celda_id"].isin(zona).sum())
    fig, a = plt.subplots(figsize=(8.5, 7.5))
    dibujar(a, est, prom, f"Riesgo promedio del periodo de prueba y deslizamientos ocurridos\n"
                          f"{en_zona} de {len(ev_te)} caen en el {config.K_ALERTA_PCT} % de celdas con mayor riesgo promedio",
            vmin=0, vmax=float(prom.quantile(0.99)), eventos=ev_te, etiqueta_barra="probabilidad media del modelo", fondo=fondo)
    fig.tight_layout()
    utils.guardar_figura(fig, "08c_mapa_riesgo_acumulado.png")


def mapa_riesgo_meses(meses=None, n=4, fondo=False):
    """Evolución temporal del índice dinámico: el riesgo del modelo (percentil dentro del mes) en varios meses de prueba.

    `meses` = lista de meses de datos ("2025-01", ...); el riesgo es para el mes siguiente. None = `n` meses repartidos
    en el periodo de prueba, incluidos los que tienen deslizamientos.
    """
    df, est, ev = analisis.preparar()
    h = config.HORIZONTE_MESES
    sc = _puntajes()
    d = df.assign(sc=sc).dropna(subset=["sc"])
    disponibles = sorted(d["fecha"].unique())
    if meses is None:
        con_ev = [m for m in disponibles if (ev["mes"] == m + pd.offsets.MonthBegin(h)).any()]
        resto = [m for m in disponibles if m not in con_ev]
        paso = max(1, len(resto) // max(1, n - len(con_ev[:n])))
        meses = sorted((con_ev[:n] + resto[::paso])[:n])
    else:
        meses = [_normalizar_mes(df, h, m) for m in meses]
    fig, axs = plt.subplots(1, len(meses), figsize=(4.6 * len(meses), 4.6), squeeze=False)
    for a, mes in zip(axs.ravel(), meses):
        s = d.loc[d["fecha"] == mes].set_index("celda_id")["sc"]
        pct = s.rank(pct=True) * 100
        sig = mes + pd.offsets.MonthBegin(h)
        dibujar(a, est, pct, f"Riesgo para {sig:%Y-%m}", vmin=0, vmax=100, eventos=ev[ev["mes"] == sig],
                etiqueta_barra="percentil del puntaje (100 = mayor riesgo)", fondo=fondo)
        a.set_xlabel(""); a.set_ylabel("")
    fig.suptitle("Índice dinámico mes a mes (percentil del riesgo del modelo); puntos = deslizamientos de ese mes", fontsize=12)
    fig.tight_layout()
    utils.guardar_figura(fig, "08g_indice_dinamico_meses.png")


def tabla_clases_indice(cortes=(0, 50, 75, 90, 100)):
    """Estadísticas por clase del índice dinámico en el periodo de prueba (percentil del riesgo dentro de cada mes).

    Para cada clase: % de celdas-mes, deslizamientos que cayeron en ella y deslizamientos por 1000 celdas-mes.
    Guarda resultados/08h_clases_indice.csv.
    """
    df, est, ev = analisis.preparar()
    h = config.HORIZONTE_MESES
    sc = _puntajes()
    d = df[["fecha", "celda_id"]].assign(sc=sc).dropna(subset=["sc"])
    rng = np.random.default_rng(0)
    d["dii"] = d.groupby("fecha")["sc"].transform(lambda s: 100 * (s + rng.uniform(0, 1e-9, len(s))).rank(pct=True))
    d["mes_etiqueta"] = d["fecha"] + pd.offsets.MonthBegin(h)
    clave = set(zip(ev["mes"], ev["celda_id"]))
    d["evento"] = [(m, c) in clave for m, c in zip(d["mes_etiqueta"], d["celda_id"])]
    nombres = ["Very low", "Low", "Moderate", "High"] if cartografia.IDIOMA == "en" else ["Muy bajo", "Bajo", "Moderado", "Alto"]
    d["clase"] = pd.cut(d["dii"], list(cortes), labels=nombres[:len(cortes) - 1], include_lowest=True)
    t = d.groupby("clase", observed=False).agg(celdas_mes=("dii", "size"), deslizamientos=("evento", "sum"))
    t["porcentaje"] = (100 * t["celdas_mes"] / t["celdas_mes"].sum()).round(1)
    t["por_1000_celdas_mes"] = (1000 * t["deslizamientos"] / t["celdas_mes"]).round(3)
    t.insert(0, "rango_percentil", [f"{a}-{b}" for a, b in zip(cortes[:-1], cortes[1:])])
    t = t.reset_index()
    analisis.guardar_tabla(t, "08h_clases_indice.csv")
    return t


def mapa_evento(evento=None, fondo=False, radio_celdas=5):
    """Pérdida de vegetación en los meses −3, −2, −1, 0 y +1 alrededor de un deslizamiento (¿se ve la señal antes?).

    Sin indicar `evento` se elige el deslizamiento de la celda con más meses con dato óptico. Se acerca la vista a
    `radio_celdas` celdas alrededor para que se vea el entorno.
    """
    df, est, ev = analisis.preparar()
    z = df.pivot(index="fecha", columns="celda_id", values="NDVI_anomalia")
    rez = [-3, -2, -1, 0, 1]

    def completos(e_):
        n = sum(1 for r in rez if (e_["mes"] + pd.DateOffset(months=r)) in z.index
                and pd.notna(z.loc[e_["mes"] + pd.DateOffset(months=r), e_["celda_id"]]))
        perdida = np.nanmax([-z.loc[m_, e_["celda_id"]] for m_ in (e_["mes"], e_["mes"] + pd.DateOffset(months=1)) if m_ in z.index] or [0])
        return (n, perdida)

    if evento is None:
        cand = ev[ev["mes"] >= ev["mes"].min() + pd.DateOffset(months=4)]
        e = max((r for _, r in cand.iterrows()), key=completos)
    else:
        e = ev[ev["evento_id"] == evento].iloc[0]
    dlon, dlat = _geometria(est)
    ce = est.set_index("celda_id").loc[e["celda_id"]]
    sub = est[(abs(est["lon"] - ce["lon"]) <= radio_celdas * dlon) & (abs(est["lat"] - ce["lat"]) <= radio_celdas * dlat)]
    punto = pd.DataFrame({"lon": [ce["lon"]], "lat": [ce["lat"]]})
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.8))
    for a, r in zip(ax, rez):
        m = e["mes"] + pd.DateOffset(months=r)
        v = -z.loc[m] if m in z.index else pd.Series(np.nan, index=z.columns)
        dibujar(a, sub, v, f"{'Mes del deslizamiento' if r == 0 else f'{r:+d} meses'} ({m:%Y-%m})", vmin=0, vmax=3,
                eventos=punto if r >= 0 else None, etiqueta_barra="pérdida NDVI (z)", fondo=fondo)
        if r < 0:
            a.scatter(punto["lon"], punto["lat"], s=70, facecolor="none", edgecolor="black", linewidth=1.8, zorder=5)
    fig.suptitle(f"Pérdida de vegetación alrededor del deslizamiento {e.get('evento_id', '')} (círculo negro). "
                 "Rojo = más pérdida; gris = sin dato por nubes", fontsize=12)
    fig.tight_layout()
    utils.guardar_figura(fig, "08d_mapa_evento.png")


def _panel_simple(ax, est, mapa_fondo, valores, ext_ref, titulo, cmap, vmin, vmax):
    """Dibuja todas las celdas en gris claro y encima, con color, las que tienen valor (NaN = no se pinta)."""
    m0, ext = _rejilla(est, mapa_fondo)
    ax.imshow(m0, origin="lower", extent=ext, cmap=matplotlib.colors.ListedColormap(["#d9d9d9"]), interpolation="nearest", aspect="auto")
    m1, _ = _rejilla(est, valores)
    cmap = cmap.copy()
    cmap.set_bad((0, 0, 0, 0))                                  # sin valor = transparente (deja ver el gris de abajo)
    im = ax.imshow(np.ma.masked_invalid(m1), origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    _contorno(ax)
    ax.set_facecolor("white")
    ax.set_title(titulo, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_aspect(1 / np.cos(np.radians(est["lat"].mean())))
    cartografia.marcar_mapa(ax, float(est["lat"].mean()), mostrar_crs=False)
    return im


def mapa_pendiente_rangos(cortes=None):
    """Una imagen por rango de pendiente (0-5, 5-10, ... grados): en color las celdas de ese rango, en gris el resto.

    Pinta los deslizamientos que caen en cada rango y guarda la tabla 08e_pendiente_rangos.csv con el número de
    celdas, el porcentaje del cantón y los deslizamientos de cada rango. La pendiente es la MEDIA de cada celda de 1 km
    (SRTM a 30 m), así que es más suave que la de una ladera puntual.
    """
    df, est, ev = analisis.preparar()
    cortes = list(cortes or config.PENDIENTE_RANGOS)
    p = est.set_index("celda_id")["pendiente"]
    if p.max() > cortes[-1]:
        cortes = cortes + [float(np.ceil(p.max()))]             # un último rango para lo que pase del corte mayor
    rangos = list(zip(cortes[:-1], cortes[1:]))
    ncol = int(np.ceil(len(rangos) / 2))
    fig, ax = plt.subplots(2, ncol, figsize=(4.6 * ncol, 6.4))
    ev_celda = ev["celda_id"]
    pos = est.set_index("celda_id")[["lon", "lat"]]
    filas, im = [], None
    for i, (a_, (lo, hi)) in enumerate(zip(ax.ravel(), rangos)):
        ultimo = i == len(rangos) - 1
        en = (p >= lo) & ((p <= hi) if ultimo else (p < hi))
        n, k = int(en.sum()), int(ev_celda.isin(p.index[en]).sum())
        filas.append({"rango_grados": f"{lo:g}-{hi:g}", "celdas": n, "porcentaje_canton": round(100 * n / len(p), 1),
                      "deslizamientos": k, "deslizamientos_por_100_celdas": round(100 * k / n, 2) if n else np.nan})
        im = _panel_simple(a_, est, p * 0, p.where(en), None, f"{lo:g}–{hi:g}°: {n} celdas ({100 * n / len(p):.0f} %)\n{k} deslizamientos",
                           CMAP, 0, cortes[-1])
        e_in = ev[ev_celda.isin(p.index[en])]
        if len(e_in):
            xy = pos.loc[e_in["celda_id"]]
            a_.scatter(xy["lon"], xy["lat"], s=28, facecolor="black", edgecolor="white", linewidth=0.8, zorder=5)
    for a_ in ax.ravel()[len(rangos):]:
        a_.axis("off")
    cax = fig.add_axes([0.92, 0.12, 0.012, 0.7])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("pendiente media de la celda (grados)")
    fig.suptitle("Pendiente por rangos: en color las celdas de cada rango, en gris el resto; puntos negros = deslizamientos", fontsize=13, y=0.98)
    fig.subplots_adjust(left=0.02, right=0.9, top=0.88, bottom=0.03, wspace=0.08, hspace=0.25)
    utils.guardar_figura(fig, "08e_pendiente_rangos.png")
    tabla = pd.DataFrame(filas)
    analisis.guardar_tabla(tabla, "08e_pendiente_rangos.csv")
    print("Nota: los deslizamientos están ubicados al centro de su parroquia; su pendiente es la de ese punto, no la de la ladera.")
    return tabla


def mapa_lluvia_ventanas(mes=None, fondo=False):
    """Lluvia acumulada en distintas ventanas (1, 2, 3, 4, 5, 6 y 7 días) que terminan el último día de un mes.

    Necesita los archivos lluvia_celdas_*.csv del paso 2b. Si aún no están, dibuja las ventanas que ya trae el panel
    (72 h, 7 y 30 días). Guarda además 08f_lluvia_ventanas.csv: para cada ventana, qué tan bien separa por sí sola las
    celdas con deslizamiento el mes siguiente (AUC-ROC, 0,5 = azar) en todo el periodo.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    df, est, ev = analisis.preparar()
    ll = utils.cargar_lluvia_ventanas()
    if ll is None:
        print("No están los archivos lluvia_celdas_*.csv. Corra:  python 02b_ee_exportar_lluvia.py  y descárguelos a datos/real/.\n"
              "Mientras tanto se dibujan las ventanas que ya tiene el panel: 72 h, 7 días y 30 días.")
        fuente = df[["celda_id", "fecha", "lluvia_72h", "lluvia_7d", "lluvia_30d"]]
        cols = {"3 días (72 h)": "lluvia_72h", "7 días": "lluvia_7d", "30 días": "lluvia_30d"}
    else:
        fuente = ll
        cols = {(f"{d} día" if d == 1 else f"{d} días") + (" (72 h)" if d == 3 else ""): f"lluvia_{d}d"
                for d in config.LLUVIA_VENTANAS_DIAS if f"lluvia_{d}d" in ll.columns}
    if mes is None:
        mes = ev["mes"].value_counts().idxmax()                  # el mes con más deslizamientos del inventario
    mes = pd.Timestamp(str(mes)[:7] + "-01")
    d = fuente[fuente["fecha"] == mes].set_index("celda_id")
    if d.empty:
        raise ValueError(f"No hay lluvia para {mes:%Y-%m}.")
    ev_m = ev[ev["mes"] == mes]
    n = len(cols)
    ncol = min(4, n)
    nfil = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nfil, ncol, figsize=(5.4 * ncol, 4.6 * nfil), squeeze=False)
    for a_, (nombre, c) in zip(ax.ravel(), cols.items()):
        v = d[c]
        dibujar(a_, est, v, f"{nombre}: media {v.mean():.0f} mm, máx. {v.max():.0f} mm", vmin=0,
                vmax=float(max(v.quantile(0.99), 1)), eventos=ev_m, etiqueta_barra="mm", fondo=fondo)
        a_.set_xlabel(""); a_.set_ylabel("")
    for a_ in ax.ravel()[n:]:
        a_.axis("off")
    fin = mes + pd.offsets.MonthEnd(0)
    fig.suptitle(f"Lluvia acumulada que termina el {fin:%d-%m-%Y}, según la ventana (CHIRPS, celdas de ~5 km); "
                 f"puntos = deslizamientos de {mes:%Y-%m}", fontsize=13)
    fig.tight_layout()
    utils.guardar_figura(fig, "08f_lluvia_ventanas.png")
    # ¿qué ventana separa mejor, por sí sola, las celdas con deslizamiento el mes siguiente?
    base = df[["celda_id", "fecha", "y_h1"]].merge(fuente, on=["celda_id", "fecha"], how="inner").dropna(subset=["y_h1"])
    filas = []
    for nombre, c in cols.items():
        b = base.dropna(subset=[c])
        y = b["y_h1"].to_numpy()
        ok = 0 < y.sum() < len(y)
        filas.append({"ventana": nombre, "lluvia_media_mm": round(b[c].mean(), 1),
                      "AUC_ROC": round(roc_auc_score(y, b[c]), 3) if ok else np.nan,
                      "AUC_PR": round(average_precision_score(y, b[c]), 4) if ok else np.nan, "eventos": int(y.sum())})
    tabla = pd.DataFrame(filas)
    analisis.guardar_tabla(tabla, "08f_lluvia_ventanas.csv")
    print("Nota: cada ventana termina el último día del mes; con eventos ubicados por parroquia y CHIRPS de ~5 km, "
          "las diferencias entre ventanas son orientativas.")
    return tabla


def todos(mes=None, fondo=False):
    """Genera todos los mapas del paso 8."""
    mapa_indices(mes, fondo)
    mapa_riesgo(mes, fondo)
    mapa_riesgo_acumulado(fondo)
    mapa_riesgo_meses(None, 4, fondo)
    tabla_clases_indice()
    mapa_evento(None, fondo)
    mapa_pendiente_rangos()
    mapa_lluvia_ventanas(None, fondo)
