"""Funciones compartidas por los scripts 03 a 07 (no usan Earth Engine)."""
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

MES = pd.offsets.MonthBegin(1)


# ================================================================ 1. CARGA DE DATOS
def carpeta_datos():
    """datos/real: lo que exporta Earth Engine (paso 2) más el inventario eventos.csv."""
    return config.RAIZ / "datos" / "real"


def rango_meses():
    """Un mes por fila, de INICIO hasta el mes anterior a FIN."""
    return pd.date_range(config.INICIO, pd.Timestamp(config.FIN) - MES, freq="MS")


def celda_id(lon, lat):
    """Identificador estable de la celda a partir de su centro (lon, lat)."""
    return np.array([f"{a:.5f}_{b:.5f}" for a, b in zip(np.asarray(lon, float), np.asarray(lat, float))])


def cargar_todo():
    """Lee el panel (celda x mes), las variables estáticas y el inventario de eventos."""
    c = carpeta_datos()
    archivos = sorted(c.glob("panel_celdas*.csv"))
    if not archivos or not (c / "estaticas_celdas.csv").exists():
        raise FileNotFoundError(
            f"Faltan datos en {c}.\n"
            "Ejecute el paso 2 (02_ee_exportar_panel.py) y descargue desde Google Drive (carpeta EarthEngine) los archivos panel_celdas_*.csv y "
            "estaticas_celdas.csv, y ponga su inventario en eventos.csv (columnas: fecha, lon, lat).")
    panel = pd.concat((pd.read_csv(a) for a in archivos), ignore_index=True)
    panel["fecha"] = pd.to_datetime(panel["fecha"].astype(str).str[:7] + "-01")
    panel["celda_id"] = celda_id(panel["lon"], panel["lat"])
    panel = panel.drop_duplicates(["celda_id", "fecha"])
    est = pd.read_csv(c / "estaticas_celdas.csv")
    est["celda_id"] = celda_id(est["lon"], est["lat"])
    est = est.drop_duplicates("celda_id").reset_index(drop=True)
    arch_ev = config.RUTA_EVENTOS
    if not arch_ev.exists():
        raise FileNotFoundError(f"Falta el inventario de deslizamientos: {arch_ev} (columnas: fecha, lon, lat).")
    ev = pd.read_csv(arch_ev)
    if ev.empty:
        raise ValueError(f"{arch_ev} no tiene deslizamientos: agregue una fila por evento (fecha, lon, lat).")
    ev["fecha"] = pd.to_datetime(ev["fecha"])
    return panel, est, ev


def a_metros(lon, lat, lat0):
    """Pasa lon/lat a metros aproximados (válido para distancias cortas cerca del ecuador)."""
    return np.c_[np.asarray(lon, float) * 111320 * np.cos(np.radians(lat0)), np.asarray(lat, float) * 110574]


def paso_celda(est):
    """Tamaño de la celda en grados (lon, lat). Se calcula con CELDA_M porque la malla de Earth Engine está en UTM
    y sus centros no forman una rejilla regular en lon/lat."""
    lat0 = float(est["lat"].mean())
    return config.CELDA_M / (111320 * np.cos(np.radians(lat0))), config.CELDA_M / 110574


def cargar_lluvia_ventanas():
    """Lee datos/real/lluvia_celdas_*.csv (paso 2b). Devuelve None si todavía no existen."""
    archivos = sorted(carpeta_datos().glob("lluvia_celdas*.csv"))
    if not archivos:
        return None
    d = pd.concat((pd.read_csv(a) for a in archivos), ignore_index=True)
    d["fecha"] = pd.to_datetime(d["fecha"].astype(str).str[:7] + "-01")
    d["celda_id"] = celda_id(d["lon"], d["lat"])
    return d.drop_duplicates(["celda_id", "fecha"])


def asignar_eventos_a_celdas(ev, est):
    """Asigna cada deslizamiento a la celda más cercana. Descarta los que caen fuera de la malla."""
    ev = ev.dropna(subset=["fecha", "lon", "lat"])                # sin fecha no sirven para la etiqueta mensual
    lat0 = float(est["lat"].mean())
    arbol = cKDTree(a_metros(est["lon"], est["lat"], lat0))
    dist, idx = arbol.query(a_metros(ev["lon"], ev["lat"], lat0))
    ok = dist <= config.CELDA_M * 0.75                              # dentro de la celda (media diagonal ≈ 0,71 lados)
    if (~ok).any():
        print(f"Aviso: {(~ok).sum()} eventos quedan fuera de la malla y se descartan.")
    ev = ev.loc[ok].copy()
    ev["celda_id"] = est["celda_id"].to_numpy()[idx[ok]]
    ev["mes"] = ev["fecha"].dt.to_period("M").dt.to_timestamp()
    return ev.reset_index(drop=True)


# ================================================================ 2. ANOMALÍAS, CAMBIO Y TENDENCIA
def _matriz(df, col, fechas, celdas):
    return df.pivot(index="fecha", columns="celda_id", values=col).reindex(index=fechas, columns=celdas)


def _estadisticos_mes(m_raw, anio_fin, min_anios=3):
    """Media y desviación de cada mes del año, usando SOLO los años de entrenamiento."""
    ref = m_raw[m_raw.index.year <= anio_fin]
    g = ref.groupby(ref.index.month)
    mu, sd, n = g.mean(), g.std(), g.count()
    return mu.where(n >= min_anios), sd.where(n >= min_anios)


def _aplicar_z(m, mu, sd):
    mes = m.index.month
    mu_t = mu.reindex(mes).set_axis(m.index, axis=0)
    sd_t = sd.reindex(mes).set_axis(m.index, axis=0)
    return (m - mu_t) / sd_t.where(sd_t > 1e-6)


def pendiente_theil_sen(m, ventana, min_validos):
    """Pendiente de Theil-Sen en una ventana móvil que termina en cada mes (solo usa el pasado).

    Es la mediana de las pendientes entre todos los pares de meses de la ventana, robusta a valores atípicos.
    """
    x = m.to_numpy(dtype=float)
    t, c = x.shape
    salida = np.full((t, c), np.nan)
    if t >= ventana:
        win = sliding_window_view(x, ventana, axis=0)               # (t-ventana+1, c, ventana)
        i, j = np.triu_indices(ventana, k=1)
        pend = (win[..., j] - win[..., i]) / (j - i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(pend, axis=-1)
        med[np.isfinite(win).sum(axis=-1) < min_validos] = np.nan
        salida[ventana - 1:] = med
    return pd.DataFrame(salida, index=m.index, columns=m.columns)


def _cambio(m):
    """Valor del mes menos el promedio de los MESES_CAMBIO meses previos (solo usa el pasado)."""
    return m - m.shift(1).rolling(config.MESES_CAMBIO, min_periods=1).mean()


# ================================================================ 3. CONSTRUCCIÓN DE VARIABLES Y ETIQUETAS
def construir_variables():
    """Devuelve la tabla (celda x mes) con las variables, las etiquetas y la huella independiente.

    Variables por índice óptico: valor, cambio, anomalía (respecto al mismo mes, referencia solo del
    entrenamiento) y tendencia de Theil-Sen. Complementarias: pendiente, altitud, lluvia, cambio de VV y VH.
    Etiquetas:  y_h{h} = 1 si hay un deslizamiento en la celda exactamente en el mes t + h.
    """
    panel, est, ev = cargar_todo()
    fechas = rango_meses()
    celdas = est["celda_id"].tolist()
    T, C = len(fechas), len(celdas)
    cols, z_lleno = {}, {}
    for k in config.INDICES_PRINCIPALES + config.INDICES_EXTENSION:
        raw = _matriz(panel, k, fechas, celdas)
        mu, sd = _estadisticos_mes(raw, config.ANIO_FIN_ENTRENAMIENTO)
        lleno = raw.ffill(limit=config.RELLENO_MAX_MESES)           # solo el pasado: nunca interpola con datos futuros
        z = _aplicar_z(lleno, mu, sd)
        z_lleno[k] = z
        cols[f"{k}_valor"] = lleno
        cols[f"{k}_cambio"] = _cambio(lleno)
        cols[f"{k}_anomalia"] = z
        cols[f"{k}_tendencia"] = pendiente_theil_sen(z, config.VENTANA_TENDENCIA, config.MIN_VALIDOS)
    for k in ("VV", "VH"):
        cols[f"d{k}"] = _cambio(_matriz(panel, k, fechas, celdas))
    for k in ("lluvia_72h", "lluvia_7d", "lluvia_30d"):
        cols[k] = _matriz(panel, k, fechas, celdas)

    largo = pd.DataFrame({"fecha": np.repeat(fechas.to_numpy(), C), "celda_id": np.tile(celdas, T)})
    for k, m in cols.items():
        largo[k] = m.to_numpy().reshape(-1)
    e = est.set_index("celda_id")
    largo["pendiente"] = largo["celda_id"].map(e["pendiente"]).to_numpy()
    largo["altitud"] = largo["celda_id"].map(e["altitud"]).to_numpy()

    # bloques espaciales (para la validación espacial)
    dlon, dlat = paso_celda(est)
    ix = np.round((est["lon"] - est["lon"].min()) / dlon).astype(int)
    iy = np.round((est["lat"] - est["lat"].min()) / dlat).astype(int)
    est["bloque"] = (ix // config.BLOQUE_CELDAS) * 1000 + (iy // config.BLOQUE_CELDAS)
    largo["bloque"] = largo["celda_id"].map(est.set_index("celda_id")["bloque"]).to_numpy()
    largo["lon"] = largo["celda_id"].map(e["lon"]).to_numpy()
    largo["lat"] = largo["celda_id"].map(e["lat"]).to_numpy()

    # etiquetas a partir del inventario
    ev = asignar_eventos_a_celdas(ev, est)
    E = pd.DataFrame(0, index=fechas, columns=celdas)
    for _, r in ev.iterrows():
        if r["mes"] in E.index:
            E.loc[r["mes"], r["celda_id"]] = 1
    largo["evento_mes"] = E.to_numpy().reshape(-1)
    huella_base = ((z_lleno["NDVI"] <= -config.Z_HUELLA) & (z_lleno["BSI"] >= config.Z_HUELLA)).astype(float)
    huella_base = huella_base.where(z_lleno["NDVI"].notna() & z_lleno["BSI"].notna())
    for h in sorted(set(config.HORIZONTES_ANTICIPACION + [config.HORIZONTE_MESES])):
        largo[f"y_h{h}"] = E.shift(-h).to_numpy().reshape(-1)
        largo[f"huella_h{h}"] = huella_base.shift(-h).to_numpy().reshape(-1)
    return largo, est, ev


# ================================================================ 4. GRUPOS DE VARIABLES Y CONJUNTOS PARA LA ABLACIÓN
def grupos():
    g = {k: [f"{k}_valor", f"{k}_cambio", f"{k}_anomalia", f"{k}_tendencia"]
         for k in config.INDICES_PRINCIPALES + config.INDICES_EXTENSION}
    g["relieve"] = ["pendiente", "altitud"]
    g["lluvia"] = ["lluvia_72h", "lluvia_7d"]
    g["radar"] = ["dVV", "dVH"]
    g["lluvia_30d"] = ["lluvia_30d"]
    return g


def conjuntos_ablacion():
    g = grupos()
    P = config.INDICES_PRINCIPALES
    tres = sum((g[k] for k in P), [])
    comp = g["relieve"] + g["lluvia"] + g["radar"]
    ext = sum((g[k] for k in config.INDICES_EXTENSION), [])
    return {
        "NDVI solo": g[P[0]],
        "NDVI + NDMI": g[P[0]] + g[P[1]],
        "Tres índices (NDVI, NDMI, BSI)": tres,
        "Tres + relieve": tres + g["relieve"],
        "Tres + lluvia": tres + g["lluvia"],
        "Tres + radar": tres + g["radar"],
        "Tres + complementarias": tres + comp,
        "Tres + compl. + MSAVI y GVMI": tres + comp + ext,
        "Tres + compl. + lluvia 30 d": tres + comp + g["lluvia_30d"],
    }


def variables_propuesta():
    """Conjunto de la metodología propuesta: los tres índices más las complementarias."""
    return conjuntos_ablacion()["Tres + complementarias"]


# ================================================================ 5. PARTICIONES
def mes_etiqueta(df, h):
    return df["fecha"] + pd.offsets.MonthBegin(h)


def particion_temporal(df, h):
    """Máscaras de entrenamiento y prueba según el mes de la ETIQUETA, con un intervalo entre ambas."""
    fin = pd.Timestamp(f"{config.ANIO_FIN_ENTRENAMIENTO}-12-01")
    ini_prueba = fin + pd.offsets.MonthBegin(1 + config.INTERVALO_MESES)
    me = mes_etiqueta(df, h)
    valido = df[f"y_h{h}"].notna()
    return ((me <= fin) & valido).to_numpy(), ((me >= ini_prueba) & valido).to_numpy()


# ================================================================ 6. MODELOS
def entrenar_rf(X, y, semilla=0, n=None, profundidad=None):
    rf = RandomForestClassifier(
        n_estimators=n or config.RF_ARBOLES, min_samples_leaf=config.RF_HOJA_MIN, max_depth=profundidad,
        max_features="sqrt", class_weight="balanced_subsample", oob_score=True, bootstrap=True,
        n_jobs=-1, random_state=semilla)
    return rf.fit(X, y)


def puntaje_oob(rf):
    """Puntaje de los datos de entrenamiento NO vistos por cada árbol (sirve para fijar el umbral sin hacer trampa)."""
    return np.nan_to_num(rf.oob_decision_function_[:, 1], nan=0.0)


def regresion_logistica(X, y):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)


class RazonFrecuencia:
    """Razón de frecuencia (modelo estadístico clásico): suma, sobre cada variable, de la proporción de eventos
    en la clase dividida entre la proporción de área de esa clase."""

    def __init__(self, variables, clases=5):
        self.variables, self.clases = variables, clases

    def fit(self, df, y):
        self.cortes, self.tablas = {}, {}
        p_tot = y.mean() if y.mean() > 0 else 1e-9
        for v in self.variables:
            x = df[v]
            cortes = np.unique(np.nanquantile(x, np.linspace(0, 1, self.clases + 1)[1:-1]))
            cat = np.digitize(x, cortes)
            fr = pd.Series(y).groupby(cat).mean() / p_tot
            self.cortes[v], self.tablas[v] = cortes, fr
        return self

    def puntaje(self, df):
        s = np.zeros(len(df))
        for v in self.variables:
            cat = np.digitize(df[v], self.cortes[v])
            s += pd.Series(cat).map(self.tablas[v]).fillna(1.0).to_numpy()
        return s


# ================================================================ 7. MÉTRICAS
def umbral_f1(y, s):
    """Umbral que maximiza el F1 (se calcula con datos de entrenamiento, nunca con los de prueba)."""
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.nanargmax(f))]) if len(t) else 0.5


def metricas(y, s, umbral):
    """Métricas globales: AUC-ROC, AUC-PR y, con el umbral dado, sensibilidad, precisión, F1 y falsas alarmas."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    pred = s >= umbral
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "eventos": int(y.sum()), "AUC_ROC": roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
        "AUC_PR": average_precision_score(y, s) if y.sum() > 0 else np.nan,
        "sensibilidad": rec, "precision": prec, "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "falsas_alarmas": fp, "FAR": 1 - prec if tp + fp else np.nan,
    }


def rango_desempatado(grupo, s, semilla=0):
    """Rango descendente del puntaje dentro de cada grupo (mes). Los empates se rompen AL AZAR (semilla fija).

    Importa porque Random Forest da puntaje 0 a muchas celdas: con method="first" los empates se resolvían por el
    orden de las filas y la alerta del 10 % dependía de ese orden, no del modelo.
    """
    d = pd.DataFrame({"g": np.asarray(grupo), "s": np.asarray(s, float)})
    orden = np.random.default_rng(semilla).permutation(len(d))
    mezclado = d.iloc[orden]
    r = mezclado.groupby("g")["s"].rank(ascending=False, method="first")
    return r.reindex(d.index).to_numpy()


def alerta_mensual(df_mes, y, s, k_pct=None):
    """Alerta operativa: cada mes se marca el k % de celdas con mayor puntaje.

    Devuelve sensibilidad, precisión y ganancia sobre el azar (sensibilidad dividida entre k/100).
    """
    k = (k_pct or config.K_ALERTA_PCT) / 100
    d = pd.DataFrame({"mes": np.asarray(df_mes), "y": np.asarray(y, float), "s": np.asarray(s, float)}).dropna()
    d["rank"] = rango_desempatado(d["mes"], d["s"])
    d["n"] = d.groupby("mes")["s"].transform("size")
    d["alerta"] = d["rank"] <= np.ceil(k * d["n"])
    tp, p = int((d["alerta"] & (d["y"] == 1)).sum()), int((d["y"] == 1).sum())
    sens = tp / p if p else np.nan
    prec = tp / int(d["alerta"].sum()) if d["alerta"].sum() else np.nan
    return {"sens_topk": sens, "prec_topk": prec, "ganancia_azar": sens / k if p else np.nan, "eventos": p}


def ic_bootstrap_bloques(bloques, funcion, n=300, semilla=0):
    """Intervalo de confianza del 95 % por remuestreo de bloques espaciales completos."""
    rng = np.random.default_rng(semilla)
    ub = np.unique(bloques)
    vals = []
    for _ in range(n):
        eleg = rng.choice(ub, size=len(ub), replace=True)
        v = funcion(eleg)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def guardar_figura(fig, nombre):
    """Guarda la figura en resultados/ y, si se trabaja en un cuaderno, también la muestra."""
    import sys

    import matplotlib.pyplot as plt
    carpeta = config.RAIZ / "resultados"
    carpeta.mkdir(exist_ok=True)
    import cartografia
    cartografia.preparar(fig)                                   # idioma, norte, escala y sistema de coordenadas
    fig.savefig(carpeta / nombre, dpi=cartografia.DPI, bbox_inches="tight")
    print("   figura guardada:", f"resultados/{nombre}")
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)
