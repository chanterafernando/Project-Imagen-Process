"""Pasos de análisis del informe (los scripts 04 a 07 y el cuaderno llaman a estas funciones)."""
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

if "ipykernel" not in sys.modules:          # fuera de Jupyter se guardan las figuras sin abrir ventanas
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import utils

warnings.filterwarnings("ignore", category=UserWarning)
_CACHE = {}


# ================================================================ utilidades
def preparar():
    """Construye (una sola vez) la tabla de variables, las celdas y el inventario."""
    if "datos" not in _CACHE:
        _CACHE["datos"] = utils.construir_variables()
    return _CACHE["datos"]


def guardar_tabla(df, nombre):
    carpeta = config.RAIZ / "resultados"
    carpeta.mkdir(exist_ok=True)
    df.to_csv(carpeta / nombre, index=False, encoding="utf-8-sig")
    print("   tabla guardada:", f"resultados/{nombre}")


def _datos_horizonte(h=None):
    df, est, ev = preparar()
    h = h or config.HORIZONTE_MESES
    tr, te = utils.particion_temporal(df, h)
    y = df[f"y_h{h}"].to_numpy()
    me = utils.mes_etiqueta(df, h)
    return df, ev, h, tr, te, y, me


def _marca_alerta(mes, s, k_pct=None):
    """True para el k % de celdas con mayor puntaje de cada mes."""
    k = (k_pct or config.K_ALERTA_PCT) / 100
    d = pd.DataFrame({"mes": np.asarray(mes), "s": np.asarray(s, float)})
    rango = utils.rango_desempatado(d["mes"], d["s"])
    n = d.groupby("mes")["s"].transform("size").to_numpy()
    return rango <= np.ceil(k * n)


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    a = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0, c - a), min(1, c + a))


def _fila(nombre, y, s, umbral, mes):
    m = utils.metricas(y, s, umbral)
    m.update(utils.alerta_mensual(mes, y, s))
    m["modelo"] = nombre
    return m


COLUMNAS = ["modelo", "AUC_ROC", "AUC_PR", "sensibilidad", "precision", "F1", "falsas_alarmas", "sens_topk", "prec_topk", "ganancia_azar", "eventos"]


# ================================================================ PASO 4: modelo principal, líneas base e importancia
def comparar_modelos():
    df, ev, h, tr, te, y, me = _datos_horizonte()
    feats = utils.variables_propuesta()
    Xtr, Xte, ytr, yte, mes_te = df.loc[tr, feats], df.loc[te, feats], y[tr], y[te], me[te]
    filas, sc_rf = [], None
    for s in config.SEMILLAS:
        rf = utils.entrenar_rf(Xtr, ytr, s)
        u = utils.umbral_f1(ytr, utils.puntaje_oob(rf))
        sc = rf.predict_proba(Xte)[:, 1]
        filas.append(_fila("Random Forest (propuesta)", yte, sc, u, mes_te))
        if sc_rf is None:
            sc_rf, rf0 = sc, rf
    rf_df = pd.DataFrame(filas)
    rf_fila = rf_df.mean(numeric_only=True).to_dict()
    rf_fila["modelo"] = "Random Forest (propuesta)"
    rf_fila["AUC_PR_sd"], rf_fila["F1_sd"] = rf_df["AUC_PR"].std(), rf_df["F1"].std()
    tabla = [rf_fila]
    curvas = {"Random Forest": sc_rf}

    # --- línea base 1: diferencia NDVI entre dos fechas (el mes y el periodo previo)
    s_tr_b = -df.loc[tr, "NDVI_cambio"].to_numpy()
    mediana = np.nanmedian(s_tr_b)
    f1 = lambda a: np.nan_to_num(a, nan=mediana)
    s_tr_b, s_te_b = f1(s_tr_b), f1(-df.loc[te, "NDVI_cambio"].to_numpy())
    tabla.append(_fila("Base 1: diferencia NDVI de dos fechas", yte, s_te_b, utils.umbral_f1(ytr, s_tr_b), mes_te))
    curvas["Diferencia NDVI"] = s_te_b

    # --- línea base 2: razón de frecuencia (estadística) y regresión logística
    vfr = ["pendiente", "altitud", "NDVI_anomalia"]
    med = df.loc[tr, vfr].median()
    fr = utils.RazonFrecuencia(vfr).fit(df.loc[tr, vfr].fillna(med), ytr)
    s_tr_f, s_te_f = fr.puntaje(df.loc[tr, vfr].fillna(med)), fr.puntaje(df.loc[te, vfr].fillna(med))
    tabla.append(_fila("Base 2a: razón de frecuencia", yte, s_te_f, utils.umbral_f1(ytr, s_tr_f), mes_te))
    curvas["Razón de frecuencia"] = s_te_f
    lr = utils.regresion_logistica(Xtr, ytr)
    s_tr_l, s_te_l = lr.predict_proba(Xtr)[:, 1], lr.predict_proba(Xte)[:, 1]
    tabla.append(_fila("Base 2b: regresión logística", yte, s_te_l, utils.umbral_f1(ytr, s_tr_l), mes_te))
    curvas["Regresión logística"] = s_te_l

    # --- línea base 3: umbral de lluvia (la ventana que mejor funciona en el entrenamiento)
    mejor = max(["lluvia_72h", "lluvia_7d"], key=lambda v: average_precision_score(ytr, df.loc[tr, v]))
    s_tr_r, s_te_r = df.loc[tr, mejor].to_numpy(), df.loc[te, mejor].to_numpy()
    tabla.append(_fila(f"Base 3: umbral de lluvia ({mejor})", yte, s_te_r, utils.umbral_f1(ytr, s_tr_r), mes_te))
    curvas["Umbral de lluvia"] = s_te_r

    t = pd.DataFrame(tabla)
    cols = [c for c in COLUMNAS if c in t.columns] + [c for c in ("AUC_PR_sd", "F1_sd") if c in t.columns]
    t = t[cols].round(3)
    guardar_tabla(t, "04_modelo_vs_lineas_base.csv")

    # --- figura: curvas de precisión-sensibilidad y sensibilidad con alerta del k %
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for nombre, sc in curvas.items():
        p, r, _ = precision_recall_curve(yte, sc)
        ax[0].plot(r, p, lw=2.2 if nombre == "Random Forest" else 1.2, label=nombre)
    ax[0].axhline(yte.mean(), color="gray", ls=":", label="azar")
    ax[0].set(xlabel="Sensibilidad", ylabel="Precisión", title="Curvas de precisión-sensibilidad (periodo de prueba)")
    ax[0].legend(fontsize=8)
    ax[1].barh(t["modelo"], t["sens_topk"], color="#1b6f7f")
    ax[1].axvline(config.K_ALERTA_PCT / 100, color="gray", ls=":")
    ax[1].set(xlabel=f"Deslizamientos detectados con alerta del {config.K_ALERTA_PCT} % de celdas",
              title="Detección con alerta mensual (la línea punteada es el azar)")
    ax[1].invert_yaxis()
    fig.tight_layout()
    utils.guardar_figura(fig, "04a_comparacion.png")

    # --- importancia de las variables (por permutación en el periodo de prueba)
    r = permutation_importance(rf0, Xte, yte, scoring="average_precision", n_repeats=5, random_state=0, n_jobs=-1)
    imp = pd.DataFrame({"variable": feats, "importancia": r.importances_mean, "sd": r.importances_std}).sort_values("importancia", ascending=False)
    guardar_tabla(imp.round(4), "04b_importancia_variables.csv")
    top = imp.head(15).iloc[::-1]
    fig, a = plt.subplots(figsize=(7.5, 5))
    a.barh(top["variable"], top["importancia"], xerr=top["sd"], color="#c06a1c")
    a.set(xlabel="Caída del AUC-PR al barajar la variable", title="Importancia por permutación (Random Forest, prueba)")
    fig.tight_layout()
    utils.guardar_figura(fig, "04b_importancia.png")
    try:                                                      # SHAP es opcional
        import shap
        muestra = Xte.sample(min(1500, len(Xte)), random_state=0)
        sv = shap.TreeExplainer(rf0).shap_values(muestra)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv)
        shap.summary_plot(sv, muestra, show=False)
        utils.guardar_figura(plt.gcf(), "04c_shap.png")
    except Exception as e:                                    # noqa: BLE001
        print("   (SHAP omitido: instale 'shap' para obtener el gráfico 04c;", type(e).__name__ + ")")
    return {"tabla": t, "importancia": imp}


# ================================================================ PASO 5: ablación por grupos de variables (P2 y P8)
def ablacion():
    df, ev, h, tr, te, y, me = _datos_horizonte()
    ytr, yte, mes_te = y[tr], y[te], me[te]
    filas = []
    for nombre, cols in utils.conjuntos_ablacion().items():
        for s in config.SEMILLAS:
            rf = utils.entrenar_rf(df.loc[tr, cols], ytr, s, n=200)
            u = utils.umbral_f1(ytr, utils.puntaje_oob(rf))
            sc = rf.predict_proba(df.loc[te, cols])[:, 1]
            m = _fila(nombre, yte, sc, u, mes_te)
            m["n_variables"], m["semilla"] = len(cols), s
            filas.append(m)
    d = pd.DataFrame(filas)
    g = d.groupby("modelo", sort=False)
    t = g[["n_variables", "AUC_PR", "F1", "sens_topk", "ganancia_azar"]].mean()
    t["AUC_PR_sd"], t["F1_sd"] = g["AUC_PR"].std(), g["F1"].std()
    t["dif_AUC_PR_vs_tres"] = t["AUC_PR"] - t.loc["Tres índices (NDVI, NDMI, BSI)", "AUC_PR"]
    t = t.reset_index().rename(columns={"modelo": "conjunto"}).round(3)
    guardar_tabla(t, "05_ablacion.csv")
    fig, a = plt.subplots(figsize=(9, 4.6))
    a.barh(t["conjunto"], t["AUC_PR"], xerr=t["AUC_PR_sd"], color="#1b6f7f")
    a.axvline(yte.mean(), color="gray", ls=":", label="azar (prevalencia)")
    a.invert_yaxis()
    a.set(xlabel="AUC-PR en el periodo de prueba (media y desviación de las repeticiones)", title="Ablación: ¿cada grupo de variables mejora el resultado?")
    a.legend()
    fig.tight_layout()
    utils.guardar_figura(fig, "05_ablacion.png")
    return t


# ================================================================ PASO 6: validación anidada
def validacion_anidada(n_boot=200):
    df, ev, h, tr, te, y, me = _datos_horizonte()
    feats = utils.variables_propuesta()
    X = df[feats]
    valido = np.isfinite(y)
    res = []

    # --- (referencia) división ALEATORIA 70/30: solo para ver cuánto sobreestima
    rng = np.random.default_rng(0)
    idx = np.where(valido)[0]
    sel = rng.random(len(idx)) < 0.70
    a, b = idx[sel], idx[~sel]
    rf = utils.entrenar_rf(X.iloc[a], y[a], 0, n=200)
    sc = rf.predict_proba(X.iloc[b])[:, 1]
    m = utils.metricas(y[b], sc, utils.umbral_f1(y[a], utils.puntaje_oob(rf)))
    m.update(utils.alerta_mensual(me.iloc[b], y[b], sc))
    res.append({"esquema": "0. Aleatoria 70/30 (solo referencia)", "AUC_PR": m["AUC_PR"], "F1": m["F1"], "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"], "eventos": m["eventos"]})

    # --- 1. temporal
    rf = utils.entrenar_rf(X[tr], y[tr], 0)
    sc = rf.predict_proba(X[te])[:, 1]
    m = utils.metricas(y[te], sc, utils.umbral_f1(y[tr], utils.puntaje_oob(rf)))
    m.update(utils.alerta_mensual(me[te], y[te], sc))
    res.append({"esquema": "1. Temporal (entrenar antes, probar después)", "AUC_PR": m["AUC_PR"], "F1": m["F1"], "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"], "eventos": m["eventos"]})

    # --- 2. espacial: dejar fuera bloques de celdas dentro del periodo de entrenamiento
    idx_tr = np.where(tr)[0]
    oof = np.full(len(idx_tr), np.nan)
    for a_, b_ in GroupKFold(n_splits=5).split(idx_tr, groups=df["bloque"].to_numpy()[idx_tr]):
        rf = utils.entrenar_rf(X.iloc[idx_tr[a_]], y[idx_tr[a_]], 0, n=150)
        oof[b_] = rf.predict_proba(X.iloc[idx_tr[b_]])[:, 1]
    m = utils.metricas(y[idx_tr], oof, 0.5)
    m.update(utils.alerta_mensual(me.iloc[idx_tr], y[idx_tr], oof))
    res.append({"esquema": "2. Espacial (dejar bloques de celdas fuera)", "AUC_PR": m["AUC_PR"], "F1": np.nan, "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"], "eventos": m["eventos"]})

    # --- 3. por eventos: se retiene cada mes con deslizamientos y se mide si el evento queda entre las celdas de mayor puntaje
    ev_meses = sorted(ev["mes"].unique())
    filas_ev = []
    mes_arr = me.to_numpy()
    gap = pd.DateOffset(months=config.INTERVALO_MESES)
    for M in ev_meses:
        prueba = valido & (mes_arr == np.datetime64(M))
        if prueba.sum() == 0:
            continue
        entrena = valido & ((me < M - gap) | (me > M + gap)).to_numpy()
        rf = utils.entrenar_rf(X[entrena], y[entrena], 0, n=100, profundidad=14)
        sc_m = rf.predict_proba(X[prueba])[:, 1]
        d_m = df[prueba]
        b1 = -d_m["NDVI_cambio"].to_numpy()
        base_ndvi = np.nan_to_num(b1, nan=np.nanmedian(b1) if np.isfinite(b1).any() else 0.0)
        base_lluv = d_m["lluvia_72h"].to_numpy()
        celdas_m = d_m["celda_id"].to_numpy()
        for _, e in ev[ev["mes"] == M].iterrows():
            pos = np.where(celdas_m == e["celda_id"])[0]
            if len(pos) == 0:
                continue
            p = pos[0]
            pct = lambda v: float((v < v[p]).sum() / (len(v) - 1))
            filas_ev.append({"evento_id": e.get("evento_id", ""), "mes": M.strftime("%Y-%m"), "celda_id": e["celda_id"],
                             "percentil_RF": pct(sc_m), "percentil_base_NDVI": pct(base_ndvi), "percentil_base_lluvia": pct(base_lluv)})
    por_ev = pd.DataFrame(filas_ev)
    corte = 1 - config.K_ALERTA_PCT / 100
    for c, nom in (("percentil_RF", "RF"), ("percentil_base_NDVI", "NDVI"), ("percentil_base_lluvia", "lluvia")):
        por_ev[f"detectado_{nom}"] = por_ev[c] >= corte
    guardar_tabla(por_ev.round(3), "06_validacion_por_eventos.csv")
    n_ev = len(por_ev)
    k_rf = int(por_ev["detectado_RF"].sum())
    lo, hi = _wilson(k_rf, n_ev)
    res.append({"esquema": "3. Por eventos (se retiene cada mes con evento)", "AUC_PR": np.nan, "F1": np.nan, "sens_topk": k_rf / n_ev,
                "ganancia_azar": (k_rf / n_ev) / (config.K_ALERTA_PCT / 100), "eventos": n_ev})

    # --- 4. retrospectiva (hindcast): para cada año de prueba se entrena SOLO con lo disponible antes de ese año
    sc_h = np.full(len(df), np.nan)
    filas_h = []
    for Y in range(config.ANIO_FIN_ENTRENAMIENTO + 1, pd.Timestamp(config.FIN).year + 1):
        ini = pd.Timestamp(f"{Y}-01-01")
        entrena = valido & (me <= ini - pd.DateOffset(months=1 + config.INTERVALO_MESES)).to_numpy()
        prueba = valido & ((me >= ini) & (me < ini + pd.DateOffset(years=1))).to_numpy()
        if prueba.sum() == 0 or y[entrena].sum() < 5:
            continue
        rf = utils.entrenar_rf(X[entrena], y[entrena], 0, n=200)
        sc_h[prueba] = rf.predict_proba(X[prueba])[:, 1]
        m = utils.metricas(y[prueba], sc_h[prueba], utils.umbral_f1(y[entrena], utils.puntaje_oob(rf)))
        m.update(utils.alerta_mensual(me[prueba], y[prueba], sc_h[prueba]))
        filas_h.append({"anio": Y, "eventos": m["eventos"], "AUC_PR": m["AUC_PR"], "F1": m["F1"], "sensibilidad": m["sensibilidad"],
                        "precision": m["precision"], "falsas_alarmas": m["falsas_alarmas"], "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"]})
    hind = pd.DataFrame(filas_h).round(3)
    guardar_tabla(hind, "06_hindcast_por_anio.csv")
    ok = np.isfinite(sc_h)
    m = utils.metricas(y[ok], sc_h[ok], 0.5)
    m.update(utils.alerta_mensual(me[ok], y[ok], sc_h[ok]))
    res.append({"esquema": "4. Retrospectiva (hindcast, años de prueba)", "AUC_PR": m["AUC_PR"], "F1": np.nan, "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"], "eventos": m["eventos"]})

    # --- 5. control con observación independiente: la huella de perturbación (NDVI cae y BSI sube), no el inventario
    huella = df[f"huella_h{h}"].to_numpy()
    ok2 = ok & np.isfinite(huella)
    bloques = df["bloque"].to_numpy()
    por_bloque = {b: np.where(ok2 & (bloques == b))[0] for b in np.unique(bloques[ok2])}
    filas_c = []
    for nombre, ref in (("Inventario de deslizamientos", y), ("Huella independiente (ΔNDVI y ΔBSI)", huella)):
        def gan(eleg, ref=ref):
            ii = np.concatenate([por_bloque[b] for b in eleg])
            return utils.alerta_mensual(me.iloc[ii], ref[ii], sc_h[ii])["ganancia_azar"]
        g = utils.alerta_mensual(me[ok2], ref[ok2], sc_h[ok2])
        lo, hi = utils.ic_bootstrap_bloques(np.array(list(por_bloque.keys())), gan, n=n_boot)
        filas_c.append({"referencia": nombre, "marcas_con_dato_optico": int(np.nansum(ref[ok2])), "sens_topk": g["sens_topk"],
                        "ganancia_azar": g["ganancia_azar"], "IC95_inf": lo, "IC95_sup": hi})
    ctrl = pd.DataFrame(filas_c).round(3)
    guardar_tabla(ctrl, "06_control_independiente.csv")

    resumen = pd.DataFrame(res).round(3)
    guardar_tabla(resumen, "06_resumen_validacion.csv")
    fig, a = plt.subplots(1, 2, figsize=(12.5, 4.4))
    r = resumen.iloc[::-1]
    a[0].barh(r["esquema"], r["ganancia_azar"], color=["#c06a1c" if s.startswith("0") else "#1b6f7f" for s in r["esquema"]])
    a[0].axvline(1, color="gray", ls=":")
    a[0].set(xlabel="Ganancia sobre el azar (1 = igual al azar)", title="Mismo modelo, distintos esquemas de validación")
    a[1].bar(hind["anio"].astype(str), hind["sens_topk"], color="#1b6f7f")
    a[1].axhline(config.K_ALERTA_PCT / 100, color="gray", ls=":")
    a[1].set(xlabel="Año predicho (entrenando solo con los años anteriores)", ylabel=f"Eventos detectados (alerta del {config.K_ALERTA_PCT} %)", title="Retrospectiva: ¿acertó cada año?")
    fig.tight_layout()
    utils.guardar_figura(fig, "06_validacion_anidada.png")
    return {"resumen": resumen, "por_eventos": por_ev, "hindcast": hind, "control": ctrl}


# ================================================================ PASO 7a: cuánta anticipación ofrece la señal (P7)
def anticipacion():
    df, est, ev = preparar()
    feats = utils.variables_propuesta()
    flag = {}
    if "tiene_precursor_sintetico" in ev.columns:
        flag = {(r["celda_id"], r["mes"]): r["tiene_precursor_sintetico"] for _, r in ev.iterrows()}
    filas = []
    for h in config.HORIZONTES_ANTICIPACION:
        tr, te = utils.particion_temporal(df, h)
        y = df[f"y_h{h}"].to_numpy()
        me = utils.mes_etiqueta(df, h)
        rf = utils.entrenar_rf(df.loc[tr, feats], y[tr], 0)
        sc = rf.predict_proba(df.loc[te, feats])[:, 1]
        m = utils.metricas(y[te], sc, utils.umbral_f1(y[tr], utils.puntaje_oob(rf)))
        m.update(utils.alerta_mensual(me[te], y[te], sc))
        fila = {"horizonte_meses": h, "eventos": m["eventos"], "AUC_PR": m["AUC_PR"], "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"]}
        if flag:
            al = _marca_alerta(me[te], sc)
            d = df.loc[te, ["celda_id"]].assign(mes=me[te].to_numpy(), y=y[te], al=al)
            pos = d[d["y"] == 1]
            for etiqueta, valor in (("con_precursor", True), ("sin_precursor", False)):
                sel = pos[[flag.get((c, m_)) is valor for c, m_ in zip(pos["celda_id"], pos["mes"])]]
                fila[f"sens_{etiqueta}"] = sel["al"].mean() if len(sel) else np.nan
        filas.append(fila)
    t = pd.DataFrame(filas).round(3)
    guardar_tabla(t, "07a_anticipacion.csv")
    fig, a = plt.subplots(figsize=(6.5, 4))
    a.plot(t["horizonte_meses"], t["sens_topk"], "o-", color="#1b6f7f", label="todos los eventos")
    for c, col in (("sens_con_precursor", "#c06a1c"), ("sens_sin_precursor", "#777777")):
        if c in t:
            a.plot(t["horizonte_meses"], t[c], "s--", color=col, label=c.replace("sens_", "").replace("_", " ") + " (si el inventario lo indica)")
    a.axhline(config.K_ALERTA_PCT / 100, color="gray", ls=":", label="azar")
    a.set(xlabel="Meses de anticipación", ylabel=f"Eventos detectados (alerta del {config.K_ALERTA_PCT} %)", title="¿Cuánta anticipación ofrece la señal?")
    a.set_xticks(t["horizonte_meses"])
    a.legend(fontsize=8)
    fig.tight_layout()
    utils.guardar_figura(fig, "07a_anticipacion.png")
    return t


# ================================================================ PASO 7b: modelo exploratorio con memoria temporal (aproximación a LSTM)
def modelo_exploratorio(rezagos=3, razon_negativos=20):
    """Perceptrón multicapa que recibe los últimos meses de cada variable (ventana de rezagos).

    Es una APROXIMACIÓN barata al modelo recurrente del informe (LSTM o CNN-LSTM). Para una LSTM real use PyTorch con
    las mismas variables y esta misma validación.
    """
    df, ev, h, tr, te, y, me = _datos_horizonte()
    feats = utils.variables_propuesta()
    dinam = [c for c in feats if c not in ("pendiente", "altitud")]
    X = df[["celda_id"] + feats].copy()
    for k in range(1, rezagos):
        lag = df.groupby("celda_id")[dinam].shift(k)
        lag.columns = [f"{c}_rez{k}" for c in dinam]
        X = pd.concat([X, lag], axis=1)
    X = X.drop(columns="celda_id")
    rng = np.random.default_rng(0)
    pos, neg = np.where(tr & (y == 1))[0], np.where(tr & (y == 0))[0]
    neg = rng.choice(neg, size=min(len(neg), razon_negativos * len(pos)), replace=False)      # se balancea SOLO el entrenamiento
    idx = np.concatenate([pos, neg])
    mlp = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, validation_fraction=0.15, max_iter=300, random_state=0))
    mlp.fit(X.iloc[idx], y[idx])
    sc_m = mlp.predict_proba(X[te])[:, 1]
    rf = utils.entrenar_rf(df.loc[tr, feats], y[tr], 0)
    sc_r = rf.predict_proba(df.loc[te, feats])[:, 1]
    filas = []
    for nombre, sc in (("Random Forest (propuesta)", sc_r), (f"Perceptrón con {rezagos} meses de memoria (exploratorio)", sc_m)):
        m = utils.metricas(y[te], sc, 0.5)
        m.update(utils.alerta_mensual(me[te], y[te], sc))
        filas.append({"modelo": nombre, "AUC_ROC": m["AUC_ROC"], "AUC_PR": m["AUC_PR"], "sens_topk": m["sens_topk"], "ganancia_azar": m["ganancia_azar"]})
    t = pd.DataFrame(filas).round(3)
    guardar_tabla(t, "07b_modelo_exploratorio.csv")
    return t
