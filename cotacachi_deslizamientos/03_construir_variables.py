"""PASO 3 - Construye las variables (valor, cambio, anomalía, tendencia), las etiquetas y la huella independiente.

Entrada : datos/real -> panel_celdas*.csv, estaticas_celdas.csv, eventos.csv
Salida  : resultados/03a_cobertura_datos.png, 03b_precursor_ejemplo.png y 03_resumen_variables.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analisis
import config
import utils

df, est, ev = analisis.preparar()
panel, _, _ = utils.cargar_todo()
print(f"Tabla de variables: {len(df):,} filas (celda x mes), {df['celda_id'].nunique()} celdas, {df['fecha'].nunique()} meses")
print(f"Eventos del inventario asignados a celdas: {len(ev)}")
for h in sorted(set(config.HORIZONTES_ANTICIPACION + [config.HORIZONTE_MESES])):
    print(f"   etiqueta y_h{h}: {int(df[f'y_h{h}'].sum())} eventos; huella independiente: {int(np.nansum(df[f'huella_h{h}']))} marcas")

resumen = df.drop(columns=["fecha", "celda_id"]).describe().T[["count", "mean", "std", "min", "max"]].round(3)
resumen["faltantes_%"] = (100 * (1 - resumen["count"] / len(df))).round(1)
analisis.guardar_tabla(resumen.reset_index().rename(columns={"index": "variable"}), "03_resumen_variables.csv")

# --- cobertura de datos ópticos por mes, antes y después de rellenar con el pasado
cruda = panel.groupby("fecha")["NDVI"].apply(lambda s: s.notna().mean())
llena = df.groupby("fecha")["NDVI_valor"].apply(lambda s: s.notna().mean())
fig, a = plt.subplots(figsize=(11, 3.6))
a.plot(cruda.index, 100 * cruda, color="#777777", label="Con dato en el mes (tras la máscara de nubes)")
a.plot(llena.index, 100 * llena, color="#1b6f7f", label=f"Tras rellenar con el pasado (hasta {config.RELLENO_MAX_MESES} meses)")
a.set(ylabel="% de celdas con NDVI", title="Cobertura de datos ópticos: la nubosidad deja huecos")
a.legend(loc="lower left", fontsize=8)
fig.tight_layout()
utils.guardar_figura(fig, "03a_cobertura_datos.png")

# --- señal previa: anomalía del NDVI alrededor del deslizamiento frente a celdas sin evento
z = df.pivot(index="fecha", columns="celda_id", values="NDVI_anomalia")
rez = list(range(-6, 4))
def perfil(pares):
    filas = []
    for celda, mes in pares:
        if celda in z.columns and mes in z.index:
            i = z.index.get_loc(mes)
            filas.append([z.iloc[i + r, z.columns.get_loc(celda)] if 0 <= i + r < len(z) else np.nan for r in rez])
    if not filas:
        return np.full(len(rez), np.nan)
    return np.nanmean(np.array(filas, dtype=float), axis=0)
rng = np.random.default_rng(0)
pares_ev = list(zip(ev["celda_id"], ev["mes"]))
pares_ctl = [(rng.choice(z.columns), rng.choice(z.index[8:-4])) for _ in range(1500)]
fig, a = plt.subplots(figsize=(7.5, 4))
a.plot(rez, perfil(pares_ev), "o-", color="#c06a1c", label=f"celdas con deslizamiento ({len(pares_ev)})")
a.plot(rez, perfil(pares_ctl), "s--", color="#777777", label="celdas elegidas al azar")
a.axvline(0, color="k", lw=0.8)
a.set(xlabel="Meses respecto al deslizamiento (0 = mes del evento)", ylabel="Anomalía z del NDVI", title="¿Hay una señal antes del deslizamiento?")
a.legend(fontsize=8)
fig.tight_layout()
utils.guardar_figura(fig, "03b_precursor_ejemplo.png")
