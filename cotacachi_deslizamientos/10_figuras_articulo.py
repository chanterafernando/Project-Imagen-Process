"""Paso 10. Figuras del artículo (inglés, 300 dpi, con norte, escala y sistema de coordenadas).

No usa Earth Engine ni scikit-learn: lee el polígono, el inventario y las tablas que ya generaron los pasos 4, 6 y 8.
Guarda en resultados/articulo/ un PNG (300 dpi) y un PDF de cada figura:

  fig_study_area      ubicación en Sudamérica + cantón, parroquias e inventario
  fig_results_poc     (a) modelo frente a líneas base en la prueba 2025-2026; (b) mismo modelo con cinco validaciones
  fig_slope_rainfall  (a) clases de pendiente: % del cantón y deslizamientos; (b) ventanas de lluvia: lluvia media y AUC-ROC

Uso:  python 10_figuras_articulo.py          (o desde el cuaderno: runpy.run_path("10_figuras_articulo.py"))
El mapa de calor del inventario sale del paso 1b (01b_mapa_calor_deslizamientos.png), ya en inglés con config.IDIOMA_FIGURAS.
Para el resto de mapas (08b, 09a-09d) vuelva a correr los pasos 8 y 9: salen en inglés y a 300 dpi con norte y escala.
"""
import sys

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cartografia
import config

RES = config.RAIZ / "resultados"
SALIDA = RES / "articulo"
AZUL, NARANJA, GRIS, ROJO = "#1b6f7f", "#c06a1c", "#9a9a9a", "#b8322a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _guardar(fig, nombre):
    SALIDA.mkdir(parents=True, exist_ok=True)
    cartografia.preparar(fig)
    fig.savefig(SALIDA / f"{nombre}.png", dpi=cartografia.DPI, bbox_inches="tight")
    fig.savefig(SALIDA / f"{nombre}.pdf", bbox_inches="tight")
    print("   figura guardada:", f"resultados/articulo/{nombre}.png (+ .pdf)")
    plt.close(fig)


def _leer(nombre):
    ruta = RES / nombre
    if not ruta.exists():
        print(f"   falta {ruta.name}: corra antes el paso que lo genera")
        return None
    return pd.read_csv(ruta, encoding="utf-8-sig")


def _tr(s):
    return cartografia.traducir_texto(str(s))


# ================================================================ figura 1: área de estudio
def fig_area_estudio():
    canton = gpd.read_file(config.RUTA_SHP).to_crs(4326)
    par = gpd.read_file(config.RUTA_PARROQUIAS).to_crs(4326) if config.RUTA_PARROQUIAS.exists() else None
    ev = pd.read_csv(config.RUTA_EVENTOS)
    sud = config.RAIZ / "datos" / "area" / "Sudamerica_NaturalEarth.geojson"
    x0, y0, x1, y1 = canton.total_bounds
    lat0 = (y0 + y1) / 2
    area = canton.to_crs(config.EPSG_CELDA).area.sum() / 1e6

    fig = plt.figure(figsize=(10, 5.2))
    ax = fig.add_axes([0.37, 0.08, 0.62, 0.86])
    canton.plot(ax=ax, facecolor="#e7efe0", edgecolor="#1f1f1f", linewidth=1.4)
    if par is not None:
        par.boundary.plot(ax=ax, color="#5a6b52", linewidth=0.6, linestyle="--")
        for _, r in par.iterrows():
            pt = r.geometry.representative_point()
            t = ax.annotate(r["parroquia"], (pt.x, pt.y), xytext=(0, 7), textcoords="offset points", fontsize=7,
                            ha="center", va="bottom", color="#243024")
            t.set_gid("nombre_propio")
    n_sit = ev.groupby(["lon", "lat"]).size().reset_index(name="n")
    ax.scatter(n_sit["lon"], n_sit["lat"], s=18 + 10 * n_sit["n"], facecolor=ROJO, edgecolor="white", linewidth=0.7,
               alpha=0.9, zorder=5, label=f"Inventory sites (marker size = number of events; total {len(ev)})")
    ax.set_xlim(x0 - 0.02, x1 + 0.02); ax.set_ylim(y0 - 0.02, y1 + 0.03)
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    ax.set_title(f"(b) Cotacachi canton, Imbabura ({area:,.0f} km²)", fontsize=9, loc="left")
    cartografia.marcar_mapa(ax, lat0)

    ub = fig.add_axes([0.03, 0.22, 0.25, 0.66])
    if sud.exists():
        s = gpd.read_file(sud)
        s.plot(ax=ub, facecolor="#f2f2f2", edgecolor="#8a8a8a", linewidth=0.4)
        s[s["name"] == "Ecuador"].plot(ax=ub, facecolor="#cfdcc4", edgecolor="#333333", linewidth=0.6)
    canton.plot(ax=ub, facecolor=ROJO, edgecolor=ROJO, linewidth=1.2)
    ub.set_xlim(-82, -66); ub.set_ylim(-12, 6)
    ub.set_aspect("equal")
    ub.set_xticks([-80, -75, -70]); ub.set_yticks([-10, -5, 0, 5])
    ub.tick_params(labelsize=7)
    ub.set_xlabel(""); ub.set_ylabel("")
    ub.set_title("(a) Location in Ecuador", fontsize=9, loc="left")
    for lab, (lo, la) in {"ECUADOR": (-78.6, -1.6), "COLOMBIA": (-73.5, 3.5), "PERU": (-75.0, -8.5)}.items():
        ub.text(lo, la, lab, fontsize=6.5, ha="center", color="#444444").set_gid("nombre_propio")
    cartografia.marcar_mapa(ub, 0, escala=False, mostrar_crs=False)
    for sp in ub.spines.values():
        sp.set_visible(True)
    fig.text(0.02, 0.06, "Boundaries: INEC via geoBoundaries (canton), INEC 2015 (parishes),\nNatural Earth (countries). "
             "Events: SNGR reports 2020–2026.", fontsize=6.5, color="#444444")
    _guardar(fig, "fig_study_area")


# ================================================================ figura de resultados
def fig_resultados():
    m = _leer("04_modelo_vs_lineas_base.csv")
    v = _leer("06_resumen_validacion.csv")
    if m is None or v is None:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.05, 1]})
    y = np.arange(len(m))[::-1]
    a.barh(y + 0.19, m["AUC_ROC"], height=0.38, color=AZUL, label="AUC-ROC (0.5 = chance)")
    a.barh(y - 0.19, m["ganancia_azar"] / 10, height=0.38, color=NARANJA, label="Gain over chance ÷ 10 (0.1 = chance)")
    for yi, auc, g in zip(y, m["AUC_ROC"], m["ganancia_azar"]):
        a.text(auc + 0.01, yi + 0.19, f"{auc:.2f}", va="center", fontsize=7.5)
        a.text(g / 10 + 0.01, yi - 0.19, f"{g:.1f}", va="center", fontsize=7.5)
    a.axvline(0.5, color=AZUL, ls=":", lw=1); a.axvline(0.1, color=NARANJA, ls=":", lw=1)
    a.set_yticks(y); a.set_yticklabels([_tr(s) for s in m["modelo"]])
    a.set_xlim(0, 1.0)
    n_ev = int(m["eventos"].iloc[0]) if "eventos" in m else 0
    a.set_title(f"(a) Temporal test 2025–2026 ({n_ev} events)", fontsize=9, loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=2, fontsize=7, frameon=False)

    yv = np.arange(len(v))[::-1]
    col = [GRIS if str(s).startswith("0") else AZUL for s in v["esquema"]]
    b.barh(yv, v["ganancia_azar"].fillna(0), color=col)
    for yi, g, n in zip(yv, v["ganancia_azar"].fillna(0), v["eventos"]):
        b.text(g + 0.08, yi, f"{g:.1f}  (n = {int(n)})", va="center", fontsize=7.5)
    b.axvline(1, color="black", ls=":", lw=1)
    b.set_yticks(yv); b.set_yticklabels([_tr(s) for s in v["esquema"]])
    b.set_xlabel("Gain over chance with a 10 % monthly alert (1 = chance)")
    b.set_xlim(0, max(5.5, v["ganancia_azar"].max() * 1.3))
    b.set_title("(b) Random Forest under five validation schemes", fontsize=9, loc="left")
    fig.tight_layout()
    _guardar(fig, "fig_results_poc")


# ================================================================ pendiente y lluvia
def fig_pendiente_lluvia():
    p = _leer("08e_pendiente_rangos.csv")
    ll = _leer("08f_lluvia_ventanas.csv")
    if p is None or ll is None:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(p))
    a.bar(x, p["porcentaje_canton"], color="#c9d3c0", edgecolor="#6d7d63", label="Share of canton cells (%)")
    a.set_xticks(x); a.set_xticklabels([s.replace("-", "–") for s in p["rango_grados"]])
    a.set_xlabel("Mean slope of the 1 km cell (degrees, SRTM)"); a.set_ylabel("Share of cells (%)")
    a2 = a.twinx()
    a2.plot(x, p["deslizamientos"], "o-", color=ROJO, label="Inventory landslides (n)")
    a2.set_ylabel("Landslides (n)", color=ROJO); a2.tick_params(axis="y", colors=ROJO)
    a2.spines["right"].set_visible(True)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, framealpha=0.95)
    a.set_title("(a) Slope classes", fontsize=9, loc="left")

    dias = ll["ventana"].str.extract(r"(\d+)")[0].astype(int)
    b.bar(dias, ll["lluvia_media_mm"], color="#b9cfe0", edgecolor="#4f7896", label="Mean accumulated rainfall (mm)")
    b.set_xlabel("Rainfall window ending on the last day of the month (days, CHIRPS)")
    b.set_ylabel("Mean rainfall (mm)")
    b2 = b.twinx()
    b2.plot(dias, ll["AUC_ROC"], "s-", color=AZUL, label="AUC-ROC of the window alone")
    b2.axhline(0.5, color="black", ls=":", lw=1, label="Chance (0.5)")
    b2.set_ylim(0.3, 0.7); b2.set_ylabel("AUC-ROC", color=AZUL); b2.tick_params(axis="y", colors=AZUL)
    b2.spines["right"].set_visible(True)
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, framealpha=0.95)
    b.set_xticks(dias)
    b.set_title(f"(b) Rainfall windows ({int(ll['eventos'].iloc[0])} labelled cell-months)", fontsize=9, loc="left")
    fig.tight_layout()
    _guardar(fig, "fig_slope_rainfall")


def todos():
    for f in (fig_area_estudio, fig_resultados, fig_pendiente_lluvia):
        try:
            f()
        except Exception as e:                                             # noqa: BLE001
            print(f"   No se pudo hacer {f.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    todos()
