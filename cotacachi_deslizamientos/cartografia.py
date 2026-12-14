"""Acabado de las figuras antes de guardarlas: idioma, resolución y elementos cartográficos.

Lo usan utils.guardar_figura (pasos 3 a 8) y relieve._guardar (paso 9). Se controla con config.py:

    IDIOMA_FIGURAS = "en"      # "es" = español (como antes) | "en" = inglés, para el artículo
    DPI_FIGURAS = 300          # resolución de los PNG (las revistas piden 300 dpi o más)
    FIGURAS_SIN_TITULO = True  # quita el título general (el texto va en la leyenda de la figura del artículo)

Cada mapa se marca con marcar_mapa(ax). Al guardar se le agregan la flecha del norte, la barra de escala
y el sistema de coordenadas. Solo depende de config, numpy y matplotlib.
"""
import re

import numpy as np
from matplotlib.text import Text

import config

IDIOMA = getattr(config, "IDIOMA_FIGURAS", "es")
DPI = getattr(config, "DPI_FIGURAS", 300)
SIN_TITULO = getattr(config, "FIGURAS_SIN_TITULO", False)
SRC_GEOGRAFICO = "WGS 84 (EPSG:4326)"


# ================================================================ elementos cartográficos
def marcar_mapa(ax, lat0=None, crs=SRC_GEOGRAFICO, escala=True, norte=True, mostrar_crs=True, mercator_lat=None):
    """Marca un eje como mapa. Por defecto en grados (lon/lat); con mercator_lat, en metros de Web Mercator (EPSG:3857).
    Los elementos se dibujan al guardar, con los límites finales del eje."""
    if mercator_lat is not None and crs == SRC_GEOGRAFICO:
        crs = "WGS 84 / Pseudo-Mercator (EPSG:3857)"
    ax._mapa = {"lat0": lat0, "crs": crs, "escala": escala, "norte": norte, "crs_txt": mostrar_crs, "hecho": False,
                "mercator_lat": mercator_lat}
    return ax


def _largo_bonito(km):
    for v in (0.5, 1, 2, 5, 10, 20, 50):
        if v >= km:
            return v
    return 50


def _elementos(ax, info):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat0 = info["lat0"] if info["lat0"] is not None else (y0 + y1) / 2
    if info.get("mercator_lat") is not None:
        km_por_grado = np.cos(np.radians(info["mercator_lat"])) / 1000     # km reales por metro de Mercator
    else:
        km_por_grado = 111.32 * np.cos(np.radians(lat0))                   # km por grado de longitud
    ancho_km = abs(x1 - x0) * km_por_grado
    caja = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.75)
    if info["escala"] and ancho_km > 0:
        L = _largo_bonito(ancho_km * 0.18)
        dx = L / km_por_grado
        xa = x1 - 0.04 * (x1 - x0) - dx
        ya = y0 + 0.08 * (y1 - y0)
        ax.plot([xa, xa + dx], [ya, ya], color="black", lw=5.5, solid_capstyle="butt", zorder=20)       # borde
        ax.plot([xa + dx / 2, xa + dx - dx * 0.004], [ya, ya], color="white", lw=3.6, solid_capstyle="butt", zorder=21)
        ax.text(xa + dx / 2, ya + 0.025 * (y1 - y0), f"{L:g} km", ha="center", va="bottom", fontsize=7.5,
                zorder=21, bbox=caja)
    if info["norte"]:
        ax.annotate("N", xy=(0.95, 0.97), xytext=(0.95, 0.86), xycoords="axes fraction", textcoords="axes fraction",
                    ha="center", va="center", fontsize=10, weight="bold", zorder=21,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4), bbox=caja)
    if info["crs_txt"]:
        ax.text(0.99, 0.012, info["crs"], transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                color="#222222", zorder=21, bbox=caja)
    info["hecho"] = True


def agregar_elementos(fig):
    for ax in fig.axes:
        info = getattr(ax, "_mapa", None)
        if info and not info["hecho"] and getattr(ax, "name", "") != "3d":
            _elementos(ax, info)


# ================================================================ traducción al inglés
# Orden: frases largas primero, palabras sueltas al final. Los nombres de lugares no se traducen.
_GLOSARIO = [
    # títulos y leyendas de los mapas
    (r"Cantón Cotacachi: dónde han ocurrido más deslizamientos \((\d+) eventos, (\S+) a (\S+)\)",
     r"Cotacachi canton: landslide density (\1 events, \2 to \3)"),
    (r"Cantón Cotacachi: dónde han ocurrido más deslizamientos \((\d+) eventos\)", r"Cotacachi canton: landslide density (\1 events)"),
    (r"densidad de deslizamientos por km² \(suavizado de (\S+) km\) · amarillo = pocos, rojo = muchos",
     r"Landslide density per km² (Gaussian kernel, \1 km) · yellow = few, red = many"),
    (r"Deslizamientos por parroquia", "Landslides per parish"),
    (r"deslizamientos? del inventario", "inventory landslides"),
    (r"Cantón Cotacachi", "Cotacachi canton"),
    (r"¿Dónde se ven más los índices\? Mes", "Index anomalies, month"),
    (r"Pérdida de humedad de la vegetación", "Loss of vegetation moisture"),
    (r"Pérdida de vegetación alrededor del deslizamiento", "Vegetation loss around landslide"),
    (r"Pérdida de vegetación", "Vegetation loss"),
    (r"Pérdida de humedad", "Moisture loss"),
    (r"Suelo expuesto", "Exposed soil"),
    (r": anomalía de", ": anomaly for"),
    (r"\(rojo = más cambio respecto a lo normal del mes; gris = sin dato por nubes\)",
     "(red = larger departure from the monthly normal; grey = no data, clouds)"),
    (r"Pendiente del terreno \(grados\)", "Terrain slope (degrees)"),
    (r"Riesgo del modelo para (\S+) \(calculado con los datos hasta (\S+)\)", r"Model risk for \1 (computed with data up to \2)"),
    (r"Cuadros negros: el (\d+) % de celdas con más riesgo\. Deslizamientos en alerta: (\d+) de (\d+)",
     r"Black squares: top \1 % of cells by risk. Landslides inside the alert: \2 of \3"),
    (r"percentil del puntaje \(100 = mayor riesgo\)", "Score percentile (100 = highest risk)"),
    (r"Riesgo promedio del periodo de prueba y deslizamientos ocurridos", "Mean risk over the test period and observed landslides"),
    (r"(\d+) de (\d+) caen en el (\d+) % de celdas con mayor riesgo promedio", r"\1 of \2 fall in the top \3 % of cells by mean risk"),
    (r"Mes del deslizamiento", "Landslide month"),
    (r"Índice dinámico mes a mes \(percentil del riesgo del modelo\); puntos = deslizamientos de ese mes",
     "Dynamic index month by month (percentile of model risk); dots = landslides of that month"),
    (r"Riesgo para (\S+)", r"Risk for \1"),
    (r"probabilidad media del modelo", "Mean model probability"),
    (r"([+-]\d+) meses", r"\1 months"),
    (r"\(círculo negro\)\.", "(black circle)."),
    (r"pendiente media de la celda \(grados\)", "Mean cell slope (degrees)"),
    (r"Pendiente por rangos: en color las celdas de cada rango, en gris el resto; puntos negros = deslizamientos",
     "Slope classes: cells of each class in colour, others in grey; black dots = landslides"),
    (r"(\d+) celdas \((\d+) %\)\n(\d+) deslizamientos", r"\1 cells (\2 %)\n\3 landslides"),
    (r"Lluvia acumulada que termina el (\S+), según la ventana \(CHIRPS, celdas de ~5 km\); ",
     r"Accumulated rainfall ending on \1 by window (CHIRPS, ~5 km cells); "),
    (r"puntos = deslizamientos de", "dots = landslides of"),
    (r"(\d+) días? \(72 h\)", r"\1 days (72 h)"),
    (r"\b1 día\b", "1 day"),
    (r"(\d+) días", r"\1 days"),
    (r": media (\d+) mm, máx\. (\d+) mm", r": mean \1 mm, max. \2 mm"),
    # relieve y acercamientos
    (r"Cotacachi en relieve: Sentinel-2 \(meses (\d+)–(\d+), sin nubes\) con sombreado SRTM \(exageración ×(\S+)\)",
     r"Cotacachi in relief: cloud-free Sentinel-2 (months \1–\2) with SRTM hillshade (×\3 exaggeration)"),
    (r"celdas de 1 km con pendiente media ≥ (\d+)° \((\d+)\)", r"1 km cells with mean slope ≥ \1° (\2)"),
    (r"acercamientos a celdas empinadas \(09c\)", "close-ups of steep cells"),
    (r"Cotacachi en 3D: relieve SRTM \(exageración vertical ×(\S+)\) con la imagen Sentinel-2 encima\. Altitud de (\d+) a (\d+) m",
     r"Cotacachi in 3D: SRTM relief (×\1 vertical exaggeration) draped with Sentinel-2. Elevation \2 to \3 m"),
    (r"Acercamientos a las celdas más empinadas", "Close-ups of the steepest cells"),
    (r"Acercamientos a los puntos del inventario \(centro de parroquia, no el punto exacto\)",
     "Close-ups of inventory points (parish centre, not the exact site)"),
    (r"Acercamientos a puntos elegidos", "Close-ups of selected points"),
    (r"recuadros de (\S+) × (\S+) km; cuadro celeste = celda de (\S+) km", r"\1 × \2 km tiles; cyan square = \3 km cell"),
    (r"Celda empinada", "Steep cell"),
    (r"pendiente media (\d+)°, altitud (\d+) m", r"mean slope \1°, elevation \2 m"),
    (r"evento\(s\) del inventario · ubicación aprox\.:", "inventory event(s) · approx. location:"),
    (r"Imagen: Esri, Maxar, Earthstar Geographics", "Imagery: Esri, Maxar, Earthstar Geographics"),
    (r"Sentinel-2 \(10 m\) \+ relieve SRTM", "Sentinel-2 (10 m) + SRTM relief"),
    (r"Sin imagen", "No image"),
    # gráficos de resultados (pasos 3 a 7)
    (r"Con dato en el mes \(tras la máscara de nubes\)", "Valid in the month (after cloud masking)"),
    (r"Tras rellenar con el pasado \(hasta (\d+) meses\)", r"After forward fill (up to \1 months)"),
    (r"% de celdas con NDVI", "% of cells with NDVI"),
    (r"Cobertura de datos ópticos: la nubosidad deja huecos", "Optical data coverage: clouds leave gaps"),
    (r"celdas con deslizamiento \((\d+)\)", r"cells with a landslide (\1)"),
    (r"celdas elegidas al azar", "randomly chosen cells"),
    (r"Meses respecto al deslizamiento \(0 = mes del evento\)", "Months relative to the landslide (0 = event month)"),
    (r"Anomalía z del NDVI", "NDVI z-anomaly"),
    (r"¿Hay una señal antes del deslizamiento\?", "Is there a signal before the landslide?"),
    (r"Curvas de precisión-sensibilidad \(periodo de prueba\)", "Precision–recall curves (test period)"),
    (r"Deslizamientos detectados con alerta del (\d+) % de celdas", r"Landslides detected with a \1 % cell alert"),
    (r"Detección con alerta mensual \(la línea punteada es el azar\)", "Detection with a monthly alert (dotted line = chance)"),
    (r"Caída del AUC-PR al barajar la variable", "Drop in AUC-PR when the variable is permuted"),
    (r"Importancia por permutación \(Random Forest, prueba\)", "Permutation importance (Random Forest, test)"),
    (r"azar \(prevalencia\)", "chance (prevalence)"),
    (r"AUC-PR en el periodo de prueba \(media y desviación de las repeticiones\)", "Test-period AUC-PR (mean and SD over seeds)"),
    (r"Ablación: ¿cada grupo de variables mejora el resultado\?", "Ablation: does each variable group improve the result?"),
    (r"Ganancia sobre el azar \(1 = igual al azar\)", "Gain over chance (1 = chance)"),
    (r"Mismo modelo, distintos esquemas de validación", "Same model, different validation schemes"),
    (r"Año predicho \(entrenando solo con los años anteriores\)", "Predicted year (trained only on earlier years)"),
    (r"Eventos detectados \(alerta del (\d+) %\)", r"Events detected (\1 % alert)"),
    (r"Retrospectiva: ¿acertó cada año\?", "Hindcast: was each year detected?"),
    (r"Meses de anticipación", "Lead time (months)"),
    (r"¿Cuánta anticipación ofrece la señal\?", "How much lead time does the signal give?"),
    (r"todos los eventos", "all events"),
    (r"\(si el inventario lo indica\)", "(if the inventory says so)"),
    (r"0\. Aleatoria 70/30 \(solo referencia\)", "0. Random 70/30 (reference only)"),
    (r"1\. Temporal \(entrenar antes, probar después\)", "1. Temporal (train before, test after)"),
    (r"2\. Espacial \(dejar bloques de celdas fuera\)", "2. Spatial (held-out cell blocks)"),
    (r"3\. Por eventos \(se retiene cada mes con evento\)", "3. By events (each event month held out)"),
    (r"4\. Retrospectiva \(hindcast, años de prueba\)", "4. Hindcast (test years)"),
    (r"Base 1: diferencia NDVI de dos fechas", "Baseline 1: two-date NDVI difference"),
    (r"Base 2a: razón de frecuencia", "Baseline 2a: frequency ratio"),
    (r"Base 2b: regresión logística", "Baseline 2b: logistic regression"),
    (r"Base 3: umbral de lluvia", "Baseline 3: rainfall threshold"),
    (r"Random Forest \(propuesta\)", "Random Forest (proposed)"),
    (r"Perceptrón con (\d+) meses de memoria \(exploratorio\)", r"Perceptron with \1-month memory (exploratory)"),
    (r"Inventario de deslizamientos", "Landslide inventory"),
    (r"Huella independiente", "Independent footprint"),
    (r"lluvia_(\d+)(d|h)\b", r"rain_\1\2"),
    # palabras sueltas
    (r"\bSensibilidad\b", "Recall"),
    (r"\bPrecisión\b", "Precision"),
    (r"\bdeslizamientos\b", "landslides"),
    (r"\bdeslizamiento\b", "landslide"),
    (r"\blongitud\b", "Longitude"),
    (r"\blatitud\b", "Latitude"),
    (r"\bcentroide\b", "centroid"),
    (r"\bgrados\b", "degrees"),
    (r"\bazar\b", "chance"),
    (r"\bceldas\b", "cells"),
    (r"\beventos\b", "events"),
    (r"\bmeses\b", "months"),
    (r"\bMes\b", "Month"),
    (r"\bmes\b", "month"),
    (r" a (\d{4}-\d{2})", r" to \1"),
]
_GLOSARIO = [(re.compile(a), b) for a, b in _GLOSARIO]
_ESPANOL = re.compile(r"[áéíóúñ¿¡]|\b(de|del|las|los|con|sin|por|para|celda|lluvia|pendiente|riesgo)\b", re.I)


def traducir_texto(s):
    if not s or IDIOMA != "en":
        return s
    for patron, reemplazo in _GLOSARIO:
        s = patron.sub(reemplazo, s)
    return s


def _traducir_ejes_categoricos(ax):
    for eje, fijar in ((ax.xaxis, ax.set_xticks), (ax.yaxis, ax.set_yticks)):
        etiquetas = [t.get_text() for t in eje.get_ticklabels()]
        if any(re.search(r"[A-Za-zÁ-ú]", e or "") for e in etiquetas):
            nuevas = [traducir_texto(e) for e in etiquetas]
            if nuevas != etiquetas:
                fijar(eje.get_ticklocs())
                eje.set_ticklabels(nuevas)


def traducir_figura(fig):
    """Traduce todos los textos de la figura (títulos, ejes, leyendas, anotaciones, barras de color)."""
    if IDIOMA != "en":
        return []
    fig.canvas.draw()
    for ax in fig.axes:
        _traducir_ejes_categoricos(ax)
    pendientes = []
    for t in fig.findobj(Text):
        s = t.get_text()
        n = traducir_texto(s)
        if n != s:
            t.set_text(n)
        if n and _ESPANOL.search(n) and not t.get_gid() == "nombre_propio":
            pendientes.append(n)
    return pendientes


# ================================================================ punto único de entrada
def preparar(fig):
    """Llamar justo antes de fig.savefig(...)."""
    if SIN_TITULO:
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle.set_text("")
        mapas_ = [a for a in fig.axes if getattr(a, "_mapa", None)]
        if len(mapas_) == 1:
            mapas_[0].set_title("")
    agregar_elementos(fig)
    pendientes = traducir_figura(fig)
    lugares = ("Cotacachi", "Cuellaje", "Apuela", "García", "Peñaherrera", "Gutiérrez", "Vacas", "Imantag", "Quiroga",
               "Galindo", "Moreno", "Plaza", "Sagrario", "Francisco", "urbano", "Intag")
    pendientes = [p for p in pendientes if not any(l in p for l in lugares)]
    if pendientes:
        print("   aviso: textos sin traducir ->", "; ".join(sorted(set(pendientes)))[:400])
    return fig
