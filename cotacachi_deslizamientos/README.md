# Predicción de deslizamientos en el cantón Cotacachi con Sentinel-1 y Sentinel-2

Versión limpia del proyecto: **solo trabaja con datos reales** del cantón Cotacachi (Imbabura, Ecuador).
Se quitaron los datos sintéticos, el generador del demo y los resultados de ejemplo.

Se predice si habrá un deslizamiento en cada celda y mes con **Random Forest**, usando **NDVI, NDMI y BSI** de
Sentinel-2 como variables principales y **Sentinel-1, relieve y lluvia** como complementarias, con **validación anidada**.

## Qué trae

* `datos/area/Cotacachi.shp`: el **polígono del cantón** (INEC vía geoBoundaries, ~1 687 km²) y sus 9 parroquias.
  Earth Engine lo usa directamente (`ASSET_AREA = None` en `config.py`); no hace falta subir un asset.
* `01b_mapa_deslizamientos.py`: **mapa de calor** del polígono — amarillo donde hubo pocos deslizamientos y **rojo donde
  han ocurrido más** — con los puntos del inventario, los límites de parroquia y un conteo por parroquia.

## Inventario incluido (`datos/real/eventos.csv`)

49 eventos (deslizamientos, aluviones y una caída de rocas) armados a partir de informes públicos de la Secretaría Nacional
de Gestión de Riesgos (SNGRE) y noticias. Cada fila trae `tipo`, `parroquia`, `sector`, `precision_ubicacion` y `fuente` (enlace).

| Año | Eventos | Origen |
| --- | --- | --- |
| 2020 | 1 | caída de rocas en el volcán Cotacachi (19 sep.) |
| 2023 | 41 | aluvión en Balsapamba (6 abr.) y 40 tramos afectados en Intag (19 dic., reporte SNGRE No. 0720) |
| 2024 | 1 | García Moreno, vía Otavalo-Selva Alegre km 89 (5 ene.) |
| 2025 | 4 | García Moreno (2 feb.), Plaza Gutiérrez (18 y 19 feb.), El Cercado-Sagrario (sin fecha) |
| 2026 | 2 | Apuela (31 ene.), Vacas Galindo (8 mar.) |

**Limitaciones importantes**
* La ubicación es el **centro de la parroquia** (no el punto exacto): los informes no traen coordenadas. Por eso el mapa de calor
  usa un suavizado de 4 km y la malla del modelo es de 1 km.
* Faltan muchos eventos: los informes de la SNGRE cuentan, por ejemplo, 39 deslizamientos en Cotacachi en 2025 y 18 hasta abril
  de 2026, pero solo describen unos pocos con lugar y fecha. 2019, 2021 y 2022 no tienen ningún evento ubicado.
* El modelo se entrena con 2019-2024 (casi todo es diciembre de 2023) y se prueba con 2025-2026 (unos 4-5 eventos):
  **las métricas serán muy inestables**. Sirve para comprobar que el flujo funciona, no como resultado final.
* Para mejorarlo, pida a la SNGRE la base de eventos peligrosos de Cotacachi (trámite en gob.ec, gratuito) y reemplace el archivo.

## Pasos

| Script | Qué hace | Necesita |
| --- | --- | --- |
| `00_preparar_eventos.py` | Convierte un inventario descargado (p. ej. NASA COOLR) en `eventos.csv`, solo con lo que cae en Cotacachi | un CSV con fecha, lat, lon |
| `01_area_estudio.py` | Mide el cantón y dibuja el polígono con sus parroquias (`--ee` agrega altitud y escenas) | el shapefile (incluido) |
| `01b_mapa_deslizamientos.py` | **Mapa de calor de deslizamientos dentro del polígono** y tabla por parroquia | `datos/real/eventos.csv` |
| `02_ee_exportar_panel.py` | Exporta desde Earth Engine el panel celda × mes y las variables estáticas | cuenta de Earth Engine |
| `02b_ee_exportar_lluvia.py` | Exporta solo la lluvia en ventanas de 1 a 7 días (minutos, no horas) | cuenta de Earth Engine |
| `03_construir_variables.py` | Variables (valor, cambio, anomalía, tendencia) y etiquetas | panel + eventos |
| `04_modelo_y_lineas_base.py` | Random Forest frente a cuatro líneas base; importancia | paso 3 |
| `05_ablacion.py` | ¿Cada grupo de variables mejora el resultado? | paso 3 |
| `06_validacion_anidada.py` | Cinco esquemas de validación y control independiente | paso 3 |
| `07_anticipacion_y_exploratorio.py` | Anticipación a 1, 2 y 3 meses; modelo exploratorio | paso 3 |
| `08_mapas.py` | Mapas por celda de índices y riesgo; pendiente por rangos de 5° (08e) y lluvia en ventanas de 1 a 7 días (08f) | paso 3 (08f completo: paso 2b) |
| `09_relieve_y_acercamientos.py` | Imágenes nuevas: el cantón en relieve (09a), en 3D (09b) y acercamientos a celdas empinadas (09c) y al inventario (09d) | Earth Engine; `contextily` para la imagen de alta resolución |
| `ejecutar.py` | Corre todo en orden (si aún no hay panel, solo los pasos 1 y 1b) | |

También puede usar el cuaderno `P_imagenes_cotacachi.ipynb`. Los parámetros se cambian **solo** en `config.py`.

## Cómo empezar

```
pip install -r requirements.txt
```

1. Ponga su inventario en `datos/real/eventos.csv` con las columnas `fecha`, `lon`, `lat` (hay una plantilla vacía),
   o conviértalo con `python 00_preparar_eventos.py archivo_descargado.csv` (reconoce `event_date`, `latitude`, `longitude`, etc.).
2. `python 01b_mapa_deslizamientos.py` → `resultados/01b_mapa_calor_deslizamientos.png` y
   `resultados/01b_deslizamientos_por_parroquia.csv`. El suavizado se ajusta con `CALOR_RADIO_KM` en `config.py`
   (más pequeño = manchas más finas). Los puntos que caen fuera del cantón se descartan y se avisa cuántos.
3. `python 02_ee_exportar_panel.py`. Descargue los CSV de Google Drive a `datos/real/`.
4. `python ejecutar.py` (o los pasos 3 a 8 uno por uno).
5. Ya está configurado `VENTANA_KM = None` (cantón completo) y `CELDA_M = 1000`: con una ventana de 10 km casi
   todos los eventos quedarían fuera. Si Earth Engine tarda demasiado, exporte por años (ya lo hace) y tenga paciencia.

## Cómo leer los resultados

* **Mapa de calor (1b):** la densidad es deslizamientos por km², suavizada con un núcleo gaussiano. El color muestra
  dónde se **concentran los registros**; si el inventario se levantó sobre todo junto a las vías, el mapa también lo reflejará.
  La tabla por parroquia da el conteo y la tasa por 100 km² (útil porque García Moreno es mucho más grande que las demás).
* **AUC-PR** es la métrica principal con eventos raros: el azar da la proporción de eventos, no 0.5.
* **Ganancia sobre el azar** = sensibilidad con alerta del 10 % dividida entre 0.10. Con 1 el modelo no supera al azar.
* **Esquema 0 (aleatorio) frente a los demás** muestra cuánto sobreestima una división al azar (pregunta P4).

Antes de confiar en un resultado, revise cuántos eventos con fecha y ubicación hay en el periodo de prueba, el sesgo
del inventario hacia las vías, y que la huella independiente no se confunda con cultivos o quemas.
El código de Earth Engine se escribió con la documentación; pruébelo primero con `VENTANA_KM = 10`.

## Figuras para el artículo (inglés, 300 dpi)
* `config.py`: `IDIOMA_FIGURAS = "en"`, `DPI_FIGURAS = 300`, `FIGURAS_SIN_TITULO = True` (ponga `"es"` para volver al español).
* `cartografia.py` agrega a cada mapa la flecha del norte, la barra de escala y el sistema de coordenadas, y traduce los textos.
* `10_figuras_articulo.py` genera en `resultados/articulo/` el mapa de ubicación, la figura de resultados y la de pendiente y lluvia (no usa Earth Engine).
* Paso 8 agrega `08g_indice_dinamico_meses.png` (evolución mensual del índice) y `08h_clases_indice.csv` (estadísticas por clase del índice).
