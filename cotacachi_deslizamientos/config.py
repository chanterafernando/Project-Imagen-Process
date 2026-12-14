"""Parámetros del proyecto. Edite solo este archivo.

Diseño: predecir la OCURRENCIA de deslizamientos por celda y mes con Random Forest, usando
NDVI, NDMI y BSI de Sentinel-2 como variables principales y Sentinel-1, relieve y lluvia como
complementarias, y comprobar la fiabilidad con una validación anidada (informe de entrega).
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 1. EARTH ENGINE
PROYECTO_EE = "ee-fernando-ndvi"                            # su proyecto de Google Cloud con Earth Engine
# Área de estudio en Earth Engine:
#   None  -> se usa el polígono local datos/area/Cotacachi.shp (no hace falta subir nada).
#   texto -> la ruta de un asset, por ejemplo "projects/ee-fernando-ndvi/assets/Cotacachi"
#            (puede subir datos/area/Cotacachi_para_EarthEngine.zip como asset).
ASSET_AREA = None
CARPETA_DRIVE = "EarthEngine"                               # carpeta de Google Drive donde se exporta

# ---------------------------------------------------------------- 2. ÁREA, PERIODO Y MALLA
RUTA_SHP = RAIZ / "datos" / "area" / "Cotacachi.shp"        # polígono del cantón Cotacachi (INEC, vía geoBoundaries)
RUTA_PARROQUIAS = RAIZ / "datos" / "area" / "Parroquias_Cotacachi.geojson"   # parroquias (solo para los mapas)
RUTA_EVENTOS = RAIZ / "datos" / "real" / "eventos.csv"      # inventario de deslizamientos: fecha, lon, lat
INICIO = "2019-01-01"
FIN = "2026-10-01"          # exclusivo: llega hasta septiembre de 2026 (93 meses)
VENTANA_KM = None           # None = cantón completo (necesario: los eventos están repartidos en todo Intag). Número = ventana de prueba (km)
CENTRO_VENTANA = None       # (lon, lat) del centro de la ventana; None = centroide del área
CELDA_M = 1000              # tamaño de celda en metros (1 km: ~1 700 celdas; los eventos están ubicados solo a nivel de parroquia)
EPSG_CELDA = "EPSG:32617"   # UTM zona 17 norte
ESCALA_M = 20               # resolución de reducción en metros

# ---------------------------------------------------------------- 3. IMÁGENES Y NUBES (Sentinel-2)
UMBRAL_CLOUD_SCORE = 0.60   # Cloud Score+: píxeles con cs_cdf menor se enmascaran (rango útil 0,50-0,65)
FILTRO_ESCENA_NUBES = 80    # % de nubes de la tesela completa; None para desactivar
RELLENO_MAX_MESES = 2       # un mes sin dato se rellena repitiendo el último valor válido (solo el pasado)
S1_ORBITA = "DESCENDING"    # órbita de Sentinel-1 ("ASCENDING" o "DESCENDING"): use siempre la misma para comparar fechas

# ---------------------------------------------------------------- 4. VARIABLES
INDICES_PRINCIPALES = ["NDVI", "NDMI", "BSI"]     # variables principales (Sentinel-2)
INDICES_EXTENSION = ["MSAVI", "GVMI"]             # conjunto de extensión (se prueban por ablación)
MESES_CAMBIO = 3            # el cambio compara el mes con el promedio de los 3 meses previos
VENTANA_TENDENCIA = 6       # ventana móvil de la tendencia de Theil-Sen (3 a 6 meses)
MIN_VALIDOS = 3             # mínimo de meses con dato dentro de la ventana
LLUVIA_FUENTE = "CHIRPS"    # "CHIRPS" (diaria, ~5 km) o "GPM" (IMERG, 30 min, ~10 km)
LLUVIA_VENTANAS_DIAS = [1, 2, 3, 4, 5, 6, 7]       # ventanas de lluvia que exporta 02b y dibuja el paso 8 (3 = 72 h)
PENDIENTE_RANGOS = [0, 5, 10, 15, 20, 25, 30, 35, 40]   # cortes en grados para el mapa de pendiente por rangos

# ---------------------------------------------------------------- 5. ETIQUETA Y PARTICIÓN TEMPORAL
HORIZONTE_MESES = 1         # se predice si habrá un deslizamiento en la celda en el mes t + HORIZONTE
HORIZONTES_ANTICIPACION = [1, 2, 3]   # para medir cuánta anticipación ofrece la señal (pregunta P7)
ANIO_FIN_ENTRENAMIENTO = 2024         # entrenamiento 2019-2024; prueba 2025-2026
INTERVALO_MESES = 1                   # meses que se dejan entre entrenamiento y prueba

# ---------------------------------------------------------------- 6. MODELO Y EVALUACIÓN
RF_ARBOLES = 300
RF_HOJA_MIN = 5             # mínimo de muestras por hoja
SEMILLAS = [0, 1, 2]        # repeticiones para medir la variabilidad
K_ALERTA_PCT = 10           # se alerta el 10 % de celdas con mayor puntaje cada mes (para sensibilidad y ganancia)
BLOQUE_CELDAS = 4           # lado del bloque espacial (en celdas) para la validación espacial
Z_HUELLA = 2.0              # |z| mínimo del NDVI y del BSI para marcar la huella de perturbación independiente

# ---------------------------------------------------------------- 7. MAPA DE CALOR DE DESLIZAMIENTOS (script 01b)
CALOR_RADIO_KM = 4          # suavizado del mapa de calor (4 km porque los eventos están ubicados a nivel de parroquia)
CALOR_RESOLUCION_M = 150    # tamaño del píxel del mapa de calor

# ---------------------------------------------------------------- 8. FIGURAS (para el artículo)
IDIOMA_FIGURAS = "en"       # "en" = textos en inglés (artículo) | "es" = español
DPI_FIGURAS = 300           # resolución de los PNG (las revistas piden 300 dpi o más)
FIGURAS_SIN_TITULO = True   # quita el título general de cada figura (en el artículo el texto va en la leyenda)
