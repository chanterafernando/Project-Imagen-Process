"""PASO 8 - Mapas: dónde se ven más los índices y dónde el modelo marca más riesgo (amarillo = poco, rojo = mucho).

Además: 08e (pendiente por rangos de 5 grados) y 08f (lluvia acumulada en ventanas de 1 a 7 días; para tener
todas las ventanas corra antes  python 02b_ee_exportar_lluvia.py).

Para elegir el mes o poner una imagen satelital de fondo, edite las dos líneas de abajo.
"""
import mapas

MES = None        # por ejemplo "2025-03"; None = el mes de prueba con más deslizamientos
FONDO = False     # True = imagen satelital de fondo (necesita internet y: pip install contextily)

mapas.todos(MES, FONDO)
