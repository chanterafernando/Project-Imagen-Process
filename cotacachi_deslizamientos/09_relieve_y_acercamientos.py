"""PASO 9 - Imágenes en relieve y acercamientos (se AGREGAN a los mapas del paso 8; no reemplazan nada).

Necesita Earth Engine (como el paso 2) y, para los acercamientos de alta resolución, el paquete contextily:
    pip install contextily
Lo descargado queda en datos/real/cache_relieve/: la segunda vez se dibuja sin internet.

Salidas en resultados/: 09a_relieve_cotacachi.png, 09b_relieve_3d.png, 09c_acercamientos_pendiente.png,
09d_acercamientos_inventario.png y, si define config.ZOOM_PUNTOS, 09e_acercamientos_propios.png
"""
import relieve

relieve.todos()
