"""PASO 1b - Mapa de calor: dónde han ocurrido más deslizamientos dentro del cantón Cotacachi.

Entrada : datos/area/Cotacachi.shp, datos/area/Parroquias_Cotacachi.geojson y datos/real/eventos.csv (fecha, lon, lat)
Salida  : resultados/01b_mapa_calor_deslizamientos.png y resultados/01b_deslizamientos_por_parroquia.csv

No necesita Earth Engine: puede correrlo apenas tenga el inventario.
El suavizado y la resolución se cambian en config.py (CALOR_RADIO_KM y CALOR_RESOLUCION_M).
"""
import mapas

FONDO = False     # True = imagen satelital de fondo (necesita internet y: pip install contextily)

try:
    tabla = mapas.mapa_calor_deslizamientos(fondo=FONDO)
except (FileNotFoundError, ValueError) as e:
    print("No se pudo hacer el mapa de calor:", e)
else:
    if tabla is not None:
        print(tabla.to_string(index=False))
