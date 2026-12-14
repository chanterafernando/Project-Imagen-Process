"""PASO 5 - Ablación: ¿cada grupo de variables mejora el resultado? (preguntas P2 y P8 del informe)

Compara: NDVI solo, NDVI + NDMI, los tres índices, y los tres más cada grupo complementario o de extensión.
"""
import analisis

print(analisis.ablacion().to_string(index=False))
