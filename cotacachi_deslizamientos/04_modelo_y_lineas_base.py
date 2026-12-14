"""PASO 4 - Random Forest (técnica principal) frente a las líneas base, e importancia de las variables.

Líneas base: diferencia NDVI de dos fechas, razón de frecuencia, regresión logística y umbral de lluvia.
Todas se evalúan con el mismo periodo de prueba (años posteriores al entrenamiento).
"""
import analisis

r = analisis.comparar_modelos()
print(r["tabla"].to_string(index=False))
print("\nVariables más importantes:\n", r["importancia"].head(8).to_string(index=False))
