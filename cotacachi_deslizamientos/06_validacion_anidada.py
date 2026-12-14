"""PASO 6 - Validación anidada: aleatoria (referencia), temporal, espacial, por eventos, retrospectiva y control independiente."""
import analisis

r = analisis.validacion_anidada()
print("\nResumen por esquema de validación:\n", r["resumen"].to_string(index=False))
print("\nRetrospectiva por año:\n", r["hindcast"].to_string(index=False))
print("\nControl con observación independiente:\n", r["control"].to_string(index=False))
