"""PASO 7 - (a) Cuánta anticipación ofrece la señal (P7) y (b) modelo exploratorio con memoria temporal."""
import analisis

print("Anticipación por horizonte:\n", analisis.anticipacion().to_string(index=False))
print("\nModelo exploratorio frente a Random Forest:\n", analisis.modelo_exploratorio().to_string(index=False))
