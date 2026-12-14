"""Ejecuta el flujo de Cotacachi en orden: pasos 1, 1b, 3, 4, 5, 6, 7 y 8.

El paso 2 (exportar desde Earth Engine) se corre aparte porque tarda y hay que descargar los CSV de Google Drive:
    python 02_ee_exportar_panel.py
Si todavía no tiene el panel en datos/real/, este script hace solo los pasos 1 y 1b (área y mapa de calor).
"""
import runpy
import time

import config

pasos = ["01_area_estudio.py", "01b_mapa_deslizamientos.py"]
if list((config.RAIZ / "datos" / "real").glob("panel_celdas*.csv")):
    pasos += ["03_construir_variables.py", "04_modelo_y_lineas_base.py", "05_ablacion.py",
              "06_validacion_anidada.py", "07_anticipacion_y_exploratorio.py", "08_mapas.py"]
else:
    print("Aún no hay panel_celdas_*.csv en datos/real/: se hacen solo los pasos 1 y 1b.")

for paso in pasos:
    t0 = time.time()
    print("\n" + "=" * 78 + f"\n{paso}\n" + "=" * 78)
    runpy.run_path(str(config.RAIZ / paso), run_name="__main__")
    print(f"   ({time.time() - t0:.0f} s)")
