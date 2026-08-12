"""Parametros de la simulacion. Todo lo que se puede discutir con la tutoria vive aqui."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
EXCEL = RAIZ / "Base Datos Modelo Inventarios FINAL.xlsx"

# --- Alcance de la demostracion -------------------------------------------
# El modelo real se entrenaria con los 32 establecimientos (mas datos = mejor
# modelo), pero el tablero se muestra para uno solo para que sea legible.
ESTABLECIMIENTO_DEMO = "EST-01"

# --- Horizonte de prediccion ----------------------------------------------
# Se predice la demanda de los proximos H dias porque esa es la cifra que
# necesita el punto de reorden. H = 7 cubre el lead time (4.07 +/- 1.99 dias)
# y coincide con el ciclo semanal del negocio.
HORIZONTE_DIAS = 7

# --- Feriados conocidos ---------------------------------------------------
# El calendario futuro SI se conoce de antemano, por eso es una variable
# legitima del modelo. En los datos historicos hay 4 feriados marcados.
FERIADOS_FUTUROS = ["2026-06-21"]  # Anio Nuevo Aymara (ejemplo para la simulacion)

# --- Nivel de servicio por clase ABC --------------------------------------
# Se traduce en que cuantil se le pide al modelo. Un producto A no puede
# quebrarse; un producto C no justifica inmovilizar capital.
CUANTIL_POR_CLASE = {"A": 0.975, "B": 0.95, "C": 0.90}
Z_POR_CLASE = {"A": 1.96, "B": 1.645, "C": 1.28}  # para la formula clasica

# --- Umbrales de vencimiento ----------------------------------------------
# Holgura exigida: se pide que la venta proyectada cubra el lote con margen.
HOLGURA_VERDE = 1.20   # se vendera 20% mas de lo que hay en el lote
HOLGURA_AMARILLA = 1.00  # justo alcanza
