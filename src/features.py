"""Paso 2: LO QUE ENTRA AL MODELO.

Convierte el historial de ventas en una fila de variables por cada par
(producto, fecha de corte). Esta matriz es literalmente lo que LightGBM
recibiria en .fit() y en .predict().

Regla de oro: ninguna variable puede contener informacion posterior a la
fecha de corte. 'stock_disponible_fin_periodo' y 'hubo_quiebre' se registran
DESPUES de la venta del dia, por eso quedan excluidos: usarlos seria fuga de
informacion (el modelo 'adivinaria' mirando el resultado).
"""

import numpy as np
import pandas as pd

DIAS = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado", "Domingo"]

# Variables prohibidas como entrada, documentadas para que quede explicito.
FUGA_DE_INFORMACION = ["stock_disponible_fin_periodo", "hubo_quiebre", "unidades_vendidas"]


def construir_fila(historial: pd.DataFrame, corte: pd.Timestamp,
                   feriados_futuros: list[pd.Timestamp], horizonte: int) -> dict:
    """Variables de un producto en una fecha de corte.

    historial: ventas diarias de UN producto, ordenadas por fecha, hasta 'corte'.
    """
    h = historial[historial["fecha"] <= corte].sort_values("fecha")
    ventas = h["unidades_vendidas"].astype(float)

    fila = {}

    # --- Rezagos: que paso los dias anteriores -----------------------------
    for lag in (1, 2, 3, 7, 14):
        fila[f"lag_{lag}"] = float(ventas.iloc[-lag]) if len(ventas) >= lag else np.nan

    # --- Ventanas moviles: nivel y volatilidad recientes -------------------
    for v in (7, 14, 28):
        fila[f"media_{v}"] = float(ventas.tail(v).mean())
    for v in (7, 14):
        fila[f"std_{v}"] = float(ventas.tail(v).std(ddof=0))

    # --- Media del mismo dia de la semana (la senial mas fuerte: lag-7 = 0.47)
    dow_corte = corte.dayofweek
    mismos = h[h["fecha"].dt.dayofweek == dow_corte]["unidades_vendidas"].tail(4)
    fila["media_mismo_dow_4sem"] = float(mismos.mean())

    # --- Calendario del dia de corte ---------------------------------------
    fila["dow"] = dow_corte
    fila["dia_del_mes"] = corte.day
    fila["es_quincena"] = int(corte.day in (15, 16, 30, 31, 1))

    # --- Calendario de la VENTANA a predecir (esto si se conoce a futuro) ---
    futuro = pd.date_range(corte + pd.Timedelta(days=1), periods=horizonte)
    fila["findes_en_ventana"] = int(sum(d.dayofweek >= 4 for d in futuro))
    fila["feriados_en_ventana"] = int(sum(d.normalize() in feriados_futuros for d in futuro))

    return fila


def matriz_entrada(demanda: pd.DataFrame, catalogo: pd.DataFrame, abc: pd.DataFrame,
                   corte: pd.Timestamp, feriados_futuros: list, horizonte: int) -> pd.DataFrame:
    """Matriz X completa: una fila por producto. Esto es lo que ve el modelo."""
    feriados_futuros = [pd.Timestamp(f).normalize() for f in feriados_futuros]
    filas = []
    for sku, hist in demanda.groupby("id_producto"):
        fila = {"id_producto": sku}
        fila.update(construir_fila(hist, corte, feriados_futuros, horizonte))
        filas.append(fila)

    X = pd.DataFrame(filas)

    # --- Atributos del producto: reemplazan a tener 960 modelos separados ---
    cat = catalogo[["id_producto", "nombre_producto", "categoria", "tipo_perecibilidad",
                    "costo_unitario_bs", "precio_venta_bs", "costo_pedido_bs",
                    "costo_mantenimiento_pct_anual"]]
    X = X.merge(cat, on="id_producto", how="left")
    X = X.merge(abc[["id_producto", "clase_abc"]], on="id_producto", how="left")
    X["margen_bs"] = X["precio_venta_bs"] - X["costo_unitario_bs"]

    return X


COLUMNAS_MODELO = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
    "media_7", "media_14", "media_28", "std_7", "std_14", "media_mismo_dow_4sem",
    "dow", "dia_del_mes", "es_quincena", "findes_en_ventana", "feriados_en_ventana",
    "categoria", "tipo_perecibilidad", "clase_abc",
    "costo_unitario_bs", "precio_venta_bs", "margen_bs",
]
CATEGORICAS = ["categoria", "tipo_perecibilidad", "clase_abc"]
