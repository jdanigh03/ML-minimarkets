"""Paso 4: LO QUE SALE DEL MODELO -> decision de inventario.

El ML NO calcula el EOQ ni el stock de seguridad. El ML solo entrega demanda
pronosticada; estas funciones la convierten en decisiones.
"""

import numpy as np
import pandas as pd

from config import HOLGURA_AMARILLA, HOLGURA_VERDE, Z_POR_CLASE


def lead_time_por_producto(pedidos: pd.DataFrame) -> pd.DataFrame:
    """Lead time real observado (hoja 2). Su variabilidad alimenta el stock de seguridad."""
    lt = pedidos.groupby("id_producto")["diferencia_de_solicitud_recepcion_dias"]
    return pd.DataFrame({"lt_medio": lt.mean(), "lt_std": lt.std(ddof=0)}).reset_index()


def demanda_en_lead_time(pron: pd.DataFrame, lt_dias: float) -> float:
    """Suma del pronostico sobre los dias que tarda en llegar el pedido."""
    dias = int(np.ceil(lt_dias))
    return float(pron.iloc[:dias].sum())


def stock_seguridad_ml(dem_p50: float, dem_alto: float) -> float:
    """Via ML: la diferencia entre el escenario alto y el esperado.

    Sale del propio modelo (cuantil alto - cuantil 0.50), no de suponer que la
    demanda es normal con varianza constante.
    """
    return max(0.0, dem_alto - dem_p50)


def stock_seguridad_clasico(dem_diaria: float, sigma_dia: float,
                            lt_medio: float, lt_std: float, clase: str) -> float:
    """Formula clasica, para comparar: SS = z * raiz(LT*sigma_d^2 + d^2*sigma_LT^2)."""
    z = Z_POR_CLASE.get(clase, 1.645)
    return float(z * np.sqrt(lt_medio * sigma_dia**2 + (dem_diaria**2) * lt_std**2))


def punto_reorden(dem_lt: float, ss: float) -> float:
    return dem_lt + ss


def eoq(demanda_anual: float, costo_pedido: float, costo_unitario: float,
        pct_mantenimiento: float) -> float:
    """EOQ / VCE recalculado con la demanda PRONOSTICADA, no con la historica."""
    costo_mant_unitario = costo_unitario * (pct_mantenimiento / 100.0)
    if costo_mant_unitario <= 0:
        return float("nan")
    return float(np.sqrt(2 * demanda_anual * costo_pedido / costo_mant_unitario))


def semaforo_stock(stock: float, rop: float, ss: float) -> tuple[str, str]:
    if stock <= ss:
        return "ROJO", "Realizar pedido ahora (riesgo de quiebre)"
    if stock <= rop:
        return "AMARILLO", "Alcanzo el punto de reorden: programar pedido"
    return "VERDE", "Nivel normal"


def riesgo_vencimiento(cantidad_lote: float, dias_a_vencer: int,
                       dem_diaria_pron: float, costo_unitario: float) -> dict:
    """Compara la venta PROYECTADA hasta el vencimiento contra lo que hay en el lote.

    Asi el semaforo deja de ser una regla arbitraria de dias y pasa a ser una
    perdida esperada en unidades y en Bs.
    """
    venta_proyectada = dem_diaria_pron * max(0, dias_a_vencer)
    cobertura = venta_proyectada / cantidad_lote if cantidad_lote > 0 else np.inf

    if cobertura >= HOLGURA_VERDE:
        estado = "VERDE"
    elif cobertura >= HOLGURA_AMARILLA:
        estado = "AMARILLO"
    else:
        estado = "ROJO"

    unid_riesgo = max(0.0, cantidad_lote - venta_proyectada)
    return {
        "dias_a_vencer": dias_a_vencer,
        "cantidad_lote": cantidad_lote,
        "venta_proyectada": round(venta_proyectada, 1),
        "cobertura": round(cobertura, 2),
        "estado": estado,
        "unidades_en_riesgo": round(unid_riesgo, 1),
        "perdida_estimada_bs": round(unid_riesgo * costo_unitario, 2),
    }
