"""Motor de la simulacion: calcula todo UNA vez y lo devuelve como datos.

Lo consumen dos presentaciones distintas:
    simulacion.py -> consola (paso a paso, didactico)
    tablero.py    -> pagina web (dashboard para el encargado)

La logica de negocio vive aqui; las presentaciones solo formatean.
"""

import pandas as pd

import config as cfg
from carga import filtrar_establecimiento
from features import matriz_entrada
from inventario import (demanda_en_lead_time, eoq, lead_time_por_producto,
                        punto_reorden, riesgo_vencimiento, semaforo_stock,
                        stock_seguridad_clasico, stock_seguridad_ml)

DIAS = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado", "Domingo"]


def ejecutar(datos: dict, modelo, id_est: str,
             horizonte: int = cfg.HORIZONTE_DIAS,
             feriados=tuple(cfg.FERIADOS_FUTUROS)) -> dict:
    """Recorre el flujo completo para un establecimiento y devuelve los resultados."""
    est = filtrar_establecimiento(datos, id_est)
    dem = est["demanda"]
    corte = dem["fecha"].max()

    # --- ENTRADA -----------------------------------------------------------
    X = matriz_entrada(dem, est["catalogo"], est["abc"], corte, feriados, horizonte)

    # --- SALIDA DEL MODELO: escenario esperado y escenario alto -------------
    p50 = modelo.predecir(X, corte, horizonte, 0.50, feriados)

    # Un solo llamado por nivel de servicio (las clases ABC comparten cuantil)
    altos = {}
    for clase, cuantil in cfg.CUANTIL_POR_CLASE.items():
        sub = X[X["clase_abc"] == clase]
        if not sub.empty:
            altos[clase] = modelo.predecir(sub, corte, horizonte, cuantil, feriados)

    # --- DECISION DE INVENTARIO --------------------------------------------
    lt = lead_time_por_producto(est["pedidos"]).set_index("id_producto")
    stock_actual = (dem[dem["fecha"] == corte]
                    .set_index("id_producto")["stock_disponible_fin_periodo"])

    filas = []
    for _, p in X.iterrows():
        sku, clase = p["id_producto"], p["clase_abc"]
        lt_medio = float(lt.loc[sku, "lt_medio"])
        lt_std = float(lt.loc[sku, "lt_std"])

        d_lt = demanda_en_lead_time(p50.loc[sku], lt_medio)
        d_lt_alto = demanda_en_lead_time(altos[clase].loc[sku], lt_medio)

        ss = stock_seguridad_ml(d_lt, d_lt_alto)
        ss_clas = stock_seguridad_clasico(p["media_7"], p["std_14"], lt_medio, lt_std, clase)
        rop = punto_reorden(d_lt, ss)
        stock = float(stock_actual.get(sku, 0))
        estado, accion = semaforo_stock(stock, rop, ss)

        d_diaria = float(p50.loc[sku].mean())
        filas.append({
            "id_producto": sku, "producto": p["nombre_producto"],
            "categoria": p["categoria"], "abc": clase,
            "stock": stock, "lead_time": lt_medio, "lead_time_std": lt_std,
            "dem_lt": d_lt, "ss_ml": ss, "ss_clasico": ss_clas, "rop": rop,
            "estado": estado, "accion": accion,
            "dem_diaria": d_diaria,
            "cobertura_dias": stock / d_diaria if d_diaria > 0 else float("inf"),
            "eoq": eoq(d_diaria * 365, p["costo_pedido_bs"],
                       p["costo_unitario_bs"], p["costo_mantenimiento_pct_anual"]),
            "costo_unitario": p["costo_unitario_bs"],
            "valor_stock": stock * p["costo_unitario_bs"],
        })
    rec = pd.DataFrame(filas)

    # --- VENCIMIENTOS ------------------------------------------------------
    alertas = pd.DataFrame(_evaluar_lotes(est, p50, stock_actual, corte))

    return {
        "id_establecimiento": id_est,
        "nombre_establecimiento": est["catalogo"]["nombre_establecimiento"].iloc[0],
        "corte": corte,
        "horizonte": horizonte,
        "dias_historial": int(dem["fecha"].nunique()),
        "inicio_historial": dem["fecha"].min(),
        "X": X,
        "p50": p50,
        "recomendaciones": rec,
        "alertas": alertas,
        "resumen": {
            "productos": len(rec),
            "rojos": int((rec["estado"] == "ROJO").sum()),
            "amarillos": int((rec["estado"] == "AMARILLO").sum()),
            "verdes": int((rec["estado"] == "VERDE").sum()),
            "lotes_riesgo": int((alertas["estado"] == "ROJO").sum()) if not alertas.empty else 0,
            "perdida_bs": float(alertas.loc[alertas["estado"] == "ROJO",
                                            "perdida_estimada_bs"].sum()) if not alertas.empty else 0.0,
            "valor_inventario": float(rec["valor_stock"].sum()),
        },
    }


def _evaluar_lotes(est, p50, stock_actual, corte) -> list[dict]:
    """Asigna el stock actual a los lotes abiertos por FEFO y evalua el riesgo.

    Supuesto de la simulacion: carga primero el lote que vence antes, por lo que
    tiende a SOBREESTIMAR el riesgo. En un sistema real el stock por lote se
    leeria del registro de inventario.
    """
    cat = est["catalogo"].set_index("id_producto")
    vivos = est["lotes"][est["lotes"]["fecha_vencimiento"] >= corte]

    salida = []
    for sku, lotes_sku in vivos.sort_values("fecha_vencimiento").groupby("id_producto"):
        if sku not in p50.index:
            continue
        restante = float(stock_actual.get(sku, 0))
        d_diaria = float(p50.loc[sku].mean())
        costo = float(cat.loc[sku, "costo_unitario_bs"])
        for _, l in lotes_sku.iterrows():
            if restante <= 0:
                break
            en_lote = min(restante, float(l["cantidad_lote"]))
            restante -= en_lote
            r = riesgo_vencimiento(en_lote, (l["fecha_vencimiento"] - corte).days,
                                   d_diaria, costo)
            salida.append({"id_producto": sku, "producto": l["nombre_producto"],
                           "lote": l["n_lote"], "vence": l["fecha_vencimiento"],
                           **r})
    return salida
