"""SIMULACION EN CONSOLA - recorrido didactico del sistema.

   Excel -> variables de entrada -> [modelo] -> demanda pronosticada
         -> stock de seguridad / punto de reorden -> alertas -> tablero

No se entrena ningun modelo. Se usa SimuladorLightGBM para ver el mecanismo;
cambiar a LightGBMReal no altera ninguna otra linea del sistema.

Uso:  python src/simulacion.py [EST-01]
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from carga import cargar
from features import COLUMNAS_MODELO, FUGA_DE_INFORMACION
from modelo import SimuladorLightGBM
from pipeline import DIAS, ejecutar

pd.set_option("display.width", 200, "display.max_columns", 50)
SEP = "=" * 92
EMOJI = {"VERDE": "[V]", "AMARILLO": "[A]", "ROJO": "[R]"}


def titulo(n, txt):
    print(f"\n{SEP}\n  ETAPA {n}: {txt}\n{SEP}")


def main(id_est=cfg.ESTABLECIMIENTO_DEMO):
    # ---------------------------------------------------------------- ETAPA 0
    titulo(0, "CARGA DE DATOS")
    datos = cargar()
    print(f"  Libro: {cfg.EXCEL.name}")
    for k, v in datos.items():
        print(f"    {k:10s} {v.shape[0]:>7,} filas x {v.shape[1]:>2} columnas")

    modelo = SimuladorLightGBM(datos["demanda"])  # factores de las 32 tiendas
    r = ejecutar(datos, modelo, id_est)

    print(f"\n  Establecimiento demo : {id_est} - {r['nombre_establecimiento']}")
    print(f"  Productos            : {r['resumen']['productos']}")
    print(f"  Historial            : {r['inicio_historial']:%Y-%m-%d} -> {r['corte']:%Y-%m-%d} "
          f"({r['dias_historial']} dias)")
    print(f"  Fecha de corte (hoy) : {r['corte']:%Y-%m-%d}   Horizonte: {r['horizonte']} dias")

    # ---------------------------------------------------------------- ETAPA 1
    titulo(1, "QUE ENTRA AL MODELO  (matriz de variables X)")
    X = r["X"]
    print(f"  Forma de X: {X.shape[0]} productos x {len(COLUMNAS_MODELO)} variables\n")
    print("  Familias de variables:")
    print("    historia     : lag_1 lag_2 lag_3 lag_7 lag_14")
    print("    nivel        : media_7 media_14 media_28 media_mismo_dow_4sem")
    print("    volatilidad  : std_7 std_14          <- se convierte en stock de seguridad")
    print("    calendario   : dow dia_del_mes es_quincena findes_en_ventana feriados_en_ventana")
    print("    producto     : categoria tipo_perecibilidad clase_abc costo precio margen")
    print(f"\n  EXCLUIDAS por fuga de informacion: {', '.join(FUGA_DE_INFORMACION)}")
    print("    (se registran DESPUES de la venta del dia; usarlas inflaria las metricas)\n")
    muestra = ["nombre_producto", "lag_1", "lag_7", "media_7", "media_28", "std_14",
               "media_mismo_dow_4sem", "feriados_en_ventana", "clase_abc"]
    print(X[muestra].head(6).to_string(index=False))

    # ---------------------------------------------------------------- ETAPA 2
    titulo(2, "QUE PASA DENTRO DEL MODELO")
    print("  Modelo GLOBAL: una sola instancia para todas las series.")
    print("  Motivo: 120 dias por serie es poco para un modelo por producto,")
    print("          pero 115.200 filas alcanzan de sobra para uno compartido.\n")
    print("  Factores aprendidos del historial (dia de la semana):")
    for i, d in enumerate(DIAS):
        f = modelo.factores_dow.get(i, 1.0)
        print(f"    {d:11s} x{f:.3f}  {'#' * int(round(f * 30))}")
    print(f"\n  Factor feriado: x{modelo.factor_feriado:.3f}")

    demo = X.iloc[0]
    print(f"\n  Descomposicion de la prediccion -> {demo['nombre_producto']} ({demo['id_producto']}):")
    print(modelo.explicar(demo, r["corte"], r["horizonte"], cfg.FERIADOS_FUTUROS)
          .to_string(index=False))
    print("\n  (El LightGBM real aprende ademas interacciones que este simulador no")
    print("   representa, por ejemplo 'viernes de quincena en bebidas'.)")

    # ---------------------------------------------------------------- ETAPA 3
    titulo(3, "QUE SALE DEL MODELO  (pronostico por cuantiles)")
    tabla = r["p50"].head(6).copy()
    tabla.columns = [f"{c:%d-%b}" for c in tabla.columns]
    tabla.insert(0, "producto", X.set_index("id_producto")
                 .loc[tabla.index, "nombre_producto"].values)
    print("  Pronostico p50 (demanda esperada), unidades/dia - primeros 6 productos:")
    print(tabla.round(1).to_string())
    print("\n  El mismo modelo se consulta a otro cuantil para el escenario alto:")
    print("    p50  -> demanda esperada        -> cuanto se vendera")
    print("    p95  -> escenario desfavorable  -> de aqui sale el stock de seguridad")

    # ---------------------------------------------------------------- ETAPA 4
    titulo(4, "DE LA PREDICCION A LA DECISION DE INVENTARIO")
    print("  SS_ml = p95 - p50 sobre el lead time  |  SS_clasico = z*raiz(LT*sd^2 + d^2*sdLT^2)\n")
    rec = r["recomendaciones"].copy()
    rec["estado"] = rec["estado"].map(lambda e: EMOJI[e] + " " + e)
    cols = {"producto": "producto", "abc": "abc", "stock": "stock", "lead_time": "LT",
            "dem_lt": "dem_LT", "ss_ml": "SS_ml", "ss_clasico": "SS_clasico",
            "rop": "ROP", "estado": "estado", "eoq": "pedir_EOQ", "accion": "accion"}
    vista = rec[list(cols)].rename(columns=cols).round(1).sort_values(["estado", "producto"])
    print(vista.to_string(index=False))

    # ---------------------------------------------------------------- ETAPA 5
    titulo(5, "ALERTAS DE VENCIMIENTO  (pronostico vs. lotes)")
    print("  Supuesto: el stock actual se asigna a los lotes abiertos por FEFO.")
    print("  (Carga primero el lote que vence antes, por lo que tiende a SOBREESTIMAR")
    print("   el riesgo. En un sistema real el stock por lote se leeria del registro.)\n")
    print("  Se prioriza por PERDIDA EN Bs, no por dias restantes.\n")
    al = r["alertas"].copy()
    al["estado"] = al["estado"].map(lambda e: EMOJI[e] + " " + e)
    al["vence"] = al["vence"].dt.date
    print(al.sort_values("perdida_estimada_bs", ascending=False)
          .drop(columns=["id_producto"]).head(12).to_string(index=False))

    # ---------------------------------------------------------------- ETAPA 6
    titulo(6, "TABLERO")
    s = r["resumen"]
    print(f"  INVENTARIO - {r['nombre_establecimiento']}   (corte {r['corte']:%Y-%m-%d})\n")
    print(f"    Productos criticos (pedir ya)   : {s['rojos']}")
    print(f"    Proximos al punto de reorden    : {s['amarillos']}")
    print(f"    Lotes en riesgo de vencimiento  : {s['lotes_riesgo']}")
    print(f"    Perdida estimada por merma      : Bs {s['perdida_bs']:,.2f}")
    print(f"    Valor del inventario            : Bs {s['valor_inventario']:,.2f}")

    print(f"\n{SEP}\n  SIMULACION TERMINADA - no se entreno ningun modelo.")
    print("  Version web:  python src/tablero.py")
    print(SEP)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else cfg.ESTABLECIMIENTO_DEMO)
