"""Genera el TABLERO WEB (HTML autocontenido) a partir del pipeline.

    python src/tablero.py

Produce public/index.html: un unico archivo con su CSS y su JS incrustados,
sin dependencias externas ni servidor. Se abre con doble clic en cualquier
navegador, y esa misma carpeta 'public/' es la que publica Vercel.

Calcula los 32 establecimientos y los deja embebidos, de modo que el selector
de tienda y de producto funcionan sin volver a ejecutar Python.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from carga import cargar
from features import COLUMNAS_MODELO, FUGA_DE_INFORMACION
from modelo import SimuladorLightGBM
from pipeline import DIAS, ejecutar

# public/ es la carpeta que Vercel publica (ver vercel.json -> outputDirectory).
SALIDA = cfg.RAIZ / "public" / "index.html"

FEATURES_VISIBLES = ["lag_1", "lag_7", "media_7", "media_28", "std_14",
                     "media_mismo_dow_4sem", "dow", "es_quincena",
                     "findes_en_ventana", "feriados_en_ventana"]


def _num(v, d=1):
    """Redondea y convierte a tipo nativo (json no serializa numpy)."""
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), d)


def construir_payload() -> dict:
    datos = cargar()
    modelo = SimuladorLightGBM(datos["demanda"])
    establecimientos = datos["catalogo"][["id_establecimiento", "nombre_establecimiento"]] \
        .drop_duplicates().sort_values("id_establecimiento")

    tiendas = []
    meta_fechas = None
    for _, e in establecimientos.iterrows():
        r = ejecutar(datos, modelo, e["id_establecimiento"])
        X = r["X"].set_index("id_producto")
        p50 = r["p50"]
        if meta_fechas is None:
            meta_fechas = [{"fecha": f"{d:%Y-%m-%d}", "dia": DIAS[d.dayofweek][:3],
                            "dow": int(d.dayofweek),
                            "feriado": f"{d:%Y-%m-%d}" in cfg.FERIADOS_FUTUROS}
                           for d in p50.columns]

        productos = []
        for _, p in r["recomendaciones"].iterrows():
            sku = p["id_producto"]
            x = X.loc[sku]
            productos.append({
                "sku": sku, "producto": p["producto"], "categoria": p["categoria"],
                "abc": p["abc"], "stock": _num(p["stock"], 0),
                "lt": _num(p["lead_time"], 1), "lt_std": _num(p["lead_time_std"], 2),
                "dem_lt": _num(p["dem_lt"], 0), "ss_ml": _num(p["ss_ml"], 0),
                "ss_clasico": _num(p["ss_clasico"], 0), "rop": _num(p["rop"], 0),
                "estado": p["estado"], "accion": p["accion"],
                "eoq": _num(p["eoq"], 0), "cobertura": _num(p["cobertura_dias"], 1),
                "valor": _num(p["valor_stock"], 2), "costo": _num(p["costo_unitario"], 2),
                "nivel_base": _num(np.nanmean([x["media_7"], x["media_28"]]), 2),
                "sigma": _num(x["std_14"], 2),
                "pron": [_num(v, 1) for v in p50.loc[sku]],
                "features": {k: _num(x[k], 2) for k in FEATURES_VISIBLES},
            })

        alertas = []
        for _, a in r["alertas"].iterrows():
            alertas.append({
                "sku": a["id_producto"], "producto": a["producto"], "lote": a["lote"],
                "vence": f"{a['vence']:%Y-%m-%d}", "dias": int(a["dias_a_vencer"]),
                "cantidad": _num(a["cantidad_lote"], 0),
                "venta_proyectada": _num(a["venta_proyectada"], 0),
                "cobertura": _num(a["cobertura"], 2), "estado": a["estado"],
                "unidades_riesgo": _num(a["unidades_en_riesgo"], 0),
                "perdida": _num(a["perdida_estimada_bs"], 2),
            })
        alertas.sort(key=lambda z: -(z["perdida"] or 0))

        s = r["resumen"]
        tiendas.append({
            "id": e["id_establecimiento"], "nombre": e["nombre_establecimiento"],
            "resumen": {k: (_num(v, 2) if k in ("perdida_bs", "valor_inventario") else v)
                        for k, v in s.items()},
            "productos": productos, "alertas": alertas,
        })

    return {
        "meta": {
            "generado": f"{datetime.now():%Y-%m-%d %H:%M}",
            "corte": f"{r['corte']:%Y-%m-%d}",
            "inicio": f"{r['inicio_historial']:%Y-%m-%d}",
            "dias_historial": r["dias_historial"],
            "horizonte": r["horizonte"],
            "fechas": meta_fechas,
            "n_variables": len(COLUMNAS_MODELO),
            "variables": COLUMNAS_MODELO,
            "excluidas": FUGA_DE_INFORMACION,
            "factores_dow": [_num(modelo.factores_dow.get(i, 1.0), 3) for i in range(7)],
            "factor_feriado": _num(modelo.factor_feriado, 3),
            "dias_nombre": DIAS,
            "cuantiles": cfg.CUANTIL_POR_CLASE,
            "n_series": int(datos["demanda"]["id_producto"].nunique()),
            "n_filas": int(len(datos["demanda"])),
        },
        "tiendas": tiendas,
    }


def main():
    print("Calculando los 32 establecimientos...")
    payload = construir_payload()
    plantilla = (Path(__file__).resolve().parent / "plantilla.html").read_text(encoding="utf-8")
    html = plantilla.replace("/*__DATOS__*/null",
                             json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(html, encoding="utf-8")
    kb = SALIDA.stat().st_size / 1024
    print(f"Listo -> {SALIDA}  ({kb:,.0f} KB)")
    print("Abrelo con doble clic; no necesita servidor ni internet.")
    print("Para publicar: git add public/ && git commit && git push  (Vercel sirve public/).")


if __name__ == "__main__":
    main()
