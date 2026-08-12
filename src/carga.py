"""Paso 1: Excel -> DataFrames limpios.

Los nombres de columna del Excel traen tildes, enies, simbolos (N Pedido) y
hasta espacios dobles ('Dia  de la Semana'). Se normalizan a snake_case sin
acentos para que el resto del codigo no dependa de como se escribio el Excel.
"""

import re
import unicodedata

import pandas as pd

from config import EXCEL

HOJAS = {
    "catalogo": ("1 Catalogo Productos", 0),
    "pedidos": ("2 Historial Pedidos", 0),
    "demanda": ("3 Demanda Historica", 0),
    "lotes": ("4 Lotes Vencimientos", 0),
    "kpis": ("5 KPIs Financieros", 2),  # llevan titulo + fila en blanco
    "abc": ("6 Clasificacion ABC", 2),
}


def _normalizar(nombre: str) -> str:
    txt = unicodedata.normalize("NFKD", str(nombre))
    txt = "".join(c for c in txt if not unicodedata.combining(c))
    txt = txt.lower().replace("%", "pct").replace("nº", "nro").replace("n�", "nro")
    txt = re.sub(r"[^a-z0-9 ]", " ", txt)  # descarta (), simbolos y restos de encoding
    return "_".join(txt.split())


def cargar() -> dict[str, pd.DataFrame]:
    """Devuelve las hojas del libro con columnas normalizadas y tipos corregidos."""
    libro = pd.ExcelFile(EXCEL)
    datos = {}
    for clave, (hoja, saltar) in HOJAS.items():
        df = libro.parse(hoja, skiprows=saltar)
        df.columns = [_normalizar(c) for c in df.columns]
        datos[clave] = df

    # 'Si'/'No' -> booleano
    dem = datos["demanda"]
    for col in ("es_feriado", "hubo_quiebre"):
        dem[col] = dem[col].astype(str).str.strip().str.lower().str[0].eq("s")
    dem["fecha"] = pd.to_datetime(dem["fecha"])

    for col in ("fecha_ingreso", "fecha_vencimiento"):
        datos["lotes"][col] = pd.to_datetime(datos["lotes"][col])

    return datos


def filtrar_establecimiento(datos: dict, id_est: str) -> dict:
    return {
        k: v[v["id_establecimiento"] == id_est].copy() if "id_establecimiento" in v.columns else v
        for k, v in datos.items()
    }
