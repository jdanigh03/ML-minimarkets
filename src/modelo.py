"""Paso 3: LO QUE PASA DENTRO DEL MODELO.

Aqui se define la INTERFAZ del predictor de demanda. Hay dos implementaciones:

  * SimuladorLightGBM  -> no entrena nada. Reproduce de forma transparente el
                          tipo de relacion que un LightGBM aprenderia de estos
                          datos, para poder ver y explicar el mecanismo.
  * LightGBMReal       -> el esqueleto del modelo de verdad. Cuando llegue el
                          momento de entrenar, se cambia la clase y NADA MAS
                          del sistema cambia.

Esa es la idea del diseinio: el resto del sistema (inventario, alertas,
tablero) depende de la interfaz, no del algoritmo.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from features import CATEGORICAS, COLUMNAS_MODELO


class ModeloDemanda(ABC):
    """Contrato: recibe la matriz X y devuelve la demanda de los proximos dias."""

    @abstractmethod
    def predecir(self, X: pd.DataFrame, corte: pd.Timestamp, horizonte: int,
                 cuantil: float) -> pd.DataFrame:
        """Devuelve un DataFrame [id_producto x dia] con unidades pronosticadas."""


# ---------------------------------------------------------------------------
# IMPLEMENTACION 1: el simulador (lo que usamos hoy)
# ---------------------------------------------------------------------------
class SimuladorLightGBM(ModeloDemanda):
    """Simula el comportamiento del modelo SIN entrenar.

    Un LightGBM con objective='tweedie' aprende, en la practica, una relacion
    aproximadamente multiplicativa:

        demanda(dia) = nivel_base * factor_dia_semana * factor_feriado

    El simulador calcula esos tres terminos de forma explicita:
      - nivel_base: sale de las variables media_7 / media_28 del producto.
      - factor_dia_semana y factor_feriado: se estiman por estadistica
        descriptiva del historial (NO es entrenamiento, es un promedio).

    La ventaja para la tesis es que cada prediccion queda descompuesta y se
    puede mostrar de donde sale cada unidad.
    """

    def __init__(self, demanda_historica: pd.DataFrame):
        self.factores_dow = self._estimar_factores_dow(demanda_historica)
        self.factor_feriado = self._estimar_factor_feriado(demanda_historica)

    @staticmethod
    def _estimar_factores_dow(dem: pd.DataFrame) -> dict[int, float]:
        base = dem[~dem["es_feriado"]]
        media_dow = base.groupby(base["fecha"].dt.dayofweek)["unidades_vendidas"].mean()
        return (media_dow / base["unidades_vendidas"].mean()).to_dict()

    @staticmethod
    def _estimar_factor_feriado(dem: pd.DataFrame) -> float:
        con = dem[dem["es_feriado"]]["unidades_vendidas"].mean()
        sin = dem[~dem["es_feriado"]]["unidades_vendidas"].mean()
        return float(con / sin)

    def predecir(self, X, corte, horizonte, cuantil=0.50, feriados=()):
        feriados = {pd.Timestamp(f).normalize() for f in feriados}
        dias = pd.date_range(corte + pd.Timedelta(days=1), periods=horizonte)

        # z del cuantil pedido: asi el mismo modelo entrega p50, p95, p975.
        z = _z(cuantil)

        salida = {}
        for _, fila in X.iterrows():
            nivel = np.nanmean([fila["media_7"], fila["media_28"]])
            # la volatilidad reciente es la que se convierte en stock de seguridad
            sigma_dia = fila["std_14"] if not np.isnan(fila["std_14"]) else 0.0
            valores = []
            for d in dias:
                f_dow = self.factores_dow.get(d.dayofweek, 1.0)
                f_fer = self.factor_feriado if d.normalize() in feriados else 1.0
                media = nivel * f_dow * f_fer
                valores.append(max(0.0, media + z * sigma_dia))
            salida[fila["id_producto"]] = valores

        return pd.DataFrame(salida, index=dias).T.rename_axis("id_producto")

    def explicar(self, fila: pd.Series, corte, horizonte, feriados=()) -> pd.DataFrame:
        """Descompone la prediccion dia a dia. Esto es 'lo que pasa adentro'."""
        feriados = {pd.Timestamp(f).normalize() for f in feriados}
        nivel = np.nanmean([fila["media_7"], fila["media_28"]])
        filas = []
        for d in pd.date_range(corte + pd.Timedelta(days=1), periods=horizonte):
            f_dow = self.factores_dow.get(d.dayofweek, 1.0)
            f_fer = self.factor_feriado if d.normalize() in feriados else 1.0
            filas.append({
                "fecha": d.date(),
                "dia": ["Lun", "Mar", "Mie", "Jue", "Vie", "Sab", "Dom"][d.dayofweek],
                "nivel_base": round(nivel, 2),
                "x factor_dia": round(f_dow, 3),
                "x factor_feriado": round(f_fer, 3),
                "= prediccion": round(nivel * f_dow * f_fer, 1),
            })
        return pd.DataFrame(filas)


def _z(cuantil: float) -> float:
    """Cuantil de la normal estandar sin depender de scipy."""
    tabla = {0.50: 0.0, 0.80: 0.84, 0.90: 1.28, 0.95: 1.645, 0.975: 1.96, 0.99: 2.33}
    return tabla.get(round(cuantil, 3), 0.0)


# ---------------------------------------------------------------------------
# IMPLEMENTACION 2: el modelo real (todavia NO se entrena)
# ---------------------------------------------------------------------------
class LightGBMReal(ModeloDemanda):
    """Esqueleto del modelo definitivo. Se activa cuando toque entrenar.

    Diferencias con el simulador:
      * aprende los factores de los datos en vez de recibirlos calculados;
      * captura interacciones (ej. 'los viernes de quincena en bebidas') que
        el simulador multiplicativo no puede representar;
      * los cuantiles salen de objective='quantile', no de suponer normalidad.

    Estrategia DIRECTA: un modelo por horizonte, con target = suma de ventas de
    los proximos H dias. Evita que el error se acumule al predecir en cadena.
    """

    def __init__(self, horizonte: int, cuantil: float = 0.50):
        self.horizonte = horizonte
        self.cuantil = cuantil
        self.modelo = None

    def entrenar(self, X: pd.DataFrame, y: pd.Series):
        import lightgbm as lgb  # se instala cuando llegue esta etapa

        objetivo = ("tweedie" if self.cuantil == 0.50 else "quantile")
        self.modelo = lgb.LGBMRegressor(
            objective=objetivo,
            alpha=self.cuantil,          # solo aplica si objective='quantile'
            tweedie_variance_power=1.2,  # ventas: no negativas, sesgadas, con ceros
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            min_child_samples=40,        # con 115k filas evita hojas por producto
            subsample=0.8, colsample_bytree=0.8,
        )
        for c in CATEGORICAS:
            X[c] = X[c].astype("category")
        self.modelo.fit(X[COLUMNAS_MODELO], y, categorical_feature=CATEGORICAS)
        return self

    def predecir(self, X, corte, horizonte, cuantil=0.50, feriados=()):
        if self.modelo is None:
            raise RuntimeError(
                "Modelo no entrenado. Esta etapa es posterior: primero se valida "
                "el sistema con SimuladorLightGBM."
            )
        return self.modelo.predict(X[COLUMNAS_MODELO])
