# CONTEXTO DEL PROYECTO — Modelo de Gestión de Inventarios para Minimarkets

> Documento de contexto para no perder el hilo entre sesiones.
> Estado: **simulación del sistema construida y funcionando. Todavía NO se entrena ningún modelo.**
> Fecha de análisis: 2026-08-12.

## Estado actual del código (`src/`)

Sistema de demostración que recorre el flujo completo con los datos reales, sin entrenar:

| Archivo | Rol |
|---|---|
| `src/config.py` | Parámetros discutibles: tienda demo, horizonte, feriados, nivel de servicio por ABC, umbrales |
| `src/carga.py` | Excel → DataFrames, normalización de nombres (tildes, `Nº`, espacios dobles), tipos |
| `src/features.py` | **Lo que ENTRA**: matriz X de 22 variables + lista explícita de variables prohibidas por fuga |
| `src/modelo.py` | **Lo que PASA DENTRO**: interfaz `ModeloDemanda`, `SimuladorLightGBM` (hoy) y `LightGBMReal` (después) |
| `src/inventario.py` | **Lo que SALE**: demanda en lead time, SS por ML y clásico, ROP, EOQ, semáforos, riesgo de vencimiento |
| `src/pipeline.py` | Motor: calcula todo una vez y lo devuelve como datos (lo consumen consola y web) |
| `src/simulacion.py` | Presentación en **consola**: 6 etapas, entrada → interior → salida → decisión → alertas → tablero |
| `src/tablero.py` + `src/plantilla.html` | Presentación **web**: genera `public/index.html` autocontenido |

```bash
python src/simulacion.py      # recorrido didáctico en consola
python src/tablero.py         # genera public/index.html (abrir con doble clic)
```

**Despliegue:** sitio estático en Vercel. Python corre en la máquina local, no en Vercel;
se publica el HTML ya generado. `vercel.json` fija `outputDirectory: "public"`, de modo que
el Excel y el código fuente **no** quedan accesibles desde la web. Instrucciones en
[README.md](README.md). Repo: `github.com/jdanigh03/ML-minimarkets`.

Requiere `pandas` + `openpyxl` (instalados). `lightgbm` **no** hace falta todavía.
El HTML (~850 KB) trae los 32 establecimientos embebidos: el selector de tienda y de producto
funcionan sin volver a ejecutar Python, sin servidor y sin internet.

Resultado sobre EST-01 (Chitimarket), corte 2026-05-31: 1 producto crítico, 6 en punto de reorden, 9 lotes en riesgo de vencimiento por Bs 5.066, inventario valorado en Bs 38.908.

---

## 1. Objetivo (una frase)

Construir en Python un modelo de gestión de inventarios que reciba los datos históricos de ~30 productos por minimarket, calcule los indicadores clásicos (ABC, EOQ/VCE, stock de seguridad, punto de reorden, rotación), use **Machine Learning para predecir la demanda futura** y, con esa predicción más las fechas de vencimiento, genere **alertas semáforo y recomendaciones** de qué controlar, cuándo reabastecer y cuánto pedir.

**Alcance real (importante):** es una **tesis / prueba de concepto**, no un software comercial. Se debe demostrar que los cálculos funcionan, entrenar y validar el modelo predictivo, y mostrar cómo se verían las recomendaciones y un tablero sencillo. La implementación en un minimarket real se plantea como propuesta escrita, no como producto.

**Problema de negocio:** hoy el control es manual/empírico → dos fallas: comprar de más (vencimiento y capital inmovilizado) o comprar de menos (quiebre de stock y venta perdida).

---

## 2. Datos disponibles

Archivo único: `Base Datos Modelo Inventarios FINAL.xlsx` (~6.8 MB, 8 hojas). Ya existe y está construido — **el trabajo de Excel ya está hecho**; Python entra a automatizar y a predecir.

**Escala:** 32 establecimientos × 30 productos = **960 series producto-tienda**. Los `ID Producto` (SKU-0001…SKU-0960) **no se repiten entre establecimientos**, pero los 30 `Nombre Producto` sí son los mismos en todas las tiendas (30 nombres únicos).

### Hojas

| Hoja | Filas | Contenido |
|---|---|---|
| `0_Establecimientos` | 32 | `ID_Establecimiento` (EST-01…EST-32), `Nombre_Establecimiento` |
| `00_Diccionario_Datos` | 32 | Diccionario de datos + claves de join (leer con `skiprows=2`) |
| `1 Catalogo Productos` | 960 | Maestro: categoría, perecibilidad, costos, precio, proveedor |
| `2 Historial Pedidos` | 10 527 | Pedidos con fechas solicitud/promesa/recepción y cantidades |
| `3 Demanda Historica` | 115 200 | **Ventas diarias** por SKU-tienda (núcleo del ML) |
| `4 Lotes Vencimientos` | 4 347 | Lotes con fecha de ingreso, vencimiento, cantidad |
| `5 KPIs Financieros` | 964 | KPIs ya calculados en Excel (leer con `skiprows=2`) |
| `6 Clasificacion ABC` | 964 | ABC ya calculada en Excel (leer con `skiprows=2`) |

### Detalle por hoja

**`1 Catalogo Productos`** — `ID Establecimiento`, `Nombre Establecimiento`, `ID Producto`, `Nombre Producto`, `Categoría`, `Tipo Perecibilidad`, `Costo Unitario (Bs)`, `Precio Venta (Bs)`, `Costo Pedido (Bs)`, `Costo Mantenimiento % (anual)`, `Proveedor`.
- Categorías (9): Bebida, Lácteo, Abarrote, Panificado, Embutido, Snack, Golosina, Cuidado Personal, Limpieza.
- Perecibilidad (3): Perecedero, Semi-perecedero, Durable.
- Moneda: **Bolivianos (Bs)** → contexto Bolivia.

**`2 Historial Pedidos`** — `Nº Pedido`, `Fecha Solicitud`, `Fecha Promesa Entrega`, `Fecha Recepción Real`, `Cantidad Pedida`, `Diferencia de Promesa Recepcion Dias` (retraso vs. promesa), `Diferencia de Solicitud Recepcion Dias` (**lead time real**).
- Rango: 2025-06-02 → 2026-05-30.
- **Lead time real: media 4.07 días, sd 1.99, rango 1–11.** ← esta variabilidad es la que alimenta el stock de seguridad.
- Retraso vs. promesa: media 0.08 días, sd 1.44, rango −2 a +6 (proveedores casi puntuales en promedio, pero con dispersión).

**`3 Demanda Historica`** (hoja clave) — `Fecha`, `Unidades Vendidas`, `Día de la Semana`, `Es Feriado`, `Stock Disponible Fin Periodo`, `Hubo Quiebre`.
- Rango: **2026-02-01 → 2026-05-31 = 120 días consecutivos** por serie. 120 × 960 = 115 200 filas.
- Ventas: media 15.06 u/día, mediana 12, sd 13.6, máx 188, mín 0.
- **Quiebres: solo 13 registros de 115 200** → la demanda prácticamente no está censurada; no hace falta corregir por venta perdida.
- **Estacionalidad semanal fuerte y clara:** Vie 18.7 · Sáb 17.9 · Dom 15.2 · Lun 13.6 · Mar 13.6 · Mié 13.2 · Jue 13.2 u/día promedio.
- **Efecto feriado fuerte:** feriado 21.7 vs. normal 14.8 u/día (+47 %). 3 840 filas marcadas como feriado.
- **Sin tendencia mensual apreciable:** promedios diarios agregados feb 14 592 · mar 14 193 · abr 14 367 · may 14 703.
- Autocorrelación (ejemplo SKU-0001): lag-7 ≈ 0.47, lag-1 ≈ 0.27 → **la señal dominante es el día de la semana**, no la inercia día a día.

**`4 Lotes Vencimientos`** — `Nº Lote`, `Fecha Ingreso`, `Fecha Vencimiento`, `Cantidad Lote`, `Cantidad Vendida Antes Vencer`. Media 4.5 lotes por SKU-tienda (rango 3–6). Permite calcular merma real (`Cantidad Lote − Cantidad Vendida Antes Vencer`).

**`5 KPIs Financieros`** — nomenclatura de **Robles Román (2012, cap. 5)**, ya calculada en Excel: `CU` costo unitario, `CP` costo pedido, `CM` % mantenimiento anual, `CA` consumo anual estimado, `CDU` consumo diario, `VCE` volumen de compra económico (= EOQ), `PVFPR dias`, `PVFSR dias`, `RIM` reserva de inventario (= stock de seguridad), `NINP` punto de reorden, `PIM` promedio de inventario (Bs), `CMIM` costo de mantenimiento (Bs/año).
- Ejemplo SKU-0001 (Coca-Cola 2L, EST-01): CU 10.84 · CP 10.94 · CM 2.48 % · CA 9 806.3 · CDU 26.87 · VCE 893.4 · RIM 0.00 · NINP 110.83 · PIM 4 842.12 · CMIM 120.08.
- ⚠️ Observación: `RIM = 0` y `PVFPR = 0` en esa fila. Hay que revisar cómo se definió la reserva en Excel; probablemente el stock de seguridad quedó sin variabilidad de demanda incorporada. **Punto a discutir con la tutoría antes de replicar la fórmula en Python.**

**`6 Clasificacion ABC`** — `CA Consumo Anual`, `CU`, `Valor Anual (Bs)`, `% Acumulado Valor`, `Clase ABC`. Método: Pareto por valor anual (Dickie, 1951).

### Notas técnicas de lectura
- Encoding con acentos: los nombres de columna traen tildes y `ñ` (`Categoría`, `Día  de la Semana` — **ojo: doble espacio**, `Nº Pedido`, `Fecha Recepción Real`). Conviene **normalizar los nombres de columna** a snake_case sin acentos al cargar.
- Hojas `00`, `5` y `6` traen título y fila en blanco antes del encabezado → `skiprows=2`.
- Booleanos vienen como texto `'Sí'`/`'No'` (`Es Feriado`, `Hubo Quiebre`) → convertir.
- Dependencia necesaria: `openpyxl` (ya instalada en el entorno durante este análisis).

---

## 3. Arquitectura funcional

```
Excel  →  Carga y limpieza  →  Indicadores clásicos (ABC, EOQ, SS, ROP, rotación)
                                        ↓
                            ML: pronóstico de demanda por SKU-tienda
                                        ↓
                    Necesidad futura vs. stock actual + lotes/vencimientos
                                        ↓
                        Alertas semáforo  +  recomendaciones  →  dashboard
```

### Módulos propuestos
1. **`carga.py`** — Excel → DataFrames, normalización de nombres, tipos, joins por (`ID Establecimiento`, `ID Producto`).
2. **`limpieza.py`** — faltantes, fechas incoherentes (recepción < solicitud), duplicados, valores negativos o imposibles, precio < costo, series con huecos de fecha.
3. **`indicadores.py`** — ABC, EOQ/VCE, stock de seguridad, punto de reorden, inventario promedio, costos de mantenimiento, rotación, días de inventario, indicadores de vencimiento. Debe **reproducir los valores de las hojas 5 y 6** como test de validación.
4. **`modelo_ml.py`** — pronóstico de demanda (ver sección 4).
5. **`alertas.py`** — semáforos de stock y de vencimiento, priorización.
6. **`dashboard.py`** — tabla + tarjetas resumen (Streamlit recomendado; alternativa: notebook con tablas y gráficos).

---

## 4. Diseño del Machine Learning (núcleo del proyecto)

### 4.1 Definición del problema
- **Tarea:** pronóstico de series de tiempo, regresión con horizonte múltiple.
- **Unidad de predicción:** una serie por par (establecimiento, SKU) → 960 series de 120 puntos diarios.
- **Objetivo (target):** `Unidades Vendidas` diarias.
- **Horizonte relevante:** el que exige la decisión de inventario = **lead time (≈4–5 días, hasta 11 en la cola) + periodo de revisión**. Un horizonte de **7 y 14 días** cubre el caso y encaja con el ciclo semanal.
- **Lo que el modelo NO hace:** no calcula el EOQ ni el stock de seguridad. El ML **solo predice la demanda**; esa predicción alimenta las fórmulas clásicas.

### 4.2 Restricción central: los datos son cortos y anchos
120 días por serie es **poco para modelos por-serie** (ARIMA/SARIMA/Prophet por SKU: ~17 ciclos semanales, cero información anual, imposible capturar estacionalidad mensual o anual). Pero 960 series × 120 = 115 200 filas es **suficiente para un modelo global**.

**→ La decisión de diseño correcta es un modelo global** (un solo modelo entrenado sobre todas las series, con el SKU/categoría/tienda como variables), no 960 modelos independientes. Esto está justificado por el tamaño de los datos, no por sofisticación.

### 4.3 Modelos a comparar (de simple a complejo)
Se comparan y se justifica la elección con métricas, no por preferencia:

| Nivel | Modelo | Rol |
|---|---|---|
| Baseline 0 | Media móvil 7 días | Piso mínimo |
| Baseline 1 | **Naive estacional** (venta del mismo día de la semana anterior) | Baseline duro dado el patrón semanal — cualquier modelo debe superarlo |
| Clásico | Holt-Winters / SARIMA con estacionalidad 7 | Referencia estadística por serie |
| **Candidato principal** | **Gradient boosting global (LightGBM o XGBoost)** con variables de calendario y rezagos | Maneja 960 series, no linealidades, feriados y categorías |
| Alternativa | Regresión lineal / Ridge con dummies de día y feriado | Interpretable, buena para la tesis |
| Descartar salvo justificación | LSTM / redes neuronales | 120 días por serie no lo justifican; riesgo de sobreajuste y de no superar al boosting |

### 4.4 Variables (features)
- **Calendario:** día de la semana (dummies), `Es Feriado`, día del mes, semana del año, indicador fin de semana, quincena/fin de mes (relevante en retail por cobro de sueldos).
- **Rezagos:** lag 1, 2, 3, 7, 14 de unidades vendidas.
- **Ventanas móviles:** media y desviación de 7, 14 y 28 días; media del mismo día de la semana en las últimas 4 semanas.
- **Producto:** categoría, tipo de perecibilidad, precio, costo, margen, clase ABC.
- **Tienda:** ID establecimiento (efecto de nivel), venta media histórica de la tienda.
- ⚠️ **Nunca usar como feature:** `Stock Disponible Fin Periodo` ni `Hubo Quiebre` del mismo día ni de días futuros — son posteriores a la venta y provocarían **fuga de información (leakage)**. Si se usan, solo rezagados.

### 4.5 Validación
- **Partición temporal, nunca aleatoria.** Train: 2026-02-01 → 2026-04-30. Test: 2026-05-01 → 2026-05-31 (últimos 31 días, ~26 % de los datos).
- **Backtesting de origen deslizante** (rolling origin) con 3–4 orígenes dentro del periodo, prediciendo 7 días adelante cada vez.
- Los rezagos en el horizonte de predicción deben construirse **sin usar valores reales futuros** (predicción recursiva o modelo directo por horizonte; el **modelo directo por horizonte** es más simple y evita acumulación de error).
- **Métricas:** MAE y RMSE en unidades; **WAPE** (mejor que MAPE aquí porque hay días con venta 0); comparación explícita contra el naive estacional (skill score). Reportar por clase ABC y por categoría, no solo global.

### 4.6 Puente ML → decisión de inventario (la parte que da valor a la tesis)
Este es el diferencial frente a un Excel: **la incertidumbre del pronóstico reemplaza a los supuestos fijos**.

1. **Demanda durante el lead time** = suma del pronóstico de los próximos *LT* días (con *LT* estimado de la hoja 2 por proveedor/producto).
2. **Stock de seguridad.** Dos vías, presentar ambas:
   - *Clásica:* `SS = z · √(LT·σ_d² + d̄²·σ_LT²)` — usa la variabilidad de la demanda **y la del lead time** (σ_LT ≈ 1.99 días, dato real disponible). Nivel de servicio z diferenciado por clase ABC (p. ej. A 97.5 %, B 95 %, C 90 %).
   - *Basada en ML:* pronóstico por **cuantiles** (LightGBM con `objective='quantile'`, p. ej. q=0.95). El SS sale como `cuantil_0.95 − pronóstico_medio` sobre el lead time. Es el aporte metodológico más fuerte del trabajo.
3. **Punto de reorden** `ROP = demanda_pronosticada_LT + SS`. Aquí el ejemplo del tutor: si Coca-Cola llega al ROP, el sistema avisa.
4. **Cantidad a pedir:** EOQ/VCE recalculado con la demanda anualizada **pronosticada** en lugar de la histórica.
5. **Riesgo de vencimiento:** para cada lote, `demanda_pronosticada(hasta fecha_vencimiento)` vs. `cantidad_en_lote`. Si el pronóstico acumulado < cantidad del lote → hay riesgo de merma cuantificado en unidades y en Bs. Esto convierte el semáforo de vencimiento en una **estimación numérica**, no en una regla arbitraria de días.

### 4.7 Reglas de alerta
**Stock:**
- 🟢 Verde: `stock > ROP` → nivel normal.
- 🟡 Amarillo: `SS < stock ≤ ROP` → próximo a punto de reorden, programar pedido.
- 🔴 Rojo: `stock ≤ SS` → pedir ya (riesgo de quiebre).

**Vencimiento** (usar el pronóstico, no solo los días restantes):
- 🟢 Verde: se venderá todo el lote antes de vencer con holgura.
- 🟡 Amarillo: la venta proyectada cubre el lote justo / margen ajustado.
- 🔴 Rojo: la venta proyectada **no** cubre el lote antes de la fecha de vencimiento → priorizar (promoción, exhibición, no reponer).

**Priorización final:** ordenar por **impacto en Bs** (unidades en riesgo × costo unitario), cruzado con la clase ABC. Un producto A en amarillo puede importar más que un C en rojo.

---

## 5. Entregables

1. Notebook o scripts que carguen el Excel y produzcan los indicadores para las 960 combinaciones, **validados contra las hojas 5 y 6**.
2. Comparativa de modelos de pronóstico con tabla de métricas y justificación de la elección.
3. Tabla de recomendaciones por producto (estado, ROP, cantidad sugerida, riesgo de vencimiento).
4. Dashboard sencillo:
   - Tarjetas: productos críticos / próximos a vencer / a reabastecer.
   - Tabla: Producto · Stock · Punto de reorden · Días a vencimiento · Estado.
5. Esquema visual del flujo (Excel → Python → indicadores → ML → predicción → alertas/dashboard) para presentar.

---

## 6. Decisiones abiertas / a confirmar

- **Alcance de la demostración:** ¿se modelan los 32 establecimientos o se toma 1 tienda (30 productos) como caso de estudio y el resto como validación? *Recomendación: entrenar el modelo global con las 32 tiendas (más datos, mejor modelo) pero presentar el dashboard y las recomendaciones para 1 tienda, para que sea legible.*
- **`RIM = 0` en la hoja 5:** confirmar cómo definió la tutoría el stock de seguridad en Excel antes de replicarlo.
- **Fuente del "stock actual"** para las alertas: `Stock Disponible Fin Periodo` del último día (2026-05-31) de la hoja 3.
- **Nivel de servicio** por clase ABC: valores a fijar y justificar.
- Herramienta del dashboard: Streamlit vs. notebook.

---

## 7. Referencias del marco teórico ya presentes en los datos
- Robles Román, C. (2012), cap. 5 — fórmulas de KPIs financieros de inventario (nomenclatura CU, CP, CM, CA, CDU, VCE, RIM, NINP, PIM, CMIM).
- Dickie, H. F. (1951) — clasificación ABC / principio de Pareto.
