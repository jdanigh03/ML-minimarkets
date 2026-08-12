# Sistema de Gestión de Inventarios para Minimarkets

Modelo de gestión de inventarios con predicción de demanda. Calcula los indicadores
clásicos (ABC, EOQ, stock de seguridad, punto de reorden), pronostica la demanda futura
y genera alertas de reabastecimiento y de vencimiento.

> **Estado:** simulación del mecanismo. Todavía no se entrena ningún modelo — ver
> [CONTEXTO.md](CONTEXTO.md) para el diseño completo y las decisiones pendientes.

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
python src/simulacion.py      # recorrido paso a paso en consola
python src/tablero.py         # genera public/index.html
```

El tablero es un **único archivo HTML autocontenido** (~850 KB) con los 32 establecimientos
embebidos. Se abre con doble clic: no necesita servidor, internet ni librerías externas.

## Publicar en Vercel

El sitio es estático. Python corre **en tu máquina**, no en Vercel: se publica el HTML
ya generado.

1. **Regenerá el tablero** cada vez que cambien los datos o el código:

   ```bash
   python src/tablero.py
   ```

2. **Subí los cambios** (`public/index.html` debe quedar versionado):

   ```bash
   git add -A && git commit -m "Actualiza tablero" && git push
   ```

3. **Conectá el repositorio en Vercel** → *Add New Project* → importá el repo.
   Dejá el framework en **Other**; `vercel.json` ya indica que se publique `public/`.
   No configures *Build Command* ni *Install Command*.

Cada `git push` vuelve a desplegar automáticamente.

### Alternativa: desplegar sin repositorio

```bash
npx vercel --prod
```

## Estructura

```
├── public/index.html                    generado — es lo que publica Vercel
├── src/
│   ├── config.py                        parámetros ajustables
│   ├── carga.py                         Excel → DataFrames
│   ├── features.py                      variables que entran al modelo
│   ├── modelo.py                        simulador + esqueleto de LightGBM
│   ├── inventario.py                    EOQ, stock de seguridad, ROP, semáforos
│   ├── pipeline.py                      motor de cálculo
│   ├── simulacion.py                    presentación en consola
│   ├── tablero.py                       genera el HTML
│   └── plantilla.html                   plantilla del tablero
├── Base Datos Modelo Inventarios FINAL.xlsx
├── CONTEXTO.md                          diseño del modelo y decisiones
└── vercel.json
```

## Nota sobre los datos

El archivo Excel (~6,8 MB) se versiona porque es la fuente que reproduce todos los
resultados. **No se publica en el sitio**: Vercel solo sirve `public/`, así que el libro
no queda accesible desde la web.
