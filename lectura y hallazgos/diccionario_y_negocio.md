# Diccionario de Datos, Lógica de Negocio y Clasificación en 16 Secciones

Referencia completa de [data/diccionario.xlsx](../data/diccionario.xlsx) junto con las estadísticas reales observadas en [data/entrenamiento.csv](../data/entrenamiento.csv) (`272,730` filas × `50` columnas = `ID_REGISTRO` + las `49` variables del diccionario).

---

## 1. Panorama General del Negocio y Objetivo

- **Quién genera los datos:** una entidad financiera del Perú (por `SALDO_CMAC_ENTRE_SALDOTOT` y `SOW_ENT`, el entorno es de Cajas Municipales / banca minorista). Cada fila representa un **cliente con crédito vigente (`SALDO_VIGENTE > 0`)** al cierre mensual (`FECHA`).
- **Qué predice exactamente `TARGET`:**
  > *"TARGET = 1: el cliente desembolsa un crédito en el mes siguiente **en el sistema financiero**."*
  *(No mide solo si desembolsa en nuestra entidad, sino en **cualquier** entidad regulada SBS durante el mes siguiente.)*
- **Qué se quiere hacer en la práctica:**
  - En entrenamiento tenemos 4 cierres con respuesta (`2025-05-31` a `2025-08-31`) y en [data/prueba.csv](../data/prueba.csv) tenemos `68,248` clientes vigentes al **`2025-09-30`**, para ordenar quiénes tienen mayor probabilidad (`PROBABILIDAD`) de desembolsar un crédito en **octubre de 2025**.
  - Con esa probabilidad ordenada (**ROC-AUC**), el negocio puede activar campañas proactivas de **retanqueo / ampliación**, **compra de deuda** o **retención** antes de que la competencia coloque el crédito primero.

---

## 2. Clasificación Detallada de las 50 Columnas (16 Secciones Temáticas)

Casi toda la lectura del problema gira en cruzar **dos mundos**: lo marcado como **`_ENT`** (comportamiento dentro de **nuestra entidad**) vs lo marcado como **`_RCC`** (Reporte Crediticio Consolidado de la SBS en **todo el sistema financiero**). Dividirlas en **16 bloques específicos** facilita tanto el entendimiento del negocio como la reducción de dimensionalidad (`Análisis Factorial / PCA por bloque`) o el diseño de vistas para `Naive Bayes` / `Stacking`.

### Sección 1 — Identificación y Corte Temporal (`2` cols)
- **`ID_REGISTRO`**: clave única de fila para ordenar la entrega según [data/plantilla_envio.csv](../data/plantilla_envio.csv) (no entra al modelo).
- **`FECHA`**: fecha de corte mensual (`may-25` a `ago-25` en entrenamiento; `sep-25` en prueba; el diccionario menciona la ventana `may-25` a `oct-25` porque septiembre predice desembolso en octubre).
- **Lectura:** permite validar orden temporal sin mezclar tasas base (especialmente por julio, que tuvo `28.40%` frente a ~`18.2%–19.4%` en los demás meses).

### Sección 2 — Variable Objetivo (`1` col)
- **`TARGET`**: `1` si desembolsó al menos un crédito al mes siguiente en el sistema financiero; `0` si no.
- **Lectura:** la métrica oficial **ROC-AUC** evalúa qué tan bien ordenamos de mayor a menor probabilidad dentro del corte objetivo (`sep-25`).

### Sección 3 — Avance y Ciclo de Vida de Créditos Vigentes (`5` cols)
Responde: ***¿en qué punto del calendario de pagos está el crédito que el cliente tiene hoy?***
- **`MESES_PENDIENTES_MAX`** (`0` a `236`, mediana `12` meses, `1` nulo): máximo número de meses pendientes por pagar entre los créditos vigentes.
- **`NRO_CUO_PAG_MIN`** (`0` a `80`, mediana `7` cuotas, `1` nulo): mínimo número de cuotas pagadas entre los créditos vigentes.
- **`AVANCE_CUO_TOT`** (`0%` a `100%`, mediana `38.89%`, `1` nulo): `%` de avance total en cuotas pagadas respecto al total de cuotas.
- **`AVANCE_MONTO_MAX`** (**`-155.22%` a `100%`**, mediana `34.31%`, `1` nulo): máximo `%` de avance (amortización) del monto vigente; los negativos ocurren por intereses devengados o reprogramaciones que elevan el saldo por encima del monto inicial.
- **`MESES_VIG_CREORI_MIN`** (`0.16` a `139.10`, mediana `7.84` meses, `0` nulos): mínimo de meses de vigencia del crédito original más reciente.
- **Lectura de negocio:** mide la **ventana de retanqueo**. Quien ya pagó buena parte de sus cuotas o le quedan pocos meses pendientes está listo para renovar deuda.

### Sección 4 — Estructura de Plazos en la Entidad (`2` cols)
Responde: ***¿qué tipo de horizonte de endeudamiento suele contratar con nosotros?***
- **`PLAZO_MESES_MIN_ORI`** (`0` a `5,476`, mediana `730`, `p95 = 2,202`, `0` nulos): *hallazgo crítico de datos:* pese al nombre, **viene en días** (`730 días ≈ 24 meses`, `5,476 ≈ 15 años`), por eso conviene dividirlo entre `30.4375`.
- **`PLAZO_PROM_MESES_ENT`** (`2.75` a `127.72`, mediana `18.52` meses, `274` nulos): aquí sí está expresado en meses.
- **Lectura de negocio:** diferencia clientes de créditos cortos y rotativos (capital de trabajo / consumo corto) vs préstamos largos (baja frecuencia de nuevo desembolso).

### Sección 5 — Tasas y Costo Financiero en la Entidad (`3` cols)
Responde: ***¿qué tan caro está pagando hoy su crédito frente a su propio historial?***
- **`TASA_MIN_ENT`** (`2.75%` a `75.00%`, mediana `26.60%`, `274` nulos): tasa de interés mínima histórica en la entidad.
- **`TASA_MAX_ENT`** (`7.75%` a `77.00%`, mediana `38.75%`, `274` nulos): tasa de interés máxima histórica en la entidad.
- **`TASA_MAXIMA_ACTUAL_ENT`** (`0.00` a `79.38%`, mediana `31.20%`, `0` nulos): tasa máxima de los créditos vigentes hoy.
- **Lectura de negocio:** tasa actual alta frente a su mínimo histórico o frente al mercado vuelve al cliente blanco directo de **compra de deuda** por parte de competidores (disparando `TARGET = 1` afuera).

### Sección 6 — Hábito y Recurrencia Histórica con la Entidad (`5` cols)
Responde: ***¿es un cliente acostumbrado a sacar créditos seguido o solo tuvo uno aislado?***
- **`ANTIGUEDAD_PRIMER_DESEM_ENT`** (`3.00` a `145.94`, mediana `37.10` meses, `274` nulos): meses transcurridos desde el primer desembolso en la entidad.
- **`NRO_MESES_ACTIVO_ENT_ULT60M`** (**mínimo `4`**, mediana `27`, `p95 = 60` meses, `0` nulos): todos los clientes del dataset llevan al menos 4 meses activos en los últimos 5 años.
- **`NRO_DESEMBOLSOS_ENT_ULT60M`** (`1` a `75`, mediana `2`, `p95 = 7`, `1,441` nulos): cantidad de desembolsos en 5 años; predictor directo de hábito crediticio.
- **`NRO_PRODUCTOS_ENT_ULTTOTAL`** (`1` a `10`, mediana `1`, `274` nulos): productos distintos que el cliente ha tenido en la entidad.
- **`NRO_CREDITOS_ACTUAL_ENT`** (`1` a `9`, mediana `1`, `p95 = 2`, `0` nulos): número de créditos vigentes hoy en la entidad.
- **Lectura de negocio:** la recurrencia histórica suele ser una de las señales más estables: quien ya desembolsó 4–7 veces en 60 meses tiene mucha mayor propensión a volver a hacerlo que quien solo ha tenido 1 crédito.

### Sección 7 — Volumen Monetario y Exposición en la Entidad (`3` cols)
Responde: ***¿de qué tamaño es el cliente en nuestra cartera (`S/`)?***
- **`MONTO_DESEMBOLSADO_ENT`** (`S/ 500` a `S/ 3,005,000`, mediana `S/ 25,700`, `274` nulos): monto total acumulado desembolsado en la entidad.
- **`TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL`** (`S/ 130.28` a `S/ 298,000`, mediana `S/ 7,600`, `274` nulos): tamaño promedio por desembolso en toda su historia.
- **`SALDO_VIGENTE`** (`S/ 0.12` a `S/ 973,391.85`, mediana `S/ 6,051.40`, `0` nulos): saldo vigente actual con la entidad.
- **Lectura de negocio:** permite distinguir microcréditos rotativos frecuentes de créditos grandes de menor rotación; además exactamente `274` filas comparten la misma nulidad del bloque histórico de desembolsos.

### Sección 8 — Volatilidad Absoluta del Saldo Interno (`4` cols)
Responde: ***¿qué tantos soles (`S/`) oscila su deuda con nosotros en el tiempo?***
- **`SALDO_STDDEV_ENT_ULT6M`**: desviación estándar en los últimos 6 meses (mediana `S/ 809.26`, máx `S/ 72,919.41`, `0` nulos).
- **`SALDO_STDDEV_ENT_ULT12M`**: desviación estándar en los últimos 12 meses (mediana `S/ 1,488.57`, máx `S/ 93,487.13`, `0` nulos).
- **`SALDO_STDDEV_ENT_ULT24M`**: desviación estándar en los últimos 24 meses (mediana `S/ 2,153.36`, máx `S/ 461,115.54`, `0` nulos).
- **`SALDO_STDDEV_ENT_ULT60M`**: desviación estándar en los últimos 60 meses (mediana `S/ 2,756.78`, máx `S/ 417,803.73`, `0` nulos).
- **Lectura de negocio:** si la desviación en `6M` crece frente a `12M/24M`, hubo movimientos recientes fuertes (nuevo desembolso o amortización acelerada); están muy correlacionadas entre sí (ideales para resumir con `PCA / Análisis Factorial`).

### Sección 9 — Dispersión Relativa del Saldo Interno (`4` cols)
Responde: ***¿qué tan irregular o estable es su saldo respecto a su propio nivel promedio?***
- **`SALDO_COEF_VAR_ENT_ULT6M`**: coeficiente de variación en 6 meses (mediana `0.12`, `p95 = 0.51`, máx `2.29`, `0` nulos).
- **`SALDO_COEF_VAR_ENT_ULT12M`**: coeficiente de variación en 12 meses (mediana `0.22`, `p95 = 0.69`, máx `2.83`, `0` nulos).
- **`SALDO_COEF_VAR_ENT_ULT24M`**: coeficiente de variación en 24 meses (mediana `0.33`, `p95 = 0.83`, máx `3.27`, `0` nulos).
- **`SALDO_COEF_VAR_ENT_ULTTOTAL`**: coeficiente de variación en toda su historia (mediana `0.50`, `p95 = 1.07`, máx `3.10`, `0` nulos).
- **Lectura de negocio y matemática:** un coeficiente muy bajo indica amortización lineal sin eventos recientes; uno alto indica recargas/desembolsos seguidos. Además, `SALDO_STDDEV / SALDO_COEF_VAR` recupera algebraicamente su **saldo medio** en 6M, 12M y 24M.

### Sección 10 — Elegibilidad, Riesgo y Trayectoria en el Sistema — SBS (`3` cols)
Responde: ***¿el sistema financiero le aprobaría un crédito hoy?***
- **`PEOR_CALIFICACION_RCC_ULT12M`** (`0` nulos): peor calificación SBS en los últimos 12 meses (`0.NORMAL`: `263,976` filas / ~`96.8%`, `1.CPP`: `6,690`, `4.EN PERDIDA`: `1,136`, `2.DEFICIENTE`: `595`, `3.DUDOSO`: `328`, `8.SIN CALIFICACION`: `5`).
- **`PEOR_ATRASO_RCC`** (`0` a `2,213` días, `p95 = 0`, `5` nulos): más del 95% tiene `0` días de atraso.
- **`ANTIGÜEDAD_SF`** (`0` a `229` meses, mediana `142` meses, `5` nulos): antigüedad en el sistema financiero con *tope móvil SBS* (`226` en mayo, `227` junio, `228` julio, `229` agosto) que avanza `+1` por corte.
- **Lectura de negocio:** actúa como **compuerta de aprobación**. Si el cliente cayó en mora (`PEOR_ATRASO_RCC > 0` o `DEFICIENTE/DUDOSO/PERDIDA`), su probabilidad real de desembolsar cae drásticamente.

### Sección 11 — Competencia Bancaria, Apalancamiento y Evolución — RCC (`6` cols)
Responde: ***¿cuánta deuda tiene afuera, con cuántos competidores y cómo viene evolucionando?***
- **`NROENT_TOT_RCC`** (`1` a `12` entidades, mediana `2`, `p95 = 5`, `5` nulos): número total de acreedores vigentes.
- **`SALCAP_TOT_RCC`** (`S/ 46.97` a `S/ 1,564,061.42`, mediana `S/ 20,378.25`, `5` nulos): saldo capital total en todo el sistema financiero.
- **`SOW_ENT`** (`0%` a `100%`, mediana `76.69%`, `0` nulos): participación nuestra dentro de su deuda total (*Share of Wallet*).
- **`NROENT_DIR_CONSUMO_RCC_3M`** (`0` a `11`, mediana `2`, `p95 = 4`, `6` nulos): entidades con deuda directa de consumo en los últimos 3 meses.
- **`RATIOSALDO_RCC_3M`** (`0.30` a `36,616.20`, mediana **`93.27`**, `p95 = 127.72`, `6` nulos): variación `%` del saldo en el sistema en 3 meses (`<100` indica que amortizó; `>100` indica aumento de deuda — cuidado con outliers extremos en la cola).
- **`PROM_INC_RCC_ULT60M`** (`S/ 500` a `S/ 328,999`, mediana `S/ 5,784.50`, `281` nulos): promedio de incremento de deuda en el sistema en 60 meses.
- **Lectura de negocio:** refleja el **apetito multi-entidad**. Quien solo debe a 1 entidad (`SOW_ENT = 100%`) es más pasivo; quien opera con `2–4` entidades y `SALCAP_TOT_RCC` superior a `SALDO_VIGENTE` ya sabe comparar ofertas y tomar créditos afuera.

### Sección 12 — Participación en Cajas Municipales — RCC (`2` cols)
Responde: ***¿se mueve solo en el ecosistema de Cajas o también opera con bancos grandes?***
- **`SALDO_CMAC_ENTRE_SALDOTOT`** (`0.02%` a `100%`, **mediana `100.00%`**, `5` nulos): `%` del saldo total concentrado en Cajas Municipales.
- **`SALDO_CMAC_ENTRE_SALDOTOT_3M`** (`0.08%` a `100%`, **mediana `100.00%`**, `6` nulos): promedio de los últimos 3 meses.
- **Lectura de negocio:** más de la mitad de la cartera concentra el **100%** de su deuda en Cajas Municipales. Cuando baja de `100%`, significa que ya abrió puerta con bancos o financieras tradicionales (mayor competencia por tarjetas o consumo).

### Sección 13 — Uso de Tarjetas de Crédito en el Sistema — RCC (`2` cols)
Responde: ***¿está usando líneas revolventes o tarjetas de crédito afuera?***
- **`NROENT_USO_TARJ_RCC`** (`0` a `8` entidades, mediana `0`, `p95 = 2`, `5` nulos): número de entidades donde usa tarjeta de crédito.
- **`MTOUSO_TARJETA_RCC`** (`S/ 0` a `S/ 335,195.52`, mediana `S/ 0`, `p95 = S/ 5,214.42`, `5` nulos): monto utilizado en tarjetas de crédito en el sistema.
- **Lectura de negocio:** más del 50% no usa tarjeta de crédito, pero en el segmento que sí la usa es una señal potentísima: usar líneas revolventes refleja necesidad inmediata de liquidez y suele preceder créditos en cuotas o compras de deuda de tarjeta.

### Sección 14 — Mix por Tipo de Producto en el Sistema — RCC (`2` cols)
Responde: ***¿su deuda externa es de consumo libre o por convenio (descuento por planilla)?***
- **`SALDO_CONVENIO_PROM_RCC_ULT12M`** (`S/ 0` a `S/ 336,175.48`, mediana `S/ 0`, `p95 = S/ 68,675.13`, `5` nulos): saldo promedio de créditos por convenio en 12M.
- **`SALDO_CONSUMO_PROM_RCC_ULT3M`** (`S/ 0` a `S/ 1,043,991.96`, mediana `S/ 7,066.64`, `p95 = S/ 49,752.58`, `5` nulos): saldo promedio de consumo en el sistema en 3M.
- **Lectura de negocio:** los créditos por **convenio** suelen tener descuento directo en planilla, tasas más bajas y menor rotación comercial; la deuda de **consumo** común suele ser más dinámica y propensa a nuevos desembolsos.

### Sección 15 — Capacidad Económica (`1` col)
- **`INGRESO`** (`S/ 435` a `S/ 75,000`, mediana `S/ 2,568`, `p95 = S/ 5,819`, `1,547` nulos): ingreso mensual declarado del cliente.
- **Lectura de negocio:** por sí solo no basta; su verdadero valor aparece al cruzarlo como **apalancamiento (`SALCAP_TOT_RCC / INGRESO`, `MTOUSO_TARJETA_RCC / INGRESO`)** para ver si al cliente todavía le queda margen de capacidad de pago.

### Sección 16 — Perfil Demográfico y Estabilidad Socioeconómica (`5` cols)
- **`EDAD`** (`18` a `92`, mediana `39`, `0` nulos)
- **`GENERO`** (`0` nulos): `M` (`159,873`) / `F` (`112,857`)
- **`ESTADO_CIVIL`** (`0` nulos): `SOLTERO` (`193,978`), `CONVIVIENTE` (`34,872`), `CASADO` (`30,082`), `SEPARADO` (`7,884`), `DIVORCIADO` (`3,447`), `VIUDO` (`2,467`)
- **`TIPO_VIVIENDA`** (`22` nulos): `Familiar` (`153,507`), `Propia Cancelada` (`99,846`), `Alquilada` (`17,164`), `Propia no cancelada` (`1,921`), `En Anticresis` (`270`)
- **`NIVEL_EDUCATIVO`** (`3,119` nulos): `Secundaria` (`174,251`), `Superior` (`51,068`), `Técnica` (`27,200`), `Primaria` (`13,890`), más categorías menores (`Bachiller`, `Estudiante`, `Egresado`, `Iletrado`, `Inicial`)
- **Lectura de negocio:** aporta estabilidad laboral/residencial y permite segmentar perfiles de consumo (por ejemplo, jóvenes solteros en vivienda familiar vs adultos con vivienda propia o educación superior).

---

## 3. La Idea Central de Negocio que Resume el Problema

El `TARGET` no crece de forma lineal con la deuda ni con las entidades; suele comportarse como **capacidad + necesidad + elegibilidad**:
1. **Si no es elegible** (Sección 10: `PEOR_ATRASO_RCC` alto o calificación `DEFICIENTE/DUDOSO/PERDIDA`), las entidades no le aprueban desembolsos -> `TARGET` cae.
2. **Si es demasiado conservador o inactivo afuera** (Secciones 6, 11 y 13: `SOW_ENT = 100%`, sin tarjetas, 1 solo desembolso histórico, deuda convenio estable), casi no rota -> `TARGET` bajo.
3. **El cliente que sí desembolsa** suele combinar: buena calificación (`0.NORMAL`), necesidad/apetito activo (uso de tarjetas en Sección 13, varios desembolsos en Sección 6, deuda repartida en Sección 11 o avance alto de cuotas en Sección 3) y margen suficiente en `INGRESO` (Sección 15) para tomar un nuevo crédito.
