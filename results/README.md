# Guía de resultados

Los archivos de este directorio se calculan sin conexión. Los registros experimentales aportados están en [data](../data/README.md). El [artículo](../paper/bloch-sat.pdf) desarrolla las hipótesis y las demostraciones. Las probabilidades de los CSV se guardan en escala de 0 a 1. Los ángulos con el sufijo `_deg` están en grados.

| Archivo | Contenido | Referencia del artículo |
|---|---|---|
| [rounds-17.csv](rounds-17.csv) y [rounds-8.csv](rounds-8.csv) | Votos, cortes, medias y pruebas binomiales a partir de los registros entregados | Tabla 1 y figura 3 |
| [records.json](records.json) | Palabras, ajustes, cotas de discriminación y coste necesario para un 95 % de éxito por mensaje | Tablas 2 y 3, ecuaciones 7 a 9 |
| [kingston-model.json](kingston-model.json) | Coeficientes de respuesta de una simulación local con FakeKingston y Aer | Sección 5 |
| [probabilities.csv](probabilities.csv) | Probabilidades calculadas mediante colas binomiales para las palabras fijas | Tabla 4 |
| [monte-carlo.csv](monte-carlo.csv) | 48 comparaciones bajo el mismo presupuesto de mediciones | Tabla 5 |
| [coherent.csv](coherent.csv) y [coherent-cuts.csv](coherent-cuts.csv) | Presupuesto de acceso a la señal, éxito y fallos por ronda | Tabla 6 |
| [grover.csv](grover.csv) | Verificación de muestras de seis controles ideales de Grover sobre CNF pequeñas | Tabla 7 |

## Leer los registros

En `rounds-17.csv` cada `prefix` contiene los votos anteriores. `mid_deg` es el corte realmente usado. `ideal_p1`, `expected_ones`, `z` y `p_two_sided` corresponden a ese circuito. El campo `on_true_path` indica si el prefijo previo seguía siendo correcto al empezar la ronda. Abre las columnas binarias como texto para conservar ceros iniciales.

Los campos `correct_path_mid_deg` y `correct_path_p1` describen la trayectoria hipotética con todos los votos previos correctos. `miss_given_correct_prefix` es la probabilidad condicional de equivocarse en ese punto. `first_miss_probability` incorpora además la probabilidad de llegar sin errores. Los ceros y unos exactos en colas extremas pueden deberse al redondeo de coma flotante.

## Comparar simulaciones

- `population=fixed` usa el mensaje concreto de 8 o 17 bits. `uniform` sortea mensajes independientes con reemplazo. Cada modelo usa 200 000 ensayos de 8 bits o un millón de 17 bits por población. Las tres reglas de lectura comparten los conteos de cada ensayo.
- `exact_rate` y `uniform_success` miden la frecuencia de palabras enteras correctas. `mean_bit_accuracy` mide la fracción media de bits acertados. `mean_abs_circular_deg` promedia la distancia más corta entre centros de celdas en el círculo.
- `wilson_low` y `wilson_high` delimitan el intervalo de Wilson del 95 % para la tasa de éxito exacto en las simulaciones. Su alcance se limita a la variabilidad de muestreo bajo el modelo elegido.
- En `coherent.csv`, `visibility_per_call=1` es el control ideal. Las demás filas usan un modelo de pérdida de contraste por llamada. `fixed_success` se calcula con probabilidades condicionales. `uniform_success` se estima por simulación con otra semilla. `inverse_calls` ya está incluido en `calls`. En `coherent-cuts.csv` dos potencias separadas por `+` indican dos circuitos en la misma ronda.

Las simulaciones de copias y de acceso coherente usan secuencias pseudoaleatorias distintas. Las pequeñas diferencias entre sus estimaciones de control ideal son esperables. Para regenerar los archivos, sigue el [orden de ejecución](../README.md#reproducir-el-artículo).
