# Lectura angular en un qubit de Bloch

[Artículo en PDF](paper/bloch-sat.pdf) · [LaTeX en inglés](paper/bloch-sat.tex) · [Notebook ejecutado](experimentos.ipynb) · [Datos de IBM aportados](data/README.md) · [Resultados reproducibles](results/README.md)

Este repositorio reconstruye una lectura de fase por particiones sucesivas y compara varias mediciones. También contiene un experimento independiente con Grover convencional sobre fórmulas CNF pequeñas. **El trabajo no demuestra un algoritmo general de SAT en tiempo lineal.** La fase de los experimentos de lectura procede de una palabra de prueba conocida. El circuito para CNF recibe las cláusulas directamente.

## Qué pasó en la sexta ronda

La palabra `10100100101010011` se preparó a 231,5574646°. Tras cinco votos correctos, el corte fue 230,625°. Se observaron **2058 ceros y 2038 unos**. El modelo ideal predice 2081,33 unos y una probabilidad de voto incorrecto del **15,24 %**, condicionada al prefijo correcto. Un empate vota cero.

La séptima comparación se hizo a 227,8125° porque el voto anterior había descartado el intervalo correcto. El análisis sigue esa trayectoria. Las tres lecturas siguientes reutilizan los mismos 69 632 resultados individuales, agrupados por ronda.

| Regla | Palabra recuperada | Bits correctos |
|---|---|---:|
| Mayoría original | `10100011111101101` | 8/17 |
| Ajuste de la fase con todas las rondas | `10100100001001110` | 12/17 |
| Ajuste desde la ronda 3, tras seleccionar el cuadrante | `10100100001110011` | 15/17 |

El último ajuste es retrospectivo. Siguen fallando los bits 9 y 12 y la palabra completa es incorrecta. La probabilidad ideal de recuperar **toda** la palabra con la mayoría original es del 0,16785 % para este mensaje. El [artículo](paper/bloch-sat.pdf) distingue el acierto por bit, el éxito exacto y el error angular.

## Empezar sin cuenta de IBM

En Python 3.12, desde la terminal de Linux o macOS, ejecuta lo siguiente.

```bash
git clone https://github.com/PolloXDDD/bolch-sat.git
cd bolch-sat
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py replay --bits 17
python run.py replay --bits 8
```

En PowerShell, activa el entorno con `.\.venv\Scripts\Activate.ps1`. Para usar [experimentos.ipynb](experimentos.ipynb) instala `python -m pip install jupyterlab` y lanza `jupyter lab experimentos.ipynb` desde la raíz del repositorio. La ejecución física está desactivada en el notebook por defecto.

## Circuitos

### Lectura de copias independientes

Cada llamada con `--local` usa el simulador ideal de Qiskit. Estas tres ejecuciones mantienen 4096 mediciones por ronda y 17 rondas. El programa acepta palabras de 1 a 24 bits. También admite un ángulo de preparación en grados con `--phase-deg` y `--bits`.

```bash
python run.py angle --local --word 10100100101010011 --method notebook --shots 4096
python run.py angle --local --word 10100100101010011 --method direct --shots 4096
python run.py angle --local --phase-deg 231.55746459960935 --bits 17 --method balanced --shots 4096
```

- `notebook` conserva el bloque de dos qubits y dos fases controladas del experimento original.
- `direct` mide el primer qubit. Las probabilidades ideales coinciden con las del bloque original.
- `balanced` reparte los shots en dos mitades. Invierte la lectura física de la segunda y corrige sus etiquetas para compensar el sesgo de lectura.

`--record medicion.csv` escribe los conteos en un archivo nuevo y guarda cada ronda conforme termina. `--seed` controla el muestreo local y la semilla de compilación. Los resultados de una QPU física pueden variar.

### Acceso coherente a una operación de fase

```bash
python run.py coherent --local --scheme ramsey --word 1010 --calls 128
python run.py coherent --local --scheme guarded --word 1010 --calls 128
python run.py coherent --local --scheme reflections --word 1010 --calls 128
```

Aquí `--calls` fija los usos de la señal por ronda, incluidas las llamadas inversas en `reflections`. Se acepta una potencia de dos entre 2 y 4096. Repetir una puerta requiere acceso adicional a la fuente. A igualdad de llamadas, los esquemas tienen distinta profundidad y cantidad de shots. La [tabla de presupuestos](results/coherent.csv) recoge esas diferencias. Programar una fase conocida en IBM sirve como control de laboratorio.

### Grover sobre CNF pequeñas

```bash
python run.py grover --local --cnf examples/unique-01.cnf --iterations 1 --shots 1024
python run.py grover --local --cnf examples/alternating.cnf --iterations 3 --shots 1024
python run.py grover --local --cnf examples/multiple.cnf --iterations 1 --shots 1024
```

El programa lee DIMACS con 1 a 8 variables y hasta 8 cláusulas. Usa un qubit por variable y otro por cláusula. `--iterations` admite valores de 0 a 16. El oráculo reversible se genera a partir de las cláusulas sin calcular antes las soluciones. El programa revisa las asignaciones medidas en el orden `x1…xn`.

- **SAT** incluye un testigo verificado.
- **UNKNOWN** indica que ninguna muestra pasó la verificación. Esto también puede suceder con una fórmula satisfacible. Prueba `multiple.cnf` con cero y con una iteración.

## Ejecutar en IBM Quantum

Sin `--local`, los modos `grover`, `angle` y `coherent` solicitan acceso a una QPU. `python run.py` inicia por defecto la prueba de Grover con `unique-01.cnf`. `replay` siempre funciona sin conexión.

```bash
python run.py grover --cnf examples/unique-01.cnf --iterations 1 --shots 1024
python run.py angle --method balanced --word 1010 --shots 4096 --record medicion.csv
```

1. Usa una terminal privada. El programa pide la clave de API mediante `getpass`, admite hasta tres intentos y permite cancelar con `salir`. El código no imprime la clave ni la guarda en un archivo de cuenta. Nunca la pongas en un comando, en un notebook ni en GitHub.
2. Se selecciona una QPU operativa disponible para la cuenta. Puedes especificar `--instance` con el CRN de tu instancia y `--backend ibm_kingston` si tienes acceso a ese dispositivo. En lectura angular, `--layout 0` fija un qubit y `--layout 1 0` fija dos adyacentes para `notebook`. El último índice indica el qubit medido.
3. Revisa dispositivo, trabajos y presupuesto. Escribir **ENVIAR** autoriza esa ejecución. Los trabajos pueden consumir cuota o generar cargos. La lectura adaptativa envía un trabajo por ronda. Antes de reintentar tras una interrupción, comprueba los identificadores en IBM para evitar envíos duplicados.

La integración se comprobó con `SamplerV2` en modo de prueba local. Los únicos datos físicos publicados proceden de los registros aportados. Consulta la [guía de IBM Quantum](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/hello-world) y la [referencia de Runtime](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/qiskit-runtime-service).

## Reproducir el artículo

Los siguientes comandos vuelven a generar los resultados sin credenciales. Las simulaciones completas de Monte Carlo pueden tardar varios minutos. Los scripts escriben en `results/` y conservan intactos los registros en `data/`.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m scripts.kingston
python -m scripts.study
python -m scripts.coherence_study
```

Con TeX Live y `latexmk` instalados, ejecuta `cd paper` y después `latexmk -pdf bloch-sat.tex`. El archivo LaTeX incluye las figuras y referencias. Los scripts regeneran las tablas numéricas en CSV y JSON. La maquetación del artículo conserva las cifras redondeadas de esta edición.
