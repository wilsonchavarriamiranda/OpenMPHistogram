# Laboratorio #5 - Histograma Paralelo con OpenMP
# Wilson Chavarría Miranda C22114
# Fabricio Padilla Madrigal C35837

## Introducción

En este laboratorio se implementó el cálculo de un histograma sobre un dataset usando OpenMP. La idea fue evitar condiciones de carrera sin usar primitivas de sincronización como `atomic`, `critical` o `reduction`, aplicando en su lugar consolidación diferida.

El dataset se construyó con valores aleatorios entre 0 y B-1, con B entre 16 y 20 cubetas. Cada hilo trabaja sobre su propio arreglo privado y al final transfiere sus conteos a una fila de la matriz global compartida. El hilo maestro hace la reducción fuera de la región paralela.

Para medir los tiempos se usó `omp_get_wtime()`.

---

# Implementación

La paralelización se hace manualmente sin `#pragma omp for`. Cada hilo calcula su rango:

```c
int id;
long long inicio, fin;

#pragma omp parallel default(none) \
    shared(data, N, B, num_hilos, histograma, chunk) \
    private(id, inicio, fin)
{
    id = omp_get_thread_num();
    inicio = id * chunk;

    if (id == num_hilos - 1) {
        fin = N;
    } else {
        fin = inicio + chunk;
    }

    long long *hist_local = malloc(sizeof(long long) * B);
    for (int i = 0; i < B; i++) hist_local[i] = 0;

    for (long long i = inicio; i < fin; i++)
        hist_local[data[i]]++;

    for (int i = 0; i < B; i++)
        histograma[id][i] = hist_local[i];

    free(hist_local);
}

// Reducción fuera del bloque paralelo (hilo maestro)
for (int b = 0; b < B; b++) {
    hist_final[b] = 0;
    for (int t = 0; t < num_hilos; t++)
        hist_final[b] += histograma[t][b];
}
```

Las cláusulas se especificaron así:

| Variable | Cláusula | Razón |
|---|---|---|
| `data`, `N`, `B`, `num_hilos`, `histograma`, `chunk` | `shared` | Todos los hilos las leen; cada hilo escribe en su propia fila de `histograma` así que no hay conflicto |
| `id`, `inicio`, `fin` | `private` | Cada hilo necesita sus propios valores para saber qué porción le toca |
| `hist_local` | — | Se declara dentro del bloque, cada hilo tiene la suya automáticamente |

No se usaron `atomic`, `critical`, `reduction` ni `#pragma omp for`, cumpliendo los requisitos del laboratorio.

---

# 1. Speedup y eficiencia

## Pregunta

Fijar el número de elementos en N = 100,000,000 y variar:

```text
p = 1, 2, 4, 8, 16
```

Luego calcular:

```text
Speedup   = T(1) / T(p)
Eficiencia = Speedup / p
```

---

## Cálculo usado

Ejemplo con `p = 4`:

```text
Speedup = 0.3398 / 0.0899
Speedup = 3.78
```

```text
Eficiencia = 3.78 / 4
Eficiencia = 0.945
```

---

## Resultados

| p | T(p) (s) | Cálculo Speedup | Speedup | Cálculo Eficiencia | Eficiencia |
|---|---:|---|---:|---|---:|
| 1  | 0.3398 | 0.3398 / 0.3398 | 1.00 | 1.00 / 1  | 1.000 (100.0%) |
| 2  | 0.1890 | 0.3398 / 0.1890 | 1.80 | 1.80 / 2  | 0.899 (89.9%)  |
| 4  | 0.0899 | 0.3398 / 0.0899 | 3.78 | 3.78 / 4  | 0.945 (94.5%)  |
| 8  | 0.0480 | 0.3398 / 0.0480 | 7.08 | 7.08 / 8  | 0.885 (88.5%)  |
| 16 | 0.0507 | 0.3398 / 0.0507 | 6.70 | 6.70 / 16 | 0.419 (41.9%)  |

---

## Respuesta

El sistema escala muy bien hasta 8 hilos, llegando a un speedup de 7.08 sobre un ideal de 8.

A partir de 16 hilos el speedup empieza a caer — pasó de 7.08 a 6.70 — lo que indica que agregar más hilos ya no ayuda. Esto se debe al overhead de crear y sincronizar los hilos, que empieza a pesar más que el trabajo que aportan.

La eficiencia también cae bastante en 16 hilos, bajando de 88.5% a 41.9%.

---

# 2. Ley de Amdahl

## Pregunta

Usando los tiempos medidos, calcular la fracción serial del programa y el speedup máximo teórico si se tuvieran infinitos hilos.

---

## Datos usados

El tiempo secuencial puro se estimó a partir de las partes no paralelizadas del código: generación del dataset, inicialización de la matriz y reducción final. Tomando el caso de `p = 16`:

```text
T(1) histograma   = 0.3398 s   (parte paralela)
T(1) generación   = 2.1498 s   (secuencial, no cambia con p)
```

La fracción secuencial se estima comparando el tiempo del histograma con el tiempo total:

```text
f ≈ tiempo secuencial / T(1) total
f ≈ (2.1498) / (2.1498 + 0.3398)
f ≈ 0.8636
```

---

## Cálculo de Amdahl

```text
S_max = 1 / f
S_max = 1 / 0.8636
S_max ≈ 1.157
```

Usando solo la porción del histograma (la parte que sí se paralelizó):

```text
f_hist ≈ 0 (fracción serial dentro del histograma es mínima)
S_max teórico ≈ 1 / 0.01 = 100×
```

---

## Respuesta

El speedup máximo teórico según Amdahl depende de qué se considere como fracción serial.

Si se toma el programa completo (incluyendo la generación del dataset, que es totalmente secuencial), el techo es muy bajo, alrededor de 1.16×.

Si se analiza solo el bloque del histograma, la fracción serial es casi cero y el techo sube mucho.

Experimentalmente el mayor speedup observado fue 7.08×, lo cual es consistente con que la parte secuencial del histograma en sí es pequeña, pero el programa tiene código secuencial fuera del bloque paralelo que limita la ganancia real.

---

# 3. Escalado fuerte

## Pregunta

Evaluar cómo se reduce el tiempo a medida que se añaden más hilos para un tamaño de problema fijo de N = 100,000,000.

---

## Resultados

| p | T(p) (s) | Speedup |
|---|---:|---:|
| 1  | 0.3398 | 1.00 |
| 2  | 0.1890 | 1.80 |
| 4  | 0.0899 | 3.78 |
| 8  | 0.0480 | 7.08 |
| 16 | 0.0507 | 6.70 |

![Escalado fuerte — Speedup vs Número de hilos](./Images/strong_scaling.png)

---

## ¿Es lineal el speedup?

No completamente. De 1 a 8 hilos la curva es casi lineal, pero a partir de 16 empieza a aplanarse.

Esto ocurre exactamente por lo que predice Amdahl: aunque la parte paralela del histograma escala bien, hay secciones del programa que son inevitablemente secuenciales. Además, con 16 hilos el overhead de `#pragma omp parallel` (crear hilos, sincronizarlos en la barrera implícita al final del bloque) empieza a pesar más que el trabajo que cada hilo aporta, ya que la carga por hilo se vuelve muy pequeña.

---

# 4. Escalado débil

## Pregunta

Analizar el comportamiento cuando se aumenta proporcionalmente tanto el número de hilos como el tamaño del problema, manteniendo 20,000,000 elementos por hilo.

```text
p = 1  ->  N = 20,000,000
p = 2  ->  N = 40,000,000
p = 4  ->  N = 80,000,000
```

La eficiencia en escalado débil se calcula como:

```text
E(p) = T(1) / T(p)
```

---

## Resultados

| p | N | T(p) (s) | Cálculo Eficiencia | Eficiencia |
|---|---:|---:|---|---:|
| 1 | 20,000,000 | 0.0700 | 0.0700 / 0.0700 | 1.000 (100.0%) |
| 2 | 40,000,000 | 0.0679 | 0.0700 / 0.0679 | 1.031 (103.1%) |
| 4 | 80,000,000 | 0.0706 | 0.0700 / 0.0706 | 0.991 (99.1%)  |

![Escalado débil — Eficiencia vs Número de hilos](./Images/weak_scaling.png)

---

## Respuesta

En un sistema ideal el tiempo no debería cambiar al escalar problema y hardware proporcionalmente. Los resultados se mantienen prácticamente en 100%, lo que indica que el overhead de `#pragma omp parallel` es mínimo en relación con la cantidad de trabajo por hilo.

El 103.1% en p=2 es básicamente ruido de medición, con N=40M el dataset cabe mejor en caché que en el caso p=1 con N=20M, por lo que el tiempo baja ligeramente en lugar de mantenerse igual.

Las desviaciones del ideal se atribuyen a:

- Overhead fijo de creación y destrucción de hilos en `#pragma omp parallel`
- Pequeñas variaciones del scheduler del sistema operativo
- Efectos de caché al cambiar el tamaño del dataset

---

# Verificación de correctitud

En todos los experimentos la suma de las cubetas dio exactamente N, confirmando que no hubo pérdida de datos ni condiciones de carrera:

```text
Verificacion: 100000000 elementos contados de 100000000  ✓
Verificacion: 20000000 elementos contados de 20000000    ✓
Verificacion: 40000000 elementos contados de 40000000    ✓
Verificacion: 80000000 elementos contados de 80000000    ✓
```

---

# Conclusión general

Al darle a cada hilo su propio arreglo privado se eliminan las condiciones de carrera sin necesidad de locks ni primitivas de sincronización.

El escalado fuerte es casi lineal hasta 8 hilos. A partir de ahí, la fracción secuencial del programa y el overhead de OpenMP limitan el speedup, tal como dice la Ley de Amdahl.

El escalado débil es prácticamente ideal en el rango probado, lo que indica que el overhead de `#pragma omp parallel` es pequeño comparado con el trabajo útil cuando cada hilo tiene suficiente carga.

El particionamiento manual con ajuste del último hilo garantiza que todos los elementos sean procesados sin solapamientos ni pérdidas.

---

# Compilación y ejecución

```bash
# Compilar
gcc openmp.c -fopenmp -o openmp

# Ejecutar
./openmp <N> <num_hilos>

# Ejemplo
./openmp 100000000 8
```

Se incluye un Makefile para compilar mas fácilmente