#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define BINS 10

void generar_dataset(int *data, long long N, int B) {
    for (long long i = 0; i < N; i++) {
        data[i] = rand() % B;
    }
}

void inicializar_matriz(long long **histograma, int hilos, int B) {
    for (int i = 0; i < hilos; i++) {
        for (int j = 0; j < B; j++) {
            histograma[i][j] = 0;
        }
    }
}

void imprimir_histograma(long long *hist_final, int B) {
    printf("\n=== HISTOGRAMA FINAL ===\n");

    for (int i = 0; i < B; i++) {
        printf("Bin %d: %lld\n", i, hist_final[i]);
    }
}

void calcular_histograma(int *data, long long N, int B, int num_hilos, 
    long long **histograma, long long *hist_final) {
        
    long long chunk = N / num_hilos;
    int id = omp_get_thread_num();
    long long inicio, fin;
    
    #pragma omp parallel default(none) \
    shared(data, N, B, num_hilos, histograma, chunk) \
    private(id, inicio, fin)
    {

        int id = omp_get_thread_num();
        long long inicio = id * chunk;

        if (id == num_hilos - 1) {
            fin = N;
        } else {
            fin = inicio + chunk;
        }

        long long *hist_local = malloc(sizeof(long long) * B);

        for (int i = 0; i < B; i++) {
            hist_local[i] = 0;
        }

        for (long long i = inicio; i < fin; i++) {
            hist_local[data[i]]++;
        }

        for (int i = 0; i < B; i++) {
            histograma[id][i] = hist_local[i];
        }

        free(hist_local);
    }

    for (int b = 0; b < B; b++) {
        hist_final[b] = 0;

        for (int t = 0; t < num_hilos; t++) {
            hist_final[b] += histograma[t][b];
        }
    }
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Uso: %s <N> <num_hilos>\n", argv[0]);
        printf("Ejemplo: %s 100000000 4\n", argv[0]);
        return 1;
    }

    long long N = atoll(argv[1]);
    int num_hilos = atoi(argv[2]);
    int B = BINS;

    omp_set_num_threads(num_hilos);

    srand(12345);

    int *data = malloc(sizeof(int) * N);

    if (data == NULL) {
        printf("Error reservando memoria para el dataset.\n");
        return 1;
    }

    long long **histograma = malloc(sizeof(long long *) * num_hilos);

    if (histograma == NULL) {
        printf("Error reservando memoria para la matriz de histogramas.\n");
        free(data);
        return 1;
    }

    for (int i = 0; i < num_hilos; i++) {
        histograma[i] = malloc(sizeof(long long) * B);

        if (histograma[i] == NULL) {
            printf("Error reservando memoria para histograma[%d].\n", i);
            free(data);
            return 1;
        }
    }

    long long *hist_final = malloc(sizeof(long long) * B);

    if (hist_final == NULL) {
        printf("Error reservando memoria para el histograma final.\n");
        free(data);
        return 1;
    }

    double inicio_total = omp_get_wtime();

    double inicio_gen = omp_get_wtime();
    generar_dataset(data, N, B);
    double fin_gen = omp_get_wtime();

    inicializar_matriz(histograma, num_hilos, B);

    double inicio_hist = omp_get_wtime();
    calcular_histograma(data, N, B, num_hilos, histograma, hist_final);
    double fin_hist = omp_get_wtime();

    double fin_total = omp_get_wtime();

    printf("\n=== RESULTADOS ===\n");
    printf("N: %lld\n", N);
    printf("Bins: %d\n", B);
    printf("Hilos: %d\n", num_hilos);
    printf("Tiempo generando dataset: %f segundos\n", fin_gen - inicio_gen);
    printf("Tiempo histograma paralelo: %f segundos\n", fin_hist - inicio_hist);
    printf("Tiempo total: %f segundos\n", fin_total - inicio_total);

    imprimir_histograma(hist_final, B);

    long long suma = 0;

    for (int i = 0; i < B; i++) {
        suma += hist_final[i];
    }

    printf("\nVerificacion: %lld elementos contados de %lld\n", suma, N);

    for (int i = 0; i < num_hilos; i++) {
        free(histograma[i]);
    }

    free(histograma);
    free(hist_final);
    free(data);

    return 0;
}