# Histogram with OpenMP — Parallel Computing

Parallel histogram computation using OpenMP with deferred 
consolidation to avoid race conditions without atomic operations, 
critical sections, or reduction clauses.

## Built with
- C
- OpenMP

## About
Given a dataset of N random elements distributed across B bins,
each thread computes its own private histogram over its assigned
portion of the data. Results are consolidated by the master 
thread after the parallel region completes.

Implements manual problem partitioning without #pragma omp for,
with explicit shared, private and default(none) clauses.

## Compilation
```bash
make
```

## Clean
```bash
make clean
```

## Usage
```bash
./openmp <N> <num_hilos>
```

Example — 100 million elements with 4 threads:
```bash
./openmp 100000000 4
```

## Scalability analysis

### Strong scaling
Fixed problem size N = 100,000,000, varying threads p = 1, 2, 4, 8, 16.
Measures speedup S = Tserial / Tparalelo and efficiency E = S / p.

### Weak scaling
Fixed work per thread, scaling problem size with thread count:
- p=1 → N=20,000,000
- p=2 → N=40,000,000
- p=4 → N=80,000,000

## Metrics output
- Dataset generation time
- Parallel histogram computation time
- Total execution time
- Final histogram per bin
- Element count verification

## Author
- Wilson Chavarría Miranda
- Fabricio Padilla Madrigal