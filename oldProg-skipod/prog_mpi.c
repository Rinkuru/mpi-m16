#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef N
#define N 66
#endif

#ifndef ITMAX
#define ITMAX 100
#endif

#define MAXEPS 1e-8f
#define GHOST 4
#define TAG_RIGHT 10
#define TAG_LEFT 20
#define LINE_COUNT ((N - 2) * (N - 2))
#define HALO_COUNT (GHOST * LINE_COUNT)

typedef float Layer[N][N];

typedef struct {
  MPI_Comm comm;
  int rank;
  int size;
  int iStart;
  int localN;
  int left;
  int right;
  Layer *a;
  float *sendBuffer;
  float *recvBuffer;
} Grid;

static int min(int a, int b) {
  return a < b ? a : b;
}

static int max(int a, int b) {
  return a > b ? a : b;
}

// Остаток распределяется по первым процессам.
static void blockForRank(int rank, int size, int *iStart, int *localN) {
  int count = N / size;
  int remainder = N % size;
  *localN = count + (rank < remainder);
  *iStart = rank * count + min(rank, remainder);
}

static void checkAllocation(const Grid *grid, const void *ptr) {
  if (ptr == NULL) {
    fprintf(stderr, "Process %d: cannot allocate memory\n", grid->rank);
    MPI_Abort(grid->comm, EXIT_FAILURE);
    exit(EXIT_FAILURE);
  }
}

// Инициализируем только собственные слои по глобальным координатам.
static void init(Grid *grid) {
  for (int i = GHOST; i < GHOST + grid->localN; ++i) {
    int globalI = grid->iStart + i - GHOST;
    for (int j = 0; j < N; ++j) {
      for (int k = 0; k < N; ++k) {
        if (globalI == 0 || globalI == N - 1 ||
            j == 0 || j == N - 1 || k == 0 || k == N - 1) {
          grid->a[i][j][k] = 0.;
        } else {
          grid->a[i][j][k] = 1. + globalI + j + k;
        }
      }
    }
  }
}

// Первый проход: все зависимости по k находятся внутри процесса.
static void relaxK(Grid *grid) {
  Layer *a = grid->a;
  int begin = max(grid->iStart, 1);
  int end = min(grid->iStart + grid->localN - 1, N - 2);

  for (int globalI = begin; globalI <= end; ++globalI) {
    int i = globalI - grid->iStart + GHOST;
    for (int j = 1; j <= N - 2; ++j) {
      for (int k = 4; k <= N - 5; ++k) {
        a[i][j][k] = (a[i][j][k-1] + a[i][j][k+1] +
                      a[i][j][k-2] + a[i][j][k+2] +
                      a[i][j][k-3] + a[i][j][k+3] +
                      a[i][j][k-4] + a[i][j][k+4]) / 8.;
      }
    }
  }
}

// Один пакет включает все внутренние линии (j,k) четырёх слоёв.
static void packHalo(const Grid *grid, int firstLayer, float *buffer) {
  int pos = 0;
  for (int i = firstLayer; i < firstLayer + GHOST; ++i) {
    for (int j = 1; j <= N - 2; ++j) {
      for (int k = 1; k <= N - 2; ++k) {
        buffer[pos++] = grid->a[i][j][k];
      }
    }
  }
}

static void unpackHalo(Grid *grid, int firstLayer, const float *buffer) {
  int pos = 0;
  for (int i = firstLayer; i < firstLayer + GHOST; ++i) {
    for (int j = 1; j <= N - 2; ++j) {
      for (int k = 1; k <= N - 2; ++k) {
        grid->a[i][j][k] = buffer[pos++];
      }
    }
  }
}

// Перед началом прохода i сохраняем исходные правые границы.
static void exchangeRight(Grid *grid) {
  if (grid->size == 1) {
    return;
  }

  if (grid->left != MPI_PROC_NULL) {
    packHalo(grid, GHOST, grid->sendBuffer);
  }

  MPI_Sendrecv(grid->sendBuffer, HALO_COUNT, MPI_FLOAT, grid->left, TAG_RIGHT,
               grid->recvBuffer, HALO_COUNT, MPI_FLOAT, grid->right, TAG_RIGHT,
               grid->comm, MPI_STATUS_IGNORE);

  if (grid->right != MPI_PROC_NULL) {
    unpackHalo(grid, GHOST + grid->localN, grid->recvBuffer);
  }
}

// Второй проход: ждём обновлённую левую границу, затем считаем свои слои.
static void relaxI(Grid *grid) {
  Layer *a = grid->a;
  int begin = max(grid->iStart, 4);
  int end = min(grid->iStart + grid->localN - 1, N - 5);

  if (grid->left != MPI_PROC_NULL) {
    MPI_Recv(grid->recvBuffer, HALO_COUNT, MPI_FLOAT, grid->left, TAG_LEFT,
             grid->comm, MPI_STATUS_IGNORE);
    unpackHalo(grid, 0, grid->recvBuffer);
  }

  for (int globalI = begin; globalI <= end; ++globalI) {
    int i = globalI - grid->iStart + GHOST;
    for (int j = 1; j <= N - 2; ++j) {
      for (int k = 1; k <= N - 2; ++k) {
        a[i][j][k] = (a[i-1][j][k] + a[i+1][j][k] +
                      a[i-2][j][k] + a[i+2][j][k] +
                      a[i-3][j][k] + a[i+3][j][k] +
                      a[i-4][j][k] + a[i+4][j][k]) / 8.;
      }
    }
  }

  // Сосед справа получает уже вычисленную часть линии.
  if (grid->right != MPI_PROC_NULL) {
    packHalo(grid, grid->localN, grid->sendBuffer);
    MPI_Ssend(grid->sendBuffer, HALO_COUNT, MPI_FLOAT, grid->right, TAG_LEFT,
              grid->comm);
  }
}

// Третий проход и вычисление локальной максимальной ошибки.
static float relaxJ(Grid *grid) {
  Layer *a = grid->a;
  int begin = max(grid->iStart, 1);
  int end = min(grid->iStart + grid->localN - 1, N - 2);
  float eps = 0.;

  for (int globalI = begin; globalI <= end; ++globalI) {
    int i = globalI - grid->iStart + GHOST;
    for (int j = 4; j <= N - 5; ++j) {
      for (int k = 1; k <= N - 2; ++k) {
        float oldValue = a[i][j][k];
        a[i][j][k] = (a[i][j-1][k] + a[i][j+1][k] +
                      a[i][j-2][k] + a[i][j+2][k] +
                      a[i][j-3][k] + a[i][j+3][k] +
                      a[i][j-4][k] + a[i][j+4][k]) / 8.;
        float change = fabsf(oldValue - a[i][j][k]);
        if (change > eps) {
          eps = change;
        }
      }
    }
  }

  return eps;
}

static float relax(Grid *grid) {
  relaxK(grid);
  exchangeRight(grid);
  relaxI(grid);
  float localEps = relaxJ(grid);
  float globalEps;
  MPI_Allreduce(&localEps, &globalEps, 1, MPI_FLOAT, MPI_MAX, grid->comm);
  return globalEps;
}

// Собираем только собственные слои в глобальном порядке.
static Layer *gatherField(const Grid *grid) {
  Layer *field = NULL;
  int *counts = NULL;
  int *offsets = NULL;

  if (grid->rank == 0) {
    field = malloc((size_t)N * sizeof *field);
    counts = malloc((size_t)grid->size * sizeof *counts);
    offsets = malloc((size_t)grid->size * sizeof *offsets);
    checkAllocation(grid, field);
    checkAllocation(grid, counts);
    checkAllocation(grid, offsets);

    for (int rank = 0; rank < grid->size; ++rank) {
      int start, count;
      blockForRank(rank, grid->size, &start, &count);
      counts[rank] = count * N * N;
      offsets[rank] = start * N * N;
    }
  }

  MPI_Gatherv(grid->a[GHOST], grid->localN * N * N, MPI_FLOAT,
              field, counts, offsets, MPI_FLOAT, 0, grid->comm);

  free(counts);
  free(offsets);
  return field;
}

// Порядок суммирования соответствует исходной последовательной программе.
static void verify(const Grid *grid) {
  Layer *field = gatherField(grid);

  if (grid->rank == 0) {
    float s = 0.;
    for (int k = 0; k < N; ++k) {
      for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
          s = s + field[i][j][k] * (i+1) * (j+1) * (k+1) / (N*N*N);
        }
      }
    }
    printf("  S = %f\n", s);
  }

  free(field);
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);

  Grid grid = {0};
  grid.comm = MPI_COMM_WORLD;
  MPI_Comm_rank(grid.comm, &grid.rank);
  MPI_Comm_size(grid.comm, &grid.size);

  // При обмене только с ближайшими соседями нужно не менее четырёх слоёв.
  if (N < 9 || (size_t)N * N * N > INT_MAX || ITMAX < 1 ||
      (grid.size > 1 && N / grid.size < GHOST)) {
    if (grid.rank == 0) {
      fprintf(stderr, "Invalid N, ITMAX or process count: N=%d ITMAX=%d P=%d\n",
              N, ITMAX, grid.size);
    }
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  blockForRank(grid.rank, grid.size, &grid.iStart, &grid.localN);
  grid.left = grid.rank == 0 ? MPI_PROC_NULL : grid.rank - 1;
  grid.right = grid.rank == grid.size - 1 ? MPI_PROC_NULL : grid.rank + 1;

  grid.a = malloc((size_t)(grid.localN + 2 * GHOST) * sizeof *grid.a);
  grid.sendBuffer = malloc((size_t)HALO_COUNT * sizeof *grid.sendBuffer);
  grid.recvBuffer = malloc((size_t)HALO_COUNT * sizeof *grid.recvBuffer);
  checkAllocation(&grid, grid.a);
  checkAllocation(&grid, grid.sendBuffer);
  checkAllocation(&grid, grid.recvBuffer);

  init(&grid);

  MPI_Barrier(grid.comm);
  double start = MPI_Wtime();
  int completed = 0;
  float eps = 0.;

  for (int it = 1; it <= ITMAX; ++it) {
    eps = relax(&grid);
    completed = it;
    if (eps < MAXEPS) {
      break;
    }
  }

  double elapsed = MPI_Wtime() - start;
  double maxTime;
  MPI_Reduce(&elapsed, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, grid.comm);

  if (grid.rank == 0) {
    printf("N=%d  P=%d  iterations=%d  eps=%.9g\n",
           N, grid.size, completed, eps);
  }
  verify(&grid);
  if (grid.rank == 0) {
    printf("  time = %.6f s\n", maxTime);
  }

  free(grid.a);
  free(grid.sendBuffer);
  free(grid.recvBuffer);
  MPI_Finalize();
  return EXIT_SUCCESS;
}
