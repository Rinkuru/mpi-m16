#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Трёхмерная релаксация варианта 807.
// Сетка разбита на непрерывные блоки слоёв по i. Проходы по k и j локальны,
// а проход по i выполняется волной пакетов независимых линий (j, k).

// Параметры можно переопределять при компиляции, например -DPACKET_LINES=256.
#ifndef N
#define N 66
#endif

#ifndef ITMAX
#define ITMAX 100
#endif

#ifndef PACKET_LINES
#define PACKET_LINES 512
#endif

#define MAXEPS 1e-8f
#define GHOST 4
// Тег 10 — исходные границы после прохода k, тег 20 — готовые границы прохода i.
#define TAG_INITIAL_BOUNDARY 10
#define TAG_UPDATED_BOUNDARY 20
// Число внутренних линий (j, k) и число значений в полной четырёхслойной границе.
#define LINE_COUNT ((N - 2) * (N - 2))
#define HALO_COUNT (GHOST * LINE_COUNT)

typedef float Layer[N][N];

// Пакет охватывает непрерывный диапазон внутренних линий.
// firstK действует на первой строке j, lastK — на последней;
// все промежуточные строки содержат полный диапазон k=1...N-2.
typedef struct {
  int firstJ;
  int lastJ;
  int firstK;
  int lastK;
  int lineCount;
} Packet;

// Состояние одного рабочего процесса. a[i][j][k] использует локальный индекс i,
// а j и k совпадают с глобальными координатами.
typedef struct {
  MPI_Comm comm;        // Рабочий коммуникатор.
  int rank;
  int size;
  int firstGlobalLayer; // Номер первого собственного слоя в глобальной сетке.
  int ownedLayerCount;  // Количество собственных слоёв, без граничных копий.
  int leftRank;
  int rightRank;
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

// Делим N слоёв между size процессами. Первые N % size процессов
// получают по одному дополнительному слою; блоки покрывают сетку без пропусков.
static void blockForRank(int rank, int size, int *firstGlobalLayer,
                         int *ownedLayerCount) {
  int baseLayerCount = N / size;
  int remainder = N % size;
  *ownedLayerCount = baseLayerCount + (rank < remainder);
  *firstGlobalLayer = rank * baseLayerCount + min(rank, remainder);
}

// Первый собственный слой расположен по локальному индексу GHOST.
static int localLayerIndex(const Grid *grid, int globalI) {
  return globalI - grid->firstGlobalLayer + GHOST;
}

static void checkAllocation(const Grid *grid, const void *ptr) {
  if (ptr == NULL) {
    fprintf(stderr, "Process %d: cannot allocate memory\n", grid->rank);
    MPI_Abort(grid->comm, EXIT_FAILURE);
    exit(EXIT_FAILURE);
  }
}

// Настраиваем распределение слоёв и выделяем память рабочего процесса.
// Возвращаем false при параметрах, не поддерживаемых текущей схемой обменов.
static bool initGrid(Grid *grid, MPI_Comm comm) {
  grid->comm = comm;
  MPI_Comm_rank(comm, &grid->rank);
  MPI_Comm_size(comm, &grid->size);

  // Радиус шаблона равен 4. При нескольких процессах сосед должен владеть
  // как минимум четырьмя слоями. Число элементов укладываем в int для MPI_Gatherv.
  if (N < 9 || (size_t)N * N * N > INT_MAX || ITMAX < 1 || PACKET_LINES < 1 ||
      (grid->size > 1 && N / grid->size < GHOST)) {
    if (grid->rank == 0) {
      fprintf(stderr, "Invalid N, ITMAX, packet size or process count: N=%d ITMAX=%d B=%d P=%d\n",
              N, ITMAX, PACKET_LINES, grid->size);
    }
    return false;
  }

  blockForRank(grid->rank, grid->size, &grid->firstGlobalLayer,
               &grid->ownedLayerCount);
  grid->leftRank = grid->rank == 0 ? MPI_PROC_NULL : grid->rank - 1;
  grid->rightRank = grid->rank == grid->size - 1 ? MPI_PROC_NULL : grid->rank + 1;

  // В массиве подряд размещаются:
  // [0, GHOST-1] — копии слоёв слева;
  // [GHOST, GHOST+ownedLayerCount-1] — собственные слои;
  // [GHOST+ownedLayerCount, 2*GHOST+ownedLayerCount-1] — копии справа.
  // У крайних процессов внешняя область копий не используется.
  grid->a = malloc((size_t)(grid->ownedLayerCount + 2 * GHOST) * sizeof *grid->a);

  // Для подготовки нужны буферы полной границы; при обмене пакетом
  // используется только начало каждого из этих же буферов.
  grid->sendBuffer = malloc((size_t)HALO_COUNT * sizeof *grid->sendBuffer);
  grid->recvBuffer = malloc((size_t)HALO_COUNT * sizeof *grid->recvBuffer);

  checkAllocation(grid, grid->a);
  checkAllocation(grid, grid->sendBuffer);
  checkAllocation(grid, grid->recvBuffer);
  return true;
}

static void freeGrid(Grid *grid) {
  free(grid->a);
  free(grid->sendBuffer);
  free(grid->recvBuffer);
}

// Инициализируем только собственные слои по глобальным координатам.
// Внешние грани всей сетки равны нулю; внутренние точки равны 1+i+j+k.
// Граничные копии заполняются при обмене с соседями.
static void initField(Grid *grid) {
  for (int i = GHOST; i < GHOST + grid->ownedLayerCount; ++i) {
    int globalI = grid->firstGlobalLayer + i - GHOST;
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

// Первый проход: релаксация вдоль k выполняется на месте, в порядке возрастания k.
// Все соседние значения вдоль k принадлежат тому же процессу.
static void relaxK(Grid *grid) {
  Layer *a = grid->a;
  int firstI = max(grid->firstGlobalLayer, 1);
  int lastI = min(grid->firstGlobalLayer + grid->ownedLayerCount - 1, N - 2);

  for (int globalI = firstI; globalI <= lastI; ++globalI) {
    int i = localLayerIndex(grid, globalI);
    for (int j = 1; j <= N - 2; ++j) {
      for (int k = 4; k <= N - 5; ++k) {
        a[i][j][k] = (a[i][j][k - 1] + a[i][j][k + 1] +
                      a[i][j][k - 2] + a[i][j][k + 2] +
                      a[i][j][k - 3] + a[i][j][k + 3] +
                      a[i][j][k - 4] + a[i][j][k + 4]) / 8.;
      }
    }
  }
}

// Линия вдоль i задаётся парой (j,k). Нумерация внутренних линий:
// line = (j - 1)*(N-2) + (k - 1), где j,k=1...N-2.
// Переводим первый и последний номера обратно в координаты пакета.
static Packet makePacket(int firstLine, int lineCount) {
  int lastLine = firstLine + lineCount - 1;
  Packet packet = {
    .firstJ = firstLine / (N - 2) + 1,
    .lastJ = lastLine / (N - 2) + 1,
    .firstK = firstLine % (N - 2) + 1,
    .lastK = lastLine % (N - 2) + 1,
    .lineCount = lineCount
  };
  return packet;
}

// Упаковываем точки пакета из четырёх слоёв в порядке i, j, k.
// У каждой линии передаём четыре значения; внешние j,k=0 и N-1 в обмене
// не участвуют. memcpy копирует непрерывный отрезок значений по k.
static void packHalo(const Grid *grid, int firstLayer,
                     const Packet *packet, float *buffer) {
  int bufferOffset = 0;
  for (int i = firstLayer; i < firstLayer + GHOST; ++i) {
    for (int j = packet->firstJ; j <= packet->lastJ; ++j) {
      int firstK = j == packet->firstJ ? packet->firstK : 1;
      int lastK = j == packet->lastJ ? packet->lastK : N - 2;
      int count = lastK - firstK + 1;
      memcpy(buffer + bufferOffset, &grid->a[i][j][firstK], (size_t)count * sizeof(float));
      bufferOffset += count;
    }
  }
}

// Распаковываем те же координаты в область граничных копий получателя.
static void unpackHalo(Grid *grid, int firstLayer,
                       const Packet *packet, const float *buffer) {
  int bufferOffset = 0;
  for (int i = firstLayer; i < firstLayer + GHOST; ++i) {
    for (int j = packet->firstJ; j <= packet->lastJ; ++j) {
      int firstK = j == packet->firstJ ? packet->firstK : 1;
      int lastK = j == packet->lastJ ? packet->lastK : N - 2;
      int count = lastK - firstK + 1;
      memcpy(&grid->a[i][j][firstK], buffer + bufferOffset, (size_t)count * sizeof(float));
      bufferOffset += count;
    }
  }
}

// Подготовительный обмен после k-прохода и до i-прохода.
// Значения с большими индексами i должны оставаться в состоянии после прохода k.
// Каждый ранг посылает первые четыре собственных слоя влево
// и получает первые четыре слоя правого соседа в свою правую область копий.
static void exchangeInitialBoundaries(Grid *grid) {
  if (grid->size == 1) {
    return;
  }

  Packet allLines = makePacket(0, LINE_COUNT);
  if (grid->leftRank != MPI_PROC_NULL) {
    packHalo(grid, GHOST, &allLines, grid->sendBuffer);
  }

  // Парный вызов завершает обе операции до вычисления i-прохода.
  // Для отсутствующего соседа используется MPI_PROC_NULL.
  MPI_Sendrecv(grid->sendBuffer, HALO_COUNT, MPI_FLOAT,
               grid->leftRank, TAG_INITIAL_BOUNDARY,
               grid->recvBuffer, HALO_COUNT, MPI_FLOAT,
               grid->rightRank, TAG_INITIAL_BOUNDARY,
               grid->comm, MPI_STATUS_IGNORE);

  if (grid->rightRank != MPI_PROC_NULL) {
    unpackHalo(grid, GHOST + grid->ownedLayerCount, &allLines, grid->recvBuffer);
  }
}

// Перед вычислением пакета нужны значения с меньшими i после обработки соседом.
// Точки вне области обновления при этом сохраняют своё значение.
// Получаем границу слева в локальные слои 0...GHOST-1.
static void receiveLeftBoundary(Grid *grid, const Packet *packet) {
  if (grid->leftRank == MPI_PROC_NULL) {
    return;
  }

  int count = GHOST * packet->lineCount;
  MPI_Recv(grid->recvBuffer, count, MPI_FLOAT,
           grid->leftRank, TAG_UPDATED_BOUNDARY, grid->comm, MPI_STATUS_IGNORE);
  unpackHalo(grid, 0, packet, grid->recvBuffer);
}

// Вычисляем собственный отрезок каждой линии пакета.
// Сохраняем возрастающий порядок i, как в последовательном эталоне.
// Область обновления 4...N-5 пересекается с собственным блоком процесса.
static void relaxIPacket(Grid *grid, const Packet *packet) {
  Layer *a = grid->a;
  int firstI = max(grid->firstGlobalLayer, 4);
  int lastI = min(grid->firstGlobalLayer + grid->ownedLayerCount - 1, N - 5);

  for (int globalI = firstI; globalI <= lastI; ++globalI) {
    int i = localLayerIndex(grid, globalI);
    for (int j = packet->firstJ; j <= packet->lastJ; ++j) {
      int firstK = j == packet->firstJ ? packet->firstK : 1;
      int lastK = j == packet->lastJ ? packet->lastK : N - 2;
      for (int k = firstK; k <= lastK; ++k) {
        a[i][j][k] = (a[i - 1][j][k] + a[i + 1][j][k] +
                      a[i - 2][j][k] + a[i + 2][j][k] +
                      a[i - 3][j][k] + a[i + 3][j][k] +
                      a[i - 4][j][k] + a[i + 4][j][k]) / 8.;
      }
    }
  }
}

// После расчёта пакета передаём правому соседу последние четыре
// собственных слоя. У крайнего правого процесса отправки нет.
// MPI_Ssend завершает синхронную передачу до повторного использования буфера.
static void sendRightBoundary(Grid *grid, const Packet *packet) {
  if (grid->rightRank == MPI_PROC_NULL) {
    return;
  }

  int count = GHOST * packet->lineCount;
  // Последний собственный слой — GHOST+ownedLayerCount-1.
  // Поэтому последние GHOST собственных слоёв начинаются с ownedLayerCount.
  int firstLayer = grid->ownedLayerCount;
  packHalo(grid, firstLayer, packet, grid->sendBuffer);
  MPI_Ssend(grid->sendBuffer, count, MPI_FLOAT,
            grid->rightRank, TAG_UPDATED_BOUNDARY, grid->comm);
}

// Второй проход: пакеты независимых линий движутся волной слева направо.
// Все ранги обрабатывают пакеты в одном порядке. Пока следующий ранг считает
// полученный пакет, предыдущий может начинать свой следующий пакет.
static void relaxI(Grid *grid) {
  int packetSize = min(PACKET_LINES, LINE_COUNT);

  for (int firstLine = 0; firstLine < LINE_COUNT; firstLine += packetSize) {
    // Ограничиваем размер последнего пакета оставшимся числом линий.
    int lineCount = min(packetSize, LINE_COUNT - firstLine);
    Packet packet = makePacket(firstLine, lineCount);

    receiveLeftBoundary(grid, &packet);
    relaxIPacket(grid, &packet);
    sendRightBoundary(grid, &packet);
  }
}

// Третий проход выполняется локально вдоль j.
// Критерий остановки эталона — максимальное изменение точки в этом проходе.
static float relaxJ(Grid *grid) {
  Layer *a = grid->a;
  int firstI = max(grid->firstGlobalLayer, 1);
  int lastI = min(grid->firstGlobalLayer + grid->ownedLayerCount - 1, N - 2);
  float eps = 0.;

  for (int globalI = firstI; globalI <= lastI; ++globalI) {
    int i = localLayerIndex(grid, globalI);
    for (int j = 4; j <= N - 5; ++j) {
      for (int k = 1; k <= N - 2; ++k) {
        float oldValue = a[i][j][k];
        a[i][j][k] = (a[i][j - 1][k] + a[i][j + 1][k] +
                      a[i][j - 2][k] + a[i][j + 2][k] +
                      a[i][j - 3][k] + a[i][j + 3][k] +
                      a[i][j - 4][k] + a[i][j + 4][k]) / 8.;
        float change = fabsf(oldValue - a[i][j][k]);
        if (change > eps) {
          eps = change;
        }
      }
    }
  }

  return eps;
}

// Одна итерация релаксации в исходном порядке k -> i -> j.
// Все обмены волны завершаются перед определением глобальной ошибки.
static float relaxIteration(Grid *grid) {
  relaxK(grid);
  exchangeInitialBoundaries(grid);
  relaxI(grid);
  float localEps = relaxJ(grid);
  float globalEps;
  // Все ранги получают одинаковое значение и принимают общее решение об остановке.
  MPI_Allreduce(&localEps, &globalEps, 1, MPI_FLOAT, MPI_MAX, grid->comm);
  return globalEps;
}

// Собираем на процессе 0 только собственные слои в глобальном порядке.
// counts и offsets задаются в значениях MPI_FLOAT, а не в байтах.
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
      int firstGlobalLayer, ownedLayerCount;
      blockForRank(rank, grid->size, &firstGlobalLayer, &ownedLayerCount);
      counts[rank] = ownedLayerCount * N * N;
      offsets[rank] = firstGlobalLayer * N * N;
    }
  }

  MPI_Gatherv(grid->a[GHOST], grid->ownedLayerCount * N * N, MPI_FLOAT,
              field, counts, offsets, MPI_FLOAT, 0, grid->comm);

  free(counts);
  free(offsets);
  return field;
}

// Контрольная сумма S. Порядок накопления (k, j, i) соответствует var807.c,
// что сохраняет правила округления при последовательном суммировании.
static void printChecksum(const Grid *grid) {
  Layer *field = gatherField(grid);

  if (grid->rank == 0) {
    float s = 0.;
    for (int k = 0; k < N; ++k) {
      for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
          s = s + field[i][j][k] * (i + 1) * (j + 1) * (k + 1) / (N * N * N);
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
  if (!initGrid(&grid, MPI_COMM_WORLD)) {
    MPI_Finalize();
    return EXIT_FAILURE;
  }
  initField(&grid);

  // Время измеряется только для вычислительного цикла, включая обмены.
  MPI_Barrier(grid.comm);
  double start = MPI_Wtime();
  int completed = 0;
  float eps = 0.;

  for (int it = 1; it <= ITMAX; ++it) {
    eps = relaxIteration(&grid);
    completed = it;
    if (eps < MAXEPS) {
      break;
    }
  }

  double elapsed = MPI_Wtime() - start;
  // Время параллельной программы определяется самым медленным процессом.
  double maxTime;
  MPI_Reduce(&elapsed, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, grid.comm);

  if (grid.rank == 0) {
    printf("N=%d  P=%d  B=%d  iterations=%d  eps=%.9g\n",
           N, grid.size, min(PACKET_LINES, LINE_COUNT), completed, eps);
  }
  printChecksum(&grid);
  if (grid.rank == 0) {
    printf("  time = %.6f s\n", maxTime);
  }

  freeGrid(&grid);
  MPI_Finalize();
  return EXIT_SUCCESS;
}
