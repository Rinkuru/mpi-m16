#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <mpi-ext.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

// Контрольные точки и управление логическими отказами на границе и внутри итераций.
#define CHECKPOINT_PERIOD 10
#define RESERVE_COUNT 2
#define HEADER_SIZE 128
#define CHECKPOINT_VERSION 1
#define FLOAT32_LE 1
#define CHECKSUM_CRC32 1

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

// Согласованное вычислительное состояние. При откате восстанавливается из файла.
typedef struct {
  int completed;          // Последний завершённый шаг; 0 — начальное состояние.
  float eps;              // Глобальный максимум изменения на последнем проходе j.
  double computeSeconds;  // Суммарное время вычислений до сохранённого шага.
} CheckpointState;

// Запланированное событие логического отказа.
typedef struct {
  int step;       // Номер завершённой либо прерываемой итерации.
  int block;      // Логический номер блока, независимо от физического владельца.
  int packet;     // 0 — отказ на границе; 1... — номер пакета внутри волны.
  bool consumed;  // Событие уже произошло; этот признак не откатывается.
} FailureEvent;

// Параметры запуска. directory == NULL означает обычный MPI-расчёт.
typedef struct {
  const char *directory;  // Новый каталог контрольных точек.
  FailureEvent *events;
  int eventCount;
} Options;

// Итог попытки итерации, согласованный в управляющем MPI_COMM_WORLD.
// Если шаг прерван, eventIndex указывает инициатора, -1 — неизвестное событие.
typedef struct {
  bool completed;
  int eventIndex;
} IterationResult;

// Размещение полей заголовка фиксировано и не зависит от выравнивания
// C-структур. Неиспользованная часть 128-байтного заголовка зарезервирована.
enum {
  H_VERSION = 8,
  H_HEADER_SIZE = 12,
  H_COMPLETE = 16,
  H_N = 20,
  H_WORKERS = 24,
  H_STEP = 28,
  H_ITMAX = 32,
  H_PACKET_LINES = 36,
  H_MAXEPS = 40,
  H_EPS = 44,
  H_TIME = 48,
  H_VALUES = 56,
  H_PAYLOAD_BYTES = 64,
  H_CHECKSUM_OFFSET = 72,
  H_REPRESENTATION = 80,
  H_ELEMENT_SIZE = 84,
  H_FINISHED = 88,
  H_CHECKSUM_ALGORITHM = 92,
  H_HEADER_CRC = 96
};

// Объявления функций — карта программы.

// Запуск программы и параметры.
int main(int argc, char **argv);
static bool parseOptions(int argc, char **argv, Options *options);
static bool parseFailure(const char *text, bool insideWave, FailureEvent *event);
static int runBaseline(void);
static int runWithRecovery(Options *options, int worldRank, int worldSize);
static bool calculationFinished(const CheckpointState *state);

// Разбиение сетки, индексация и память.
static int min(int a, int b);
static int max(int a, int b);
static void blockForRank(int rank, int size, int *firstGlobalLayer,
                         int *ownedLayerCount);
static int localLayerIndex(const Grid *grid, int globalI);
static void checkAllocation(const Grid *grid, const void *ptr);
static bool initGrid(Grid *grid, MPI_Comm comm);
static void freeGrid(Grid *grid);
static void initField(Grid *grid);

// Одна итерация релаксации и MPI-волна.
static int relax(Grid *grid, const FailureEvent *failure, bool *injected, float *eps);
static void relaxK(Grid *grid);
static int relaxI(Grid *grid, const FailureEvent *failure, bool *injected);
static float relaxJ(Grid *grid);
static Packet makePacket(int firstLine, int lineCount);
static void packHalo(const Grid *grid, int firstLayer,
                     const Packet *packet, float *buffer);
static void unpackHalo(Grid *grid, int firstLayer,
                       const Packet *packet, const float *buffer);
static int exchangeInitialBoundaries(Grid *grid);
static int receiveLeftBoundary(Grid *grid, const Packet *packet);
static void relaxIPacket(Grid *grid, const Packet *packet);
static int sendRightBoundary(Grid *grid, const Packet *packet);

// Сбор поля и итоговая контрольная сумма.
static Layer *gatherField(const Grid *grid);
static void printChecksum(const Grid *grid);

// Контрольные точки — запись, чтение и восстановление.
static bool writeCheckpoint(const Grid *grid, const char *directory,
                            const CheckpointState *state, int attempt);
static bool readCheckpoint(const Grid *grid, const char *directory, int step,
                           CheckpointState *state);
static CheckpointState restoreLatest(Grid *grid, const char *directory,
                                     int lastCheckpointStep);
static void checkpointPath(char path[PATH_MAX], const char *directory, int step);
static bool openCheckpoint(const Grid *grid, const char *path, int mode,
                           MPI_File *file);
static bool allSucceeded(MPI_Comm comm, bool localSuccess);
static bool transferSucceeded(int result, MPI_Status *status,
                              MPI_Datatype datatype, int expectedCount);

// Формат файла, смещения и контрольные суммы.
static bool checkpointFormatSupported(void);
static uint64_t fieldValues(void);
static MPI_Offset checksumOffset(void);
static MPI_Offset checkpointSize(int workerCount);
static MPI_Offset blockOffset(const Grid *grid);
static MPI_Offset blockChecksumOffset(const Grid *grid);
static int ownedValues(const Grid *grid);
static uint32_t crc32(const void *data, size_t size);
static uint32_t ownedChecksum(const Grid *grid);
static void put32(unsigned char *out, uint32_t value);
static void put64(unsigned char *out, uint64_t value);
static uint32_t get32(const unsigned char *in);
static uint64_t get64(const unsigned char *in);
static uint32_t floatBits(float value);
static uint64_t doubleBits(double value);
static float readFloat(const unsigned char *in);
static double readDouble(const unsigned char *in);
static void encodeHeader(unsigned char header[HEADER_SIZE], const Grid *grid,
                         const CheckpointState *state);
static bool decodeHeader(const unsigned char header[HEADER_SIZE], const Grid *grid,
                         int expectedStep, CheckpointState *state);

// Управление запуском, резервными процессами и отказами.
static bool validateRecoveryOptions(const Options *options, int worldRank, int workerCount);
static bool ulfmEnabled(void);
static int findWaveFailure(const Options *options, int step);
static bool isRevokedError(int result);
static bool prepareCheckpointDirectory(const char *directory, int worldRank);
static IterationResult advanceRecoveryIteration(Grid *grid, MPI_Comm workComm,
                                               CheckpointState *state, int root,
                                               const Options *options);
static bool createWorkers(int worldRank, int workerCount, const int *blockOwners,
                          MPI_Comm *workComm, Grid *grid);
static void releaseWorkers(MPI_Comm *workComm, Grid *grid);
static void broadcastState(CheckpointState *state, int root);
static int detectFailure(const Options *options, int worldRank,
                         const int *blockOwners, int completed);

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
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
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
static int exchangeInitialBoundaries(Grid *grid) {
  if (grid->size == 1) {
    return MPI_SUCCESS;
  }

  Packet allLines = makePacket(0, LINE_COUNT);
  if (grid->leftRank != MPI_PROC_NULL) {
    packHalo(grid, GHOST, &allLines, grid->sendBuffer);
  }

  // Парный вызов завершает обе операции до вычисления i-прохода.
  // Для отсутствующего соседа используется MPI_PROC_NULL.
  int result = MPI_Sendrecv(grid->sendBuffer, HALO_COUNT, MPI_FLOAT,
                            grid->leftRank, TAG_INITIAL_BOUNDARY,
                            grid->recvBuffer, HALO_COUNT, MPI_FLOAT,
                            grid->rightRank, TAG_INITIAL_BOUNDARY,
                            grid->comm, MPI_STATUS_IGNORE);

  if (result == MPI_SUCCESS && grid->rightRank != MPI_PROC_NULL) {
    unpackHalo(grid, GHOST + grid->ownedLayerCount, &allLines, grid->recvBuffer);
  }
  return result;
}

// Перед вычислением пакета нужны значения с меньшими i после обработки соседом.
// Точки вне области обновления при этом сохраняют своё значение.
// Получаем границу слева в локальные слои 0...GHOST-1.
static int receiveLeftBoundary(Grid *grid, const Packet *packet) {
  if (grid->leftRank == MPI_PROC_NULL) {
    return MPI_SUCCESS;
  }

  int count = GHOST * packet->lineCount;
  int result = MPI_Recv(grid->recvBuffer, count, MPI_FLOAT,
                        grid->leftRank, TAG_UPDATED_BOUNDARY, grid->comm, MPI_STATUS_IGNORE);
  // После отзыва коммуникатора содержимое буфера приёма не используется.
  if (result == MPI_SUCCESS) {
    unpackHalo(grid, 0, packet, grid->recvBuffer);
  }
  return result;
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
static int sendRightBoundary(Grid *grid, const Packet *packet) {
  if (grid->rightRank == MPI_PROC_NULL) {
    return MPI_SUCCESS;
  }

  int count = GHOST * packet->lineCount;
  // Последний собственный слой — GHOST+ownedLayerCount-1.
  // Поэтому последние GHOST собственных слоёв начинаются с ownedLayerCount.
  int firstLayer = grid->ownedLayerCount;
  packHalo(grid, firstLayer, packet, grid->sendBuffer);
  return MPI_Ssend(grid->sendBuffer, count, MPI_FLOAT,
                   grid->rightRank, TAG_UPDATED_BOUNDARY, grid->comm);
}

// Второй проход: пакеты независимых линий движутся волной слева направо.
// Все ранги обрабатывают пакеты в одном порядке. Пока следующий ранг считает
// полученный пакет, предыдущий может начинать свой следующий пакет.
static int relaxI(Grid *grid, const FailureEvent *failure, bool *injected) {
  int packetSize = min(PACKET_LINES, LINE_COUNT);

  for (int firstLine = 0; firstLine < LINE_COUNT; firstLine += packetSize) {
    // Ограничиваем размер последнего пакета оставшимся числом линий.
    int lineCount = min(packetSize, LINE_COUNT - firstLine);
    Packet packet = makePacket(firstLine, lineCount);

    int result = receiveLeftBoundary(grid, &packet);
    if (result != MPI_SUCCESS) {
      return result;
    }
    relaxIPacket(grid, &packet);

    // failure передаётся только текущему владельцу запланированного блока.
    // Отказ происходит после локального расчёта, до отправки пакета соседу.
    int packetNumber = firstLine / packetSize + 1;
    if (failure != NULL && packetNumber == failure->packet) {
      int worldRank;
      MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
      printf("WAVE_FAIL step=%d block=%d packet=%d failed_world=%d\n",
             failure->step, grid->rank, packetNumber, worldRank);

      // Отзыв неколлективный: соседние рабочие выходят из ожидающих обменов.
      // MPI_COMM_WORLD остаётся рабочим для согласования замены.
      result = MPIX_Comm_revoke(grid->comm);
      if (result != MPI_SUCCESS) {
        fprintf(stderr, "Cannot revoke working communicator: %d\n", result);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return result;
      }
      *injected = true;
      return MPIX_ERR_REVOKED;
    }

    result = sendRightBoundary(grid, &packet);
    if (result != MPI_SUCCESS) {
      return result;
    }
  }
  return MPI_SUCCESS;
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
static int relax(Grid *grid, const FailureEvent *failure, bool *injected, float *eps) {
  *injected = false;
  relaxK(grid);
  int result = exchangeInitialBoundaries(grid);
  if (result != MPI_SUCCESS) {
    return result;
  }
  result = relaxI(grid, failure, injected);
  if (result != MPI_SUCCESS) {
    return result;
  }
  float localEps = relaxJ(grid);
  // Если другой процесс отозвал коммуникатор, редукция тоже может вернуть
  // MPIX_ERR_REVOKED. eps используется лишь при согласованном успехе шага.
  return MPI_Allreduce(&localEps, eps, 1, MPI_FLOAT, MPI_MAX, grid->comm);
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

// Режим без контрольных точек: все запущенные MPI-ранги являются рабочими.
static int runBaseline(void) {
  Grid grid = {0};
  if (!initGrid(&grid, MPI_COMM_WORLD)) {
    return EXIT_FAILURE;
  }
  initField(&grid);

  // Время измеряется только для вычислительного цикла, включая обмены.
  MPI_Barrier(grid.comm);
  double start = MPI_Wtime();
  int completed = 0;
  float eps = 0.;

  for (int it = 1; it <= ITMAX; ++it) {
    bool injected;
    if (relax(&grid, NULL, &injected, &eps) != MPI_SUCCESS) {
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      return EXIT_FAILURE;
    }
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
  return EXIT_SUCCESS;
}

// Контрольные точки и управление логическими отказами на границе и внутри итераций.
// Начальное eps=0 не означает сходимость: нужен хотя бы один полный шаг.
static bool calculationFinished(const CheckpointState *state) {
  return state->completed >= ITMAX ||
         (state->completed > 0 && state->eps < MAXEPS);
}

// CRC32/IEEE: контрольная сумма вычисляется по байтам собственного блока.
static uint32_t crc32(const void *data, size_t size) {
  const unsigned char *bytes = data;
  uint32_t crc = UINT32_MAX;
  for (size_t i = 0; i < size; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ ((crc & 1u) ? UINT32_C(0xedb88320) : 0);
    }
  }
  return ~crc;
}

// Сериализация заголовка в little-endian: сначала записываем младший байт.
// Формат на диске не зависит от выравнивания полей C-структур.
static void put32(unsigned char *out, uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out[i] = (unsigned char)(value >> (8 * i));
  }
}

static void put64(unsigned char *out, uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out[i] = (unsigned char)(value >> (8 * i));
  }
}

// Обратное преобразование байтов заголовка в целое число.
static uint32_t get32(const unsigned char *in) {
  uint32_t value = 0;
  for (int i = 0; i < 4; ++i) {
    value |= (uint32_t)in[i] << (8 * i);
  }
  return value;
}

static uint64_t get64(const unsigned char *in) {
  uint64_t value = 0;
  for (int i = 0; i < 8; ++i) {
    value |= (uint64_t)in[i] << (8 * i);
  }
  return value;
}

// Сохраняем битовое представление float/double без численного преобразования.
static uint32_t floatBits(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  return bits;
}

static uint64_t doubleBits(double value) {
  uint64_t bits;
  memcpy(&bits, &value, sizeof bits);
  return bits;
}

static float readFloat(const unsigned char *in) {
  uint32_t bits = get32(in);
  float value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

static double readDouble(const unsigned char *in) {
  uint64_t bits = get64(in);
  double value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

// Поле и таблица CRC записываются нативными MPI-типами. Проверяем, что
// нативное представление соответствует согласованному формату little-endian.
static bool checkpointFormatSupported(void) {
  uint32_t one = 1;
  return CHAR_BIT == 8 && sizeof(float) == 4 && sizeof(double) == 8 &&
         FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53 &&
         *(const unsigned char *)&one == 1 &&
         floatBits(1.0f) == UINT32_C(0x3f800000) &&
         doubleBits(1.0) == UINT64_C(0x3ff0000000000000);
}

// Файл состоит из заголовка, глобального поля и последовательности CRC32.
// Смещения заданы в байтах (исходное файловое представление MPI_BYTE).
static uint64_t fieldValues(void) {
  return (uint64_t)N * N * N;
}

static MPI_Offset checksumOffset(void) {
  return HEADER_SIZE + (MPI_Offset)fieldValues() * sizeof(float);
}

static MPI_Offset checkpointSize(int workerCount) {
  return checksumOffset() + (MPI_Offset)workerCount * sizeof(uint32_t);
}

// Глобальный номер первого слоя определяет позицию блока в файле.
// При замене физического владельца эта позиция сохраняется.
static MPI_Offset blockOffset(const Grid *grid) {
  return HEADER_SIZE + (MPI_Offset)grid->firstGlobalLayer * N * N * sizeof(float);
}

// Контрольная сумма блока хранится по индексу его рабочего ранга.
static MPI_Offset blockChecksumOffset(const Grid *grid) {
  return checksumOffset() + (MPI_Offset)grid->rank * sizeof(uint32_t);
}

// Число значений для MPI-IO включает только собственные слои.
static int ownedValues(const Grid *grid) {
  return grid->ownedLayerCount * N * N;
}

static uint32_t ownedChecksum(const Grid *grid) {
  return crc32(grid->a[GHOST], (size_t)ownedValues(grid) * sizeof(float));
}

// Заголовок содержит параметры задачи и состояние расчёта.
// COMPLETE пишется после сохранения поля, а CRC защищает метаданные.
static void encodeHeader(unsigned char header[HEADER_SIZE], const Grid *grid,
                         const CheckpointState *state) {
  memset(header, 0, HEADER_SIZE);
  memcpy(header, "MPIRELAX", 8);
  put32(header + H_VERSION, CHECKPOINT_VERSION);
  put32(header + H_HEADER_SIZE, HEADER_SIZE);
  put32(header + H_COMPLETE, 1);
  put32(header + H_N, N);
  put32(header + H_WORKERS, grid->size);
  put32(header + H_STEP, state->completed);
  put32(header + H_ITMAX, ITMAX);
  put32(header + H_PACKET_LINES, min(PACKET_LINES, LINE_COUNT));
  put32(header + H_MAXEPS, floatBits(MAXEPS));
  put32(header + H_EPS, floatBits(state->eps));
  put64(header + H_TIME, doubleBits(state->computeSeconds));
  put64(header + H_VALUES, fieldValues());
  put64(header + H_PAYLOAD_BYTES, fieldValues() * sizeof(float));
  put64(header + H_CHECKSUM_OFFSET, (uint64_t)checksumOffset());
  put32(header + H_REPRESENTATION, FLOAT32_LE);
  put32(header + H_ELEMENT_SIZE, sizeof(float));
  put32(header + H_FINISHED, calculationFinished(state));
  put32(header + H_CHECKSUM_ALGORITHM, CHECKSUM_CRC32);
  put32(header + H_HEADER_CRC, crc32(header, H_HEADER_CRC));
}

// Проверяем формат, целостность и совместимость параметров с текущим запуском.
// Выдаём восстановленное состояние только после всех проверок.
static bool decodeHeader(const unsigned char header[HEADER_SIZE], const Grid *grid,
                         int expectedStep, CheckpointState *state) {
  if (memcmp(header, "MPIRELAX", 8) != 0 ||
      get32(header + H_HEADER_CRC) != crc32(header, H_HEADER_CRC) ||
      get32(header + H_VERSION) != CHECKPOINT_VERSION ||
      get32(header + H_HEADER_SIZE) != HEADER_SIZE ||
      get32(header + H_COMPLETE) != 1 ||
      get32(header + H_N) != N ||
      get32(header + H_WORKERS) != (uint32_t)grid->size ||
      get32(header + H_STEP) != (uint32_t)expectedStep ||
      expectedStep <= 0 || expectedStep > ITMAX ||
      expectedStep % CHECKPOINT_PERIOD != 0 ||
      get32(header + H_ITMAX) != ITMAX ||
      get32(header + H_PACKET_LINES) != (uint32_t)min(PACKET_LINES, LINE_COUNT) ||
      get32(header + H_MAXEPS) != floatBits(MAXEPS) ||
      get64(header + H_VALUES) != fieldValues() ||
      get64(header + H_PAYLOAD_BYTES) != fieldValues() * sizeof(float) ||
      get64(header + H_CHECKSUM_OFFSET) != (uint64_t)checksumOffset() ||
      get32(header + H_REPRESENTATION) != FLOAT32_LE ||
      get32(header + H_ELEMENT_SIZE) != sizeof(float) ||
      get32(header + H_CHECKSUM_ALGORITHM) != CHECKSUM_CRC32) {
    return false;
  }

  CheckpointState restored = {
    .completed = expectedStep,
    .eps = readFloat(header + H_EPS),
    .computeSeconds = readDouble(header + H_TIME)
  };
  if (!isfinite(restored.eps) || restored.eps < 0 ||
      !isfinite(restored.computeSeconds) || restored.computeSeconds < 0 ||
      get32(header + H_FINISHED) != (uint32_t)calculationFinished(&restored)) {
    return false;
  }

  *state = restored;
  return true;
}

// Минимум флагов успеха 0/1 равен единице, только если все ранги успешны.
// Это позволяет всем участникам одинаково решить, выполнять ли следующую
// коллективную операцию MPI-IO, чтобы ни один из них не остался в ожидании.
static bool allSucceeded(MPI_Comm comm, bool localSuccess) {
  int local = localSuccess ? 1 : 0;
  int global;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, comm);
  return global != 0;
}

// Проверяем и код возврата MPI-IO, и точное число переданных элементов.
static bool transferSucceeded(int result, MPI_Status *status,
                              MPI_Datatype datatype, int expectedCount) {
  if (result != MPI_SUCCESS) {
    return false;
  }
  int actualCount;
  return MPI_Get_count(status, datatype, &actualCount) == MPI_SUCCESS &&
         actualCount == expectedCount;
}

// Имя готовой версии зависит от завершённой итерации. Рабочий файл
// имеет уникальный номер попытки, в том числе при повторном расчёте шага.
static void checkpointPath(char path[PATH_MAX], const char *directory, int step) {
  snprintf(path, PATH_MAX, "%s/checkpoint_%04d.bin", directory, step);
}

// Файл открывают совместно текущие рабочие ранги; ошибки чтения и записи
// возвращаются приложению для согласованного решения о пригодности файла.
static bool openCheckpoint(const Grid *grid, const char *path, int mode,
                           MPI_File *file) {
  int result = MPI_File_open(grid->comm, path, mode, MPI_INFO_NULL, file);
  if (!allSucceeded(grid->comm, result == MPI_SUCCESS)) {
    // Если открытие не удалось на части рангов, закрыть файл коллективно
    // уже нельзя. Все логические ранги ещё живы, завершаем весь запуск.
    if (result == MPI_SUCCESS) {
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    return false;
  }
  if (!allSucceeded(grid->comm,
                    MPI_File_set_errhandler(*file, MPI_ERRORS_RETURN) == MPI_SUCCESS)) {
    MPI_File_close(file);
    return false;
  }
  return true;
}

// Каждый ранг записывает только свои слои. Завершённое имя появляется
// после записи поля, CRC, заголовка, синхронизации и закрытия файла.
static bool writeCheckpoint(const Grid *grid, const char *directory,
                            const CheckpointState *state, int attempt) {
  char path[PATH_MAX];
  char temporary[PATH_MAX];
  checkpointPath(path, directory, state->completed);
  snprintf(temporary, sizeof temporary, "%s/checkpoint_%04d_%04d.tmp",
           directory, state->completed, attempt);

  // Пишем в уникальное временное имя; предыдущие готовые точки
  // остаются доступными до успешной публикации новой.
  MPI_File file = MPI_FILE_NULL;
  if (!openCheckpoint(grid, temporary,
                      MPI_MODE_WRONLY | MPI_MODE_CREATE | MPI_MODE_EXCL, &file)) {
    return false;
  }

  // Резервируем точную длину файла, затем записываем непересекающиеся
  // части глобального поля. a[GHOST] — первый собственный слой процесса.
  bool ok = allSucceeded(grid->comm,
                          MPI_File_set_size(file, checkpointSize(grid->size)) == MPI_SUCCESS);
  if (ok) {
    MPI_Status status;
    int result = MPI_File_write_at_all(file, blockOffset(grid), grid->a[GHOST],
                                      ownedValues(grid), MPI_FLOAT, &status);
    ok = allSucceeded(grid->comm,
                      transferSucceeded(result, &status, MPI_FLOAT, ownedValues(grid)));
  }

  // Синхронизируем массив перед записью контрольных сумм.
  if (ok) {
    ok = allSucceeded(grid->comm, MPI_File_sync(file) == MPI_SUCCESS);
  }

  // Каждый рабочий записывает свою CRC32 в таблицу по номеру блока.
  if (ok) {
    uint32_t checksum = ownedChecksum(grid);
    MPI_Status status;
    int result = MPI_File_write_at_all(file, blockChecksumOffset(grid),
                                      &checksum, 1, MPI_UINT32_T, &status);
    ok = allSucceeded(grid->comm,
                      transferSucceeded(result, &status, MPI_UINT32_T, 1));
  }

  // Заголовок с признаком COMPLETE пишется последним и только после согласия
  // всех записавших свои части рабочих процессов.
  if (ok) {
    bool headerWritten = true;
    if (grid->rank == 0) {
      unsigned char header[HEADER_SIZE];
      MPI_Status status;
      encodeHeader(header, grid, state);
      int result = MPI_File_write_at(file, 0, header, HEADER_SIZE, MPI_BYTE, &status);
      headerWritten = transferSucceeded(result, &status, MPI_BYTE, HEADER_SIZE);
    }
    ok = allSucceeded(grid->comm, headerWritten);
  }

  if (ok) {
    ok = allSucceeded(grid->comm, MPI_File_sync(file) == MPI_SUCCESS);
  }

  // Файл закрываем коллективно даже при ошибке предыдущего шага.
  // Публикация возможна только после успешной синхронизации и закрытия.
  bool closed = allSucceeded(grid->comm, MPI_File_close(&file) == MPI_SUCCESS);
  ok = ok && closed;
  int published = 0;

  if (grid->rank == 0 && ok) {
    published = rename(temporary, path) == 0;
    if (!published) {
      perror("rename checkpoint");
    }
  }
  // Файл переименовывает рабочий ранг 0; остальные ждут результат rename.
  MPI_Bcast(&published, 1, MPI_INT, 0, grid->comm);
  return published != 0;
}

// Проверяем заголовок и точный размер до чтения поля. CRC выявляет
// неполные или повреждённые данные в каждом логическом блоке.
static bool readCheckpoint(const Grid *grid, const char *directory, int step,
                           CheckpointState *state) {
  char path[PATH_MAX];
  checkpointPath(path, directory, step);

  // Ранг 0 проверяет наличие и размер готового файла.
  // Его решение распространяется до коллективного открытия.
  int exists = 0;
  if (grid->rank == 0) {
    struct stat info;
    exists = stat(path, &info) == 0 && info.st_size == checkpointSize(grid->size);
  }
  MPI_Bcast(&exists, 1, MPI_INT, 0, grid->comm);
  if (!exists) {
    return false;
  }

  MPI_File file = MPI_FILE_NULL;
  if (!openCheckpoint(grid, path, MPI_MODE_RDONLY, &file)) {
    return false;
  }

  // Все рабочие читают и проверяют один заголовок, прежде чем менять поле.
  unsigned char header[HEADER_SIZE] = {0};
  MPI_Status status;
  int result = MPI_File_read_at_all(file, 0, header, HEADER_SIZE, MPI_BYTE, &status);
  CheckpointState restored;
  bool ok = allSucceeded(grid->comm,
                        transferSucceeded(result, &status, MPI_BYTE, HEADER_SIZE) &&
                        decodeHeader(header, grid, step, &restored));

  // Загружаем каждый собственный блок напрямую в локальное поле.
  if (ok) {
    result = MPI_File_read_at_all(file, blockOffset(grid), grid->a[GHOST],
                                 ownedValues(grid), MPI_FLOAT, &status);
    ok = allSucceeded(grid->comm,
                      transferSucceeded(result, &status, MPI_FLOAT, ownedValues(grid)));
  }

  // Повреждение даже одного блока приводит к отклонению всей точки.
  if (ok) {
    uint32_t storedChecksum;
    result = MPI_File_read_at_all(file, blockChecksumOffset(grid),
                                 &storedChecksum, 1, MPI_UINT32_T, &status);
    ok = allSucceeded(grid->comm,
                      transferSucceeded(result, &status, MPI_UINT32_T, 1) &&
                      storedChecksum == ownedChecksum(grid));
  }

  bool closed = allSucceeded(grid->comm, MPI_File_close(&file) == MPI_SUCCESS);
  // Восстановленные метаданные принимаем после успешной проверки данных.
  // При ошибке restoreLatest попробует предыдущую версию.
  if (ok && closed) {
    *state = restored;
    return true;
  }
  return false;
}

// Ищем от последней опубликованной версии к более ранним.
// Если до отказа ещё нет подходящей точки, повторяем исходную инициализацию.
static CheckpointState restoreLatest(Grid *grid, const char *directory,
                                     int lastCheckpointStep) {
  CheckpointState state = {0};
  for (int step = lastCheckpointStep; step > 0; step -= CHECKPOINT_PERIOD) {
    if (readCheckpoint(grid, directory, step, &state)) {
      return state;
    }
    if (grid->rank == 0) {
      printf("CHECKPOINT_REJECT step=%d\n", step);
    }
  }
  initField(grid);
  return state;
}

// --fail STEP:BLOCK — логический отказ после итерации.
// --fail-wave STEP:BLOCK:PACKET — отказ перед отправкой пакета (номер с 1).
static bool parseFailure(const char *text, bool insideWave, FailureEvent *event) {
  char *end;
  errno = 0;
  long step = strtol(text, &end, 10);
  if (errno || end == text || *end != ':' || step < 1 || step > ITMAX) {
    return false;
  }
  const char *blockText = end + 1;
  errno = 0;
  long block = strtol(blockText, &end, 10);
  if (errno || end == blockText || block < 0 || block > INT_MAX) {
    return false;
  }

  long packet = 0;
  if (insideWave) {
    if (*end != ':') {
      return false;
    }
    const char *packetText = end + 1;
    errno = 0;
    packet = strtol(packetText, &end, 10);
    if (errno || end == packetText || packet < 1 || packet > INT_MAX) {
      return false;
    }
  }
  if (*end != '\0') {
    return false;
  }

  event->step = (int)step;
  event->block = (int)block;
  event->packet = (int)packet;
  event->consumed = false;
  return true;
}

// Аргументы позволяют создать новый каталог и запланировать отказы.
// Для одного шага допускается только одно событие.
static bool parseOptions(int argc, char **argv, Options *options) {
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--checkpoint-dir") == 0 && i + 1 < argc &&
        options->directory == NULL) {
      options->directory = argv[++i];
      if (options->directory[0] == '\0' ||
          strlen(options->directory) > PATH_MAX - 80) {
        return false;
      }
    } else if ((strcmp(argv[i], "--fail") == 0 ||
                strcmp(argv[i], "--fail-wave") == 0) && i + 1 < argc) {
      bool insideWave = strcmp(argv[i], "--fail-wave") == 0;
      FailureEvent *event = &options->events[options->eventCount++];
      if (!parseFailure(argv[++i], insideWave, event)) {
        return false;
      }
      for (int previous = 0; previous < options->eventCount - 1; ++previous) {
        if (options->events[previous].step == event->step) {
          return false;
        }
      }
    } else {
      return false;
    }
  }
  return options->directory != NULL || options->eventCount == 0;
}

// Создаём коммуникатор в порядке логических блоков, а не физических рангов.
// Резервные и выбывшие процессы получают MPI_COMM_NULL и управляют расчётом
// только через MPI_COMM_WORLD. initGrid видит прежнее число рабочих рангов.
static bool createWorkers(int worldRank, int workerCount, const int *blockOwners,
                          MPI_Comm *workComm, Grid *grid) {
  int block = MPI_UNDEFINED;
  for (int i = 0; i < workerCount; ++i) {
    if (blockOwners[i] == worldRank) {
      block = i;
      break;
    }
  }
  // color=0 объединяет владельцев блоков, key=block сортирует их по i.
  // Резерв, занявший блок 1, получит рабочий ранг 1.
  // MPI_UNDEFINED исключает резервные и выбывшие ранги из рабочей группы.
  MPI_Comm_split(MPI_COMM_WORLD, block == MPI_UNDEFINED ? MPI_UNDEFINED : 0,
                 block == MPI_UNDEFINED ? 0 : block, workComm);
  bool ok = true;
  if (*workComm != MPI_COMM_NULL) {
    // Каждый новый рабочий коммуникатор должен возвращать ошибки MPI,
    // иначе стандартный обработчик завершит всё приложение при отзыве.
    ok = MPI_Comm_set_errhandler(*workComm, MPI_ERRORS_RETURN) == MPI_SUCCESS &&
         initGrid(grid, *workComm);
  }
  return allSucceeded(MPI_COMM_WORLD, ok);
}

// Старые рабочие, в том числе логически выбывающий ранг, освобождают
// только свой рабочий коммуникатор. Управляющий MPI_COMM_WORLD сохраняется.
static void releaseWorkers(MPI_Comm *workComm, Grid *grid) {
  if (*workComm != MPI_COMM_NULL) {
    freeGrid(grid);
    if (MPI_Comm_free(workComm) != MPI_SUCCESS) {
      fprintf(stderr, "Cannot free working communicator\n");
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
  }
}

// Все исходные ранги получают состояние, прочитанное новым рабочим корнем.
// root — физический владелец блока 0, который мог измениться после отказа.
static void broadcastState(CheckpointState *state, int root) {
  MPI_Bcast(&state->completed, 1, MPI_INT, root, MPI_COMM_WORLD);
  MPI_Bcast(&state->eps, 1, MPI_FLOAT, root, MPI_COMM_WORLD);
  MPI_Bcast(&state->computeSeconds, 1, MPI_DOUBLE, root, MPI_COMM_WORLD);
}

// В сценарии логического отказа только выбранный владелец блока сообщает
// о событии. Все исходные ранги получают один номер события через управление.
static int detectFailure(const Options *options, int worldRank,
                         const int *blockOwners, int completed) {
  // Кодируем отсутствие события нулём, а найденный индекс i как i+1.
  // Это позволяет согласовать событие через MPI_MAX даже при i=0.
  int localEvent = 0;
  for (int i = 0; i < options->eventCount; ++i) {
    const FailureEvent *event = &options->events[i];
    if (!event->consumed && event->packet == 0 && event->step == completed &&
        blockOwners[event->block] == worldRank) {
      localEvent = i + 1;
    }
  }
  int globalEvent;
  MPI_Allreduce(&localEvent, &globalEvent, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  // Возвращаем -1 при отсутствии отказа или индекс события в events.
  return globalEvent - 1;
}

// Проверяем совместимость параметров на всех физических рангах, пока
// рабочий коммуникатор ещё не создан. Соседи должны владеть четырьмя слоями.
static bool validateRecoveryOptions(const Options *options, int worldRank,
                                    int workerCount) {
  bool valid = workerCount > 0 && checkpointFormatSupported() &&
               N >= 9 && (size_t)N * N * N <= INT_MAX &&
               ITMAX >= 1 && PACKET_LINES >= 1 &&
               (workerCount == 1 || N / workerCount >= GHOST);

  bool needUlfm = false;
  for (int i = 0; i < options->eventCount; ++i) {
    const FailureEvent *event = &options->events[i];
    if (event->block >= workerCount) {
      valid = false;
    }
    if (event->packet > 0) {
      needUlfm = true;
      if (valid) {
        int packetSize = min(PACKET_LINES, LINE_COUNT);
        int packetCount = (LINE_COUNT + packetSize - 1) / packetSize;
        if (event->packet > packetCount) {
          valid = false;
        }
      }
    }
  }
  // ULFM должен быть активирован при запуске, а не только присутствовать
  // в собранной библиотеке. Иначе revoke не обеспечит выход из обменов.
  if (needUlfm && !allSucceeded(MPI_COMM_WORLD, ulfmEnabled())) {
    if (worldRank == 0) {
      fprintf(stderr, "--fail-wave requires Open MPI with --with-ft ulfm\n");
    }
    return false;
  }
  bool globallyValid = allSucceeded(MPI_COMM_WORLD, valid);
  if (!globallyValid && worldRank == 0) {
    fprintf(stderr, "Invalid checkpoint configuration (check worker/reserve count, "
                    "grid size, failure block and packet ranges)\n");
  }
  return globallyValid;
}

// Новый каталог создаёт физический ранг 0. Если попытка неудачна,
// все ранги получают одинаковый статус и завершают запуск.
static bool prepareCheckpointDirectory(const char *directory, int worldRank) {
  int directoryCreated = 0;
  if (worldRank == 0) {
    directoryCreated = mkdir(directory, 0755) == 0;
    if (!directoryCreated) {
      perror("mkdir checkpoint directory");
    }
  }
  MPI_Bcast(&directoryCreated, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return directoryCreated != 0;
}

// Open MPI 5.0.9 предоставляет атрибут MPIX_FT для исходного коммуникатора;
// он показывает, включена ли поддержка ULFM при запуске приложения.
static bool ulfmEnabled(void) {
  int *enabled = NULL;
  int found = 0;
  return MPI_Comm_get_attr(MPI_COMM_WORLD, MPIX_FT, &enabled, &found) == MPI_SUCCESS &&
         found && enabled != NULL && *enabled != 0;
}

// У всех исходных рангов одинаковый список событий. Сам отказ может
// инициировать только текущий владелец указанного логического блока.
static int findWaveFailure(const Options *options, int step) {
  for (int i = 0; i < options->eventCount; ++i) {
    const FailureEvent *event = &options->events[i];
    if (!event->consumed && event->packet > 0 && event->step == step) {
      return i;
    }
  }
  return -1;
}

static bool isRevokedError(int result) {
  int errorClass;
  return MPI_Error_class(result, &errorClass) == MPI_SUCCESS &&
         errorClass == MPIX_ERR_REVOKED;
}

// Попытка полного вычислительного шага с резервами. Сначала все физические
// ранги согласуют успех или факт прерывания. Только при успехе распространяем
// eps и увеличиваем completed — иначе частичный шаг считается отброшенным.
static IterationResult advanceRecoveryIteration(Grid *grid, MPI_Comm workComm,
                                               CheckpointState *state, int root,
                                               const Options *options) {
  int attempt = state->completed + 1;
  int plannedEvent = findWaveFailure(options, attempt);
  double localSeconds = 0.;
  float eps = 0.;
  bool injected = false;
  int result = MPI_SUCCESS;

  if (workComm != MPI_COMM_NULL) {
    const FailureEvent *failure = NULL;
    if (plannedEvent >= 0 && grid->rank == options->events[plannedEvent].block) {
      failure = &options->events[plannedEvent];
    }
    double start = MPI_Wtime();
    result = relax(grid, failure, &injected, &eps);
    localSeconds = MPI_Wtime() - start;

    if (result != MPI_SUCCESS) {
      // В согласованном логическом режиме ожидается только отзыв workComm.
      // Реальная гибель MPI-ранга требует иного восстановления MPI_COMM_WORLD.
      if (!isRevokedError(result)) {
        fprintf(stderr, "Unexpected MPI error at step %d block %d: %d\n",
                attempt, grid->rank, result);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      }
      int worldRank;
      MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
      printf("WAVE_ABORT step=%d block=%d world=%d error=MPIX_ERR_REVOKED\n",
             attempt, grid->rank, worldRank);
    }
  }

  // Прерванные рабочие и резервы встречаются на управляющем коммуникаторе.
  // Только инициатор передаёт i+1; остальные сообщают 0.
  // Сумма также подсчитывает число рабочих, получивших ошибку отзыва.
  int local[3] = {result != MPI_SUCCESS, injected ? plannedEvent + 1 : 0, injected};
  int global[3];
  MPI_Allreduce(local, global, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

  if (global[0] != 0 || global[2] != 0) {
    int eventIndex = -1;
    if (global[2] == 1 && plannedEvent >= 0 &&
        global[1] == plannedEvent + 1 && global[0] > 0) {
      eventIndex = plannedEvent;
    }
    if (eventIndex >= 0) {
      int worldRank;
      MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
      if (worldRank == 0) {
        printf("WAVE_INTERRUPTED step=%d completed=%d revoked_workers=%d\n",
               attempt, state->completed, global[0]);
      }
    }
    IterationResult interrupted = {.completed = false, .eventIndex = eventIndex};
    return interrupted;
  }

  // Если событие было запланировано на этот шаг, его отсутствие означает,
  // что инъекция не выполнилась. Не считаем такой шаг успешным тестом отказа.
  if (plannedEvent >= 0) {
    IterationResult unexpected = {.completed = false, .eventIndex = -1};
    return unexpected;
  }

  // Лишь после единого решения об успехе можно использовать eps и время.
  MPI_Bcast(&eps, 1, MPI_FLOAT, root, MPI_COMM_WORLD);
  double iterationSeconds;
  MPI_Allreduce(&localSeconds, &iterationSeconds, 1, MPI_DOUBLE, MPI_MAX,
                MPI_COMM_WORLD);
  state->eps = eps;
  state->computeSeconds += iterationSeconds;
  ++state->completed;
  IterationResult completed = {.completed = true, .eventIndex = -1};
  return completed;
}

// Главный сценарий отказоустойчивости. Все исходные ранги выполняют
// одинаковую последовательность управляющих действий. Только участники
// workComm выполняют вычислительный алгоритм и MPI-IO.
//
// Цикл управления:
//  1. Завершить полную итерацию k -> i -> j и согласовать eps.
//  2. Проверить отказ. Если он произошёл, заменить владельца блока,
//     пересоздать рабочий коммуникатор и откатиться к контрольной точке.
//  3. Если отказа нет, сохранить точку при достижении периода записи.
//  4. Продолжить либо завершить вычисления по eps/ITMAX.
static int runWithRecovery(Options *options, int worldRank, int worldSize) {
  // Например, при worldSize=5 имеем три рабочих и два резервных процесса.
  int workerCount = worldSize - RESERVE_COUNT;
  if (!validateRecoveryOptions(options, worldRank, workerCount)) {
    return EXIT_FAILURE;
  }
  if (!prepareCheckpointDirectory(options->directory, worldRank)) {
    return EXIT_FAILURE;
  }

  // blockOwners[блок] = физический ранг владельца.
  // При P=3 таблица сначала [0,1,2], а после отказа блока 1 — [0,3,2].
  // Она одинакова у всех процессов и не откатывается вместе с численным полем.
  int *blockOwners = malloc((size_t)workerCount * sizeof *blockOwners);
  if (!allSucceeded(MPI_COMM_WORLD, blockOwners != NULL)) {
    free(blockOwners);
    return EXIT_FAILURE;
  }
  for (int i = 0; i < workerCount; ++i) {
    blockOwners[i] = i;
  }
  // Ранги от workerCount до worldSize-1 дожидаются назначения блока.
  int nextReserveRank = workerCount;
  // Ноль означает, что готовых контрольных точек пока нет.
  int lastCheckpointStep = 0;
  // Номер попытки обеспечивает уникальность временного файла после отката.
  int checkpointAttempt = 0;

  // Локальный массив получают только рабочие. Резерв выделит его после
  // назначения блока и включения в новый рабочий коммуникатор.
  Grid grid = {0};
  MPI_Comm workComm = MPI_COMM_NULL;
  if (!createWorkers(worldRank, workerCount, blockOwners, &workComm, &grid)) {
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    return EXIT_FAILURE;
  }
  if (workComm != MPI_COMM_NULL) {
    initField(&grid);
  }

  if (worldRank == 0) {
    printf("START workers=%d reserves=%d checkpoint_period=%d\n",
           workerCount, RESERVE_COUNT, CHECKPOINT_PERIOD);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  double start = MPI_Wtime();
  CheckpointState state = {0};
  bool success = true;

  while (!calculationFinished(&state)) {
    // 1. Вычисляем полный шаг и согласуем состояние всех исходных рангов.
    IterationResult iteration = advanceRecoveryIteration(&grid, workComm, &state,
                                                          blockOwners[0], options);

    // 2. Если волна прервана, событие уже согласовано в MPI_COMM_WORLD.
    // В обычной завершённой итерации проверяем только отказы на её границе.
    // В обоих случаях блокирующие операции старой рабочей группы завершились.
    int eventIndex = iteration.completed ?
                     detectFailure(options, worldRank, blockOwners, state.completed) :
                     iteration.eventIndex;
    if (!iteration.completed && eventIndex < 0) {
      if (worldRank == 0) {
        fprintf(stderr, "Cannot identify planned wave failure at step=%d\n",
                state.completed + 1);
      }
      success = false;
      break;
    }
    if (eventIndex >= 0) {
      FailureEvent *event = &options->events[eventIndex];
      // При восстановлении поле и номер шага откатываются, а признак consumed
      // сохраняется, поэтому то же запланированное событие не сработает дважды.
      event->consumed = true;
      int failedRank = blockOwners[event->block];

      if (nextReserveRank == worldSize) {
        if (worldRank == 0) {
          fprintf(stderr, "NO_RESERVE step=%d block=%d failed_world=%d\n",
                  event->step, event->block, failedRank);
        }
        success = false;
        break;
      }

      // Берём первый свободный резерв. Выбывший ранг сохраняет участие
      // в управлении, но никогда больше не будет владельцем блока.
      int replacement = nextReserveRank++;
      if (worldRank == 0) {
        printf("FAIL step=%d block=%d failed_world=%d replacement_world=%d\n",
               event->step, event->block, failedRank, replacement);
      }

      // Все старые рабочие вышли из блокирующих вызовов, нормально или
      // с MPIX_ERR_REVOKED, и согласовали событие в управляющей группе.
      // Освобождаем старый рабочий коммуникатор и локальное поле.
      releaseWorkers(&workComm, &grid);
      // Меняем физического владельца, сохраняя номер логического блока.
      // При пересоздании workComm его место в волне останется прежним.
      blockOwners[event->block] = replacement;
      if (!createWorkers(worldRank, workerCount, blockOwners, &workComm, &grid)) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
      }

      // Все новые рабочие читают одну версию. Таблица владельцев и список уже
      // произошедших отказов остаются актуальными и не откатываются.
      if (workComm != MPI_COMM_NULL) {
        state = restoreLatest(&grid, options->directory, lastCheckpointStep);
      }
      // Новый владелец блока 0 сообщает всем номер принятой точки.
      // Если последняя версия повреждена, будет выбран более ранний шаг.
      broadcastState(&state, blockOwners[0]);
      lastCheckpointStep = state.completed;

      if (worldRank == 0) {
        printf("RESTORE checkpoint=%d next=%d\n", state.completed, state.completed + 1);
      }
      // Возвращаемся к началу цикла: следующая итерация — сохранённый шаг + 1.
      // В этой ветке отброшенное состояние не записывается.
      continue;
    }

    // 3. Если отказа нет, сохраняем точку после каждого десятого шага.
    // При отказе ровно в момент плановой записи сначала выполняется откат,
    // а новая точка может быть записана после повторного расчёта шага.
    if (state.completed % CHECKPOINT_PERIOD == 0) {
      ++checkpointAttempt;
      int published = 0;
      if (workComm != MPI_COMM_NULL) {
        published = writeCheckpoint(&grid, options->directory, &state, checkpointAttempt);
      }
      // В MPI-IO участвуют только рабочие. Результат публикации точки
      // доводим до всех рангов, чтобы они вместе обновили lastCheckpointStep.
      // При неудачной записи предыдущая опубликованная точка остаётся валидной.
      MPI_Bcast(&published, 1, MPI_INT, blockOwners[0], MPI_COMM_WORLD);
      if (published) {
        lastCheckpointStep = state.completed;
      }
      if (worldRank == 0) {
        printf("%s step=%d\n", published ? "CHECKPOINT" : "CHECKPOINT_FAILED",
               state.completed);
      }
    }
  }

  // Полное время запуска включает MPI-IO, управление, откаты и повторные
  // вычисления. В отличие от state.computeSeconds оно не откатывается.
  double localTime = MPI_Wtime() - start;
  double maxTime;
  MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, blockOwners[0], MPI_COMM_WORLD);
  // Итоговый массив принадлежит текущему рабочему составу.
  // Рабочий ранг 0 может быть другим физическим MPI-рангом после замены.
  if (success && workComm != MPI_COMM_NULL) {
    if (grid.rank == 0) {
      printf("N=%d  P=%d  B=%d  iterations=%d  eps=%.9g\n",
             N, grid.size, min(PACKET_LINES, LINE_COUNT),
             state.completed, state.eps);
    }
    printChecksum(&grid);
    if (grid.rank == 0) {
      printf("  time = %.6f s\n", maxTime);
    }
  }

  // Рабочие освобождают свою память и коммуникатор. Все исходные ранги
  // возвращаются в main, где согласованно вызывают MPI_Finalize.
  releaseWorkers(&workComm, &grid);
  free(blockOwners);
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  setvbuf(stdout, NULL, _IOLBF, 0);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // Все исходные ранги разбирают одинаковые аргументы и согласуют успех,
  // чтобы ни один из них не начал MPI-операции при ошибке параметров.
  Options options = {0};
  options.events = calloc((size_t)argc, sizeof *options.events);
  int result = EXIT_FAILURE;

  if (allSucceeded(MPI_COMM_WORLD, options.events != NULL &&
                                    parseOptions(argc, argv, &options))) {
    result = options.directory == NULL ? runBaseline() :
             runWithRecovery(&options, rank, size);
  } else if (rank == 0) {
    fprintf(stderr, "Usage: %s [--checkpoint-dir NEW_DIRECTORY [--fail STEP:BLOCK] "
                    "[--fail-wave STEP:BLOCK:PACKET]...]\n", argv[0]);
  }

  free(options.events);
  MPI_Finalize();
  return result;
}
