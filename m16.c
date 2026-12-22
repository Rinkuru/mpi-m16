#include <mpi.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 15000 // Размер блока матрицы и сегмента вектора.
#define GRID 4 // Размер сети M16 по каждой координате.
#define PROCESS_COUNT (GRID * GRID)
#define TOTAL_SIZE (GRID * N)
#define TAG_VECTOR 10
#define TAG_PART_ANSW 20
#define MESSAGE_COUNT 24
#define MAX_LOCAL_CALLS 4
#define PRINT_LIMIT 8

// Для выбранных входных данных любая сумма не превышает 2048 * N.
#if N < 1 || N > INT32_MAX / (GRID * 64 * 8)
#error "N is outside the supported int32 range"
#endif

enum { SEND_EVENT = 1, RECV_EVENT };

// Запись одного завершённого точечного MPI-вызова.
typedef struct {
  int kind;
  int source;
  int destination;
  int tag;
  int count;
  int order;
} Event;

// У процесса не более двух вертикальных и двух горизонтальных вызовов.
typedef struct {
  int count;
  Event events[MAX_LOCAL_CALLS];
} Trace;

// Координаты (x,y) соответствуют рангу r = 4*x + y.
static int rankAt(int x, int y) {
  return GRID * x + y;
}

// Согласованные формулы генерации по глобальным индексам.
static int32_t matrixValue(int i, int j) {
  return (int32_t)(((int64_t)TOTAL_SIZE * i + j) % 64 + 1);
}

static int32_t vectorValue(int j) {
  return (int32_t)(j % 8 + 1);
}

static int32_t *allocateInts(size_t count) {
  int32_t *buffer = NULL;
  if (count <= SIZE_MAX / sizeof(*buffer)) {
    buffer = malloc(count * sizeof(*buffer));
  }
  if (buffer == NULL) {
    fprintf(stderr, "Ошибка выделения памяти.\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  return buffer;
}

// Инициализация: каждый процесс генерирует только свой блок A_xy.
static void initializeData(int x, int y, int32_t *block, int32_t *segment) {
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      block[(size_t)i * N + j] = matrixValue(x * N + i, y * N + j);
    }
  }

  // Исходные сегменты вектора находятся только в строке x = 1.
  if (x == 1) {
    for (int j = 0; j < N; ++j) {
      segment[j] = vectorValue(y * N + j);
    }
  }
}

// Единая нумерация отправок и приёмов внутри каждого процесса.
static void recordEvent(
    Trace *trace,
    int kind,
    int source,
    int destination,
    int tag,
    int count) {
  if (trace->count >= MAX_LOCAL_CALLS) {
    fprintf(stderr, "Превышено число точечных операций в процессе.\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  Event *event = &trace->events[trace->count];
  event->kind = kind;
  event->source = source;
  event->destination = destination;
  event->tag = tag;
  event->count = count;
  event->order = ++trace->count;
}

// Тег 10 — вектор, тег 20 — частичное произведение или накопленная сумма.
static void sendSegment(
    const int32_t *data,
    int rank,
    int destination,
    int tag,
    Trace *trace) {
  MPI_Ssend(data, N, MPI_INT32_T, destination, tag, MPI_COMM_WORLD);
  recordEvent(trace, SEND_EVENT, rank, destination, tag, N);
}

static void receiveSegment(
    int32_t *data,
    int rank,
    int source,
    int tag,
    Trace *trace) {
  MPI_Status status;
  int receivedCount;

  MPI_Recv(data, N, MPI_INT32_T, source, tag, MPI_COMM_WORLD, &status);
  MPI_Get_count(&status, MPI_INT32_T, &receivedCount);

  // После MPI_Recv данные полностью доступны для вычислений и пересылки.
  recordEvent(
      trace, RECV_EVENT, status.MPI_SOURCE, rank, status.MPI_TAG,
      receivedCount);
  if (receivedCount != N) {
    fprintf(stderr, "Процесс %d получил неправильное число элементов.\n", rank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
}

// Этап 1. Распространяем v_y по каждому столбцу M16.
static void distributeVector(int x, int y, int32_t *segment, Trace *trace) {
  int rank = rankAt(x, y);

  switch (x) {
  case 0:
    receiveSegment(segment, rank, rankAt(1, y), TAG_VECTOR, trace);
    break;
  case 1:
    // Первый такт: x=1 -> x=2. Второй такт: x=1 -> x=0.
    sendSegment(segment, rank, rankAt(2, y), TAG_VECTOR, trace);
    sendSegment(segment, rank, rankAt(0, y), TAG_VECTOR, trace);
    break;
  case 2:
    // Пересылаем сегмент в x=3 только после его полного приёма.
    receiveSegment(segment, rank, rankAt(1, y), TAG_VECTOR, trace);
    sendSegment(segment, rank, rankAt(3, y), TAG_VECTOR, trace);
    break;
  case 3:
    receiveSegment(segment, rank, rankAt(2, y), TAG_VECTOR, trace);
    break;
  }
}

// Этап 2. Последовательно вычисляем локальное произведение p_xy = A_xy * v_y.
static void multiplyBlock(
    const int32_t *block,
    const int32_t *segment,
    int32_t *partial) {
  for (int i = 0; i < N; ++i) {
    int32_t sum = 0;
    for (int j = 0; j < N; ++j) {
      sum += block[(size_t)i * N + j] * segment[j];
    }
    partial[i] = sum;
  }
}

// Принимаем чужой вклад в отдельный буфер и складываем векторы поэлементно.
static void receiveAndAdd(
    int rank,
    int source,
    int32_t *partial,
    int32_t *incoming,
    Trace *trace) {
  receiveSegment(incoming, rank, source, TAG_PART_ANSW, trace);
  for (int i = 0; i < N; ++i) {
    partial[i] += incoming[i];
  }
}

// Этап 3. Собираем четыре вклада каждой строки в её узле y=1.
static void reduceRow(
    int x,
    int y,
    int32_t *partial,
    int32_t *incoming,
    Trace *trace) {
  int rank = rankAt(x, y);

  switch (y) {
  case 0:
    // Третий такт: y=0 -> y=1.
    sendSegment(partial, rank, rankAt(x, 1), TAG_PART_ANSW, trace);
    break;
  case 1:
    // Принимаем сначала p_x0, затем сумму p_x2 + p_x3.
    receiveAndAdd(rank, rankAt(x, 0), partial, incoming, trace);
    receiveAndAdd(rank, rankAt(x, 2), partial, incoming, trace);
    // Теперь partial содержит весь сегмент b_x.
    break;
  case 2:
    // Третий такт: y=3 -> y=2. Четвёртый: y=2 -> y=1.
    receiveAndAdd(rank, rankAt(x, 3), partial, incoming, trace);
    sendSegment(partial, rank, rankAt(x, 1), TAG_PART_ANSW, trace);
    break;
  case 3:
    sendSegment(partial, rank, rankAt(x, 2), TAG_PART_ANSW, trace);
    break;
  }
}

// Собираем только четыре готовых сегмента в порядке x=0,1,2,3.
static void gatherResult(int y, const int32_t *partial, int32_t *resultMpi) {
  int counts[PROCESS_COUNT] = {0};
  int displacements[PROCESS_COUNT] = {0};

  for (int x = 0; x < GRID; ++x) {
    int owner = rankAt(x, 1);
    counts[owner] = N;
    displacements[owner] = x * N;
  }

  MPI_Gatherv(
      partial, y == 1 ? N : 0, MPI_INT32_T, resultMpi, counts, displacements,
      MPI_INT32_T, 0, MPI_COMM_WORLD);
}

// Этап проверки. Процесс 0 независимо считает полный эталон A * v.
static void sequentialReference(int32_t *resultRef) {
  for (int i = 0; i < TOTAL_SIZE; ++i) {
    int64_t sum = 0;
    for (int j = 0; j < TOTAL_SIZE; ++j) {
      sum += (int64_t)matrixValue(i, j) * vectorValue(j);
    }
    resultRef[i] = (int32_t)sum;
  }
}

// При больших N показываем начало массива, сравнение выполняем целиком.
static void printVector(const int32_t *data, int count) {
  int shown = count < PRINT_LIMIT ? count : PRINT_LIMIT;
  printf("[");
  for (int i = 0; i < shown; ++i) {
    printf("%s%" PRId32, i == 0 ? "" : ", ", data[i]);
  }
  if (shown < count) {
    printf(", ...");
  }
  printf("]\n");
}

static int printAndCheckResult(
    const int32_t *resultMpi,
    const int32_t *resultRef) {
  printf("Результат умножения:\n");
  for (int x = 0; x < GRID; ++x) {
    printf("Процесс %2d: b%d = ", rankAt(x, 1), x);
    printVector(resultMpi + x * N, N);
  }

  int matching = 0;
  int firstMismatch = -1;
  for (int i = 0; i < TOTAL_SIZE; ++i) {
    if (resultMpi[i] == resultRef[i]) {
      ++matching;
    } else if (firstMismatch == -1) {
      firstMismatch = i;
    }
  }

  printf("\nРезультат MPI:           ");
  printVector(resultMpi, TOTAL_SIZE);
  printf("Последовательный эталон: ");
  printVector(resultRef, TOTAL_SIZE);
  printf("Совпадение элементов: %d из %d\n", matching, TOTAL_SIZE);
  printf("Проверка: %s\n", matching == TOTAL_SIZE ? "PASS" : "FAIL");
  if (firstMismatch != -1) {
    printf(
        "Первое расхождение: индекс %d, MPI = %" PRId32 ", эталон = %" PRId32
        "\n",
        firstMismatch, resultMpi[firstMismatch], resultRef[firstMismatch]);
  }
  return matching == TOTAL_SIZE;
}

// Ищем запись фактически выполненной операции по паре процессов и тегу.
static const Event *findEvent(
    const Trace *trace,
    int kind,
    int source,
    int destination,
    int tag,
    int *matches) {
  const Event *found = NULL;
  *matches = 0;
  for (int i = 0; i < trace->count; ++i) {
    const Event *event = &trace->events[i];
    if (event->kind == kind && event->source == source &&
        event->destination == destination && event->tag == tag) {
      found = event;
      ++*matches;
    }
  }
  return found;
}

// Сопоставляем реальные отправки и приёмы с аналитическим расписанием.
static int printAndCheckTrace(const Trace traces[PROCESS_COUNT]) {
  // Группы обменов из временной диаграммы: такт, тег, слой откуда и куда.
  const struct {
    int step;
    int tag;
    int from;
    int to;
  } groups[] = {
    {1, TAG_VECTOR,    1, 2},
    {2, TAG_VECTOR,    1, 0},
    {2, TAG_VECTOR,    2, 3},
    {3, TAG_PART_ANSW, 0, 1},
    {3, TAG_PART_ANSW, 3, 2},
    {4, TAG_PART_ANSW, 2, 1}
  };

  int expectedOrder[PROCESS_COUNT] = {0};
  int sends = 0, receives = 0, matched = 0;
  int sizesOk = 1, orderOk = 1;

  for (int rank = 0; rank < PROCESS_COUNT; ++rank) {
    for (int i = 0; i < traces[rank].count; ++i) {
      sends += traces[rank].events[i].kind == SEND_EVENT;
      receives += traces[rank].events[i].kind == RECV_EVENT;
    }
  }

  printf("\nТрасса обменов:\n");
  printf("Тег 10 — распространение исходного вектора\n");
  printf("Тег 20 — сбор частичных результатов\n\n");
  printf("Такт | Процесс-отправитель | Процесс-получатель | Тег | "
         "Элементов | Байт | № вызова отправки | № вызова приёма\n");

  for (size_t group = 0; group < sizeof(groups) / sizeof(groups[0]); ++group) {
    int tag = groups[group].tag;
    for (int i = 0; i < GRID; ++i) {
      // Тег 10 задаёт вертикальный обмен, тег 20 — горизонтальный.
      int source = tag == TAG_VECTOR ? rankAt(groups[group].from, i)
                                     : rankAt(i, groups[group].from);
      int destination = tag == TAG_VECTOR ? rankAt(groups[group].to, i)
                                          : rankAt(i, groups[group].to);
      int sendMatches, recvMatches;
      const Event *sent = findEvent(
          &traces[source], SEND_EVENT, source, destination, tag, &sendMatches);
      const Event *received = findEvent(
          &traces[destination], RECV_EVENT, source, destination, tag,
          &recvMatches);
      int expectedSendOrder = ++expectedOrder[source];
      int expectedRecvOrder = ++expectedOrder[destination];

      // При отсутствии реальной пары не подставляем модельные значения.
      if (sendMatches != 1 || recvMatches != 1) {
        printf(
            "Нет однозначной пары для %d -> %d, тег %d\n", source, destination,
            tag);
        sizesOk = 0;
        orderOk = 0;
        continue;
      }
      ++matched;

      if (sent->count != N || received->count != sent->count) {
        sizesOk = 0;
      }
      if (sent->order != expectedSendOrder ||
          received->order != expectedRecvOrder) {
        orderOk = 0;
      }

      printf(
          "%4d | %19d | %18d | %3d | %9d | %4d | %17d | %15d\n",
          groups[group].step, sent->source, sent->destination, sent->tag,
          sent->count, sent->count * 4, sent->order, received->order);
    }
  }

  // Точный набор пар и локальный порядок подтверждают маршруты и зависимости.
  int routesOk = sends == MESSAGE_COUNT && receives == MESSAGE_COUNT &&
                 matched == MESSAGE_COUNT;
  printf(
      "\nСообщений: %d из %d (отправок: %d, приёмов: %d)\n", matched,
      MESSAGE_COUNT, sends, receives);
  printf("Маршруты и теги: %s\n", routesOk ? "PASS" : "FAIL");
  printf("Размеры сообщений: %s\n", sizesOk ? "PASS" : "FAIL");
  printf("Порядок обменов: %s\n", orderOk ? "PASS" : "FAIL");
  printf("Модельное время T(N): %d условных единиц\n", 400 + 16 * N);
  return routesOk && sizesOk && orderOk;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // Сеть M16 состоит ровно из 16 процессов.
  if (size != PROCESS_COUNT) {
    if (rank == 0) {
      fprintf(
          stderr, "Для M16 нужны %d MPI-процессов. Получено %d.\n",
          PROCESS_COUNT, size);
    }
    MPI_Finalize();
    return EXIT_FAILURE;
  }

  int x = rank / GRID;
  int y = rank % GRID;
  int32_t *block = allocateInts((size_t)N * N);
  int32_t *segment = allocateInts(N);
  int32_t *partial = allocateInts(N);
  int32_t *incoming = allocateInts(N);
  Trace trace = {0};

  initializeData(x, y, block, segment);


  MPI_Barrier(MPI_COMM_WORLD);  // Внутри алгоритма барьеров нет. Только сообщения
  // Измеряем время доставки, локального умножения и сбора результата.
  double mpiStart = MPI_Wtime();
  distributeVector(x, y, segment, &trace);
  multiplyBlock(block, segment, partial);
  reduceRow(x, y, partial, incoming, &trace);
  double localMpiTime = MPI_Wtime() - mpiStart;
  // Результаты находятся в процессах y=1. 

  // Отделяем проверку и организованный вывод от моделируемых обменов.
  MPI_Barrier(MPI_COMM_WORLD);
  // Полное время MPI определяет процесс с наибольшей длительностью.
  double mpiTime = 0.0;
  MPI_Reduce(&localMpiTime, &mpiTime, 1, MPI_DOUBLE, MPI_MAX,
             0, MPI_COMM_WORLD);
  int32_t *resultMpi = rank == 0 ? allocateInts(TOTAL_SIZE) : NULL;
  int32_t *resultRef = rank == 0 ? allocateInts(TOTAL_SIZE) : NULL;
  gatherResult(y, partial, resultMpi);

  // Собираем записи обоих концов всех передач. Все процессы одной архитектуры.
  Trace allTraces[PROCESS_COUNT];
  MPI_Gather(
      &trace, (int)sizeof(trace), MPI_BYTE, allTraces, (int)sizeof(trace),
      MPI_BYTE, 0, MPI_COMM_WORLD);

  int success = 1;
  if (rank == 0) {
    printf("M16: N = %d, процессов = %d\n\n", N, size);

    // Засекаем только вычисление последовательного эталона на процессе 0.
    double referenceStart = MPI_Wtime();
    sequentialReference(resultRef);
    double referenceTime = MPI_Wtime() - referenceStart;

    int resultOk = printAndCheckResult(resultMpi, resultRef);
    int traceOk = printAndCheckTrace(allTraces);
    success = resultOk && traceOk;

    // Фактическое время в секундах выводим отдельно от модельного времени.
    printf("\nФактическое время выполнения:\n");
    printf("MPI (%d процессов): %.9f с\n", PROCESS_COUNT, mpiTime);
    printf("Последовательное умножение (процесс 0): %.9f с\n",
           referenceTime);
  }

  // Передаём итог проверки всем процессам для одинакового кода завершения.
  MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);

  free(resultRef);
  free(resultMpi);
  free(incoming);
  free(partial);
  free(segment);
  free(block);
  MPI_Finalize();
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
