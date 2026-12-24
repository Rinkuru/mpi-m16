# Домашние задания по распределённым системам

Две программы на C/MPI. Исходные данные генерируются внутри каждой программы, поэтому отдельные входные файлы не нужны.

| Задача | Исходник | Отчёт |
|---|---|---|
| 1. Умножение матрицы на вектор в сети M16 | [m16.c](m16.c) | [Markdown](report-task1/m16_отчёт.md), [PDF](report-task1/m16_отчёт.pdf) |
| 2. Отказоустойчивая трёхмерная релаксация | [prog_mpi.c](oldProg-skipod/prog_mpi.c) | [Markdown](report-task2/Отчёт%20по%20задаче%202.md), [PDF](report-task2/Отчёт%20по%20задаче%202.pdf) |

## 1. Подготовка среды на этом компьютере

Репозиторий находится в `/home/leonid/prak26/Распреды/mpi-m16`. Запускайте Docker из родительского каталога `/home/leonid/prak26/Распреды`, где лежат `Dockerfile` и исходники `openmpi-5.0.9/`.

На хосте выполните:

```bash
cd "/home/leonid/prak26/Распреды"
docker image inspect ulfm-romio --format '{{.Id}}'
```

Если образ ещё не собран, выполните из того же каталога:

```bash
docker build -t ulfm-romio .
```

Создайте отдельный каталог для контрольных точек и войдите в контейнер:

```bash
results_dir=$(mktemp -d "$PWD/mpi-results.XXXXXX")
docker run --rm -it \
  -v "$PWD/mpi-m16:/workspace:ro" \
  -v "$results_dir:/results" \
  -w /workspace \
  ulfm-romio bash
```

Контейнер запускается в `/workspace`, где доступен репозиторий. Бинарные файлы собираются в `/tmp` контейнера. Контрольные точки в `/results` сохраняются на хосте в каталоге `mpi-results.*` после выхода из контейнера.

Дальнейшие команды выполняются **внутри контейнера**.

Проверка среды:

```bash
mpicc --showme:version
mpirun --version
ompi_info --param io all
```

`mpicc` собирает C-код с библиотекой MPI. Флаги запуска `--allow-run-as-root` разрешают запуск от root внутри контейнера, а `--oversubscribe` позволяет использовать больше MPI-процессов, чем выделено логических CPU.

## 2. Задача 1 — M16

В программе моделируется сеть 4×4, поэтому требуется ровно 16 MPI-процессов. Параметр N задаёт размер блока N×N, размер всей матрицы равен 4N×4N. В опубликованном исходнике N=15000.

### Быстрая проверка для защиты

Сделаем временную копию с N=1, чтобы проверить ручной пример без изменения исходника. Здесь N задаётся непосредственно через define в исходнике.

```bash
sed -E 's/^#define N [0-9]+/#define N 1/' /workspace/m16.c > /tmp/m16-small.c
mpicc -O3 -std=c99 -Wall -Wextra -Wpedantic -Werror /tmp/m16-small.c -o /tmp/m16
mpirun --allow-run-as-root --oversubscribe -np 16 /tmp/m16
```

Ожидаемый результат: (30, 70, 110, 150), все 4 элемента совпадают с последовательным эталоном. Все четыре проверки (результат, маршруты и теги, размеры сообщений, порядок обменов) должны показать PASS. В трассе 24 передачи с тегами 10 и 20. Модельное время T(N)=400+16N, при N=1 это 416 условных единиц.

Повторите опыт с N=2 или N=1000, заменив число 1 в команде sed и снова выполнив сборку и запуск. При N=1000 ожидается совпадение 4000 элементов и модельное время 16400.

### Запуск с параметрами исходника

```bash
mpicc -O3 -std=c99 -Wall -Wextra -Wpedantic -Werror /workspace/m16.c -o /tmp/m16-full
mpirun --allow-run-as-root --oversubscribe --with-ft ulfm -np 16 /tmp/m16-full
```

При N=15000 только блоки матрицы занимают 14,4 ГБ суммарно. Для демонстрации удобнее N=1 или N=1000. Модельное время в условных единицах и фактическое измерение MPI_Wtime в секундах выводятся отдельно.

## 3. Задача 2 — MPI-релаксация

### Сборка и проверка без отказов

```bash
mpicc -O3 -std=c99 -Wall -Wextra -Wpedantic -Werror /workspace/oldProg-skipod/prog_mpi.c -lm -o /tmp/prog_mpi
mpirun --allow-run-as-root --oversubscribe -np 1 /tmp/prog_mpi
mpirun --allow-run-as-root --oversubscribe -np 2 /tmp/prog_mpi
mpirun --allow-run-as-root --oversubscribe -np 3 /tmp/prog_mpi
```

Во всех трёх случаях ожидается одинаковый результат (P зависит от числа процессов):

```text
N=66  P=3  B=512  iterations=100  eps=0.0420074463
  S = 3669020.000000
```

Эталон можно собрать напрямую из исходной последовательной программы:

```bash
cc -O3 -std=c99 /workspace/oldProg-skipod/var807.c -lm -o /tmp/var807
/tmp/var807
```

Последовательный эталон выдаёт те же S и eps (eps печатается с шестью знаками после запятой). В prog_optimize.c предел по умолчанию равен 2000, поэтому для сравнения с MPI на 100 итерациях следует выставить одинаковый предел.

### Настройки

| Параметр | Значение |
|---|---|
| N | Размер куба, по умолчанию 66 |
| ITMAX | Максимум итераций, по умолчанию 100 |
| PACKET_LINES | Число независимых линий в пакете, по умолчанию 512 |
| --checkpoint-dir NEW_DIRECTORY | Включает восстановление и запись точки каждые 10 завершённых итераций |
| --fail STEP:BLOCK | Логический отказ после завершения итерации STEP, блок BLOCK |
| --fail-wave STEP:BLOCK:PACKET | Логический отказ после вычисления пакета PACKET внутри итерации STEP, до отправки |
| --with-ft ulfm | Включает ULFM в mpirun, нужен для отказа внутри волны |
| --mca io romio341 | Выбирает компонент MPI-IO ROMIO |

Итерации и пакеты нумеруются с 1, логические блоки с 0. При N=66 и B=512 получается 8 пакетов. В режиме восстановления число рабочих процессов равно общему числу процессов минус два резерва, поэтому для трёх рабочих требуется `-np 5`.

### Два отказа внутри волны

Запустите три рабочих процесса и два резерва. Программа создаст каталог `/results/wave-repeat`, сохранит точки каждые 10 итераций и откатится к шагам 10 и 20 после отказов внутри шагов 13 и 24.

```bash
mpirun --allow-run-as-root --oversubscribe --with-ft ulfm --mca io romio341 -np 5 \
  /tmp/prog_mpi --checkpoint-dir /results/wave-repeat \
  --fail-wave 13:1:3 --fail-wave 24:1:2
```

### Остальные проверки восстановления

Перейдите в `/results` и выполните нужные сценарии. Программа создаёт новый каталог контрольных точек для каждого сценария.

```bash
cd /results
mpi_test() {
  mpirun --allow-run-as-root --oversubscribe --with-ft ulfm --mca io romio341 -np 5 /tmp/prog_mpi "$@"
}
mpi_test --checkpoint-dir no_failure
mpi_test --checkpoint-dir early --fail 3:1
mpi_test --checkpoint-dir late --fail 13:1
mpi_test --checkpoint-dir repeated --fail 13:1 --fail 24:1
mpi_test --checkpoint-dir wave_early --fail-wave 3:1:3
mpi_test --checkpoint-dir wave_late --fail-wave 13:1:3
mpi_test --checkpoint-dir wave_repeat --fail-wave 13:1:3 --fail-wave 24:1:2
mpi_test --checkpoint-dir wave_first --fail-wave 13:0:1
mpi_test --checkpoint-dir wave_last --fail-wave 13:2:8
mpi_test --checkpoint-dir mixed --fail 13:1 --fail-wave 24:1:2
mpi_test --checkpoint-dir wave_at_checkpoint --fail-wave 10:1:3
```

| Сценарий | Ожидаемый откат |
|---|---|
| no_failure | Без отката |
| early, wave_early | 0 (повторная инициализация) |
| late, wave_late, wave_first, wave_last | 10 |
| repeated, wave_repeat, mixed | 10, затем 20 |
| wave_at_checkpoint | 0 (шаг 10 прерван до записи) |

Во всех успешно завершённых сценариях ожидаются 100 итераций, eps=0.0420074463 и S=3669020. Результат двух отказов одного блока можно продемонстрировать по строкам:

```text
WAVE_INTERRUPTED step=13 completed=12 revoked_workers=3
FAIL step=13 block=1 failed_world=1 replacement_world=3
RESTORE checkpoint=10 next=11
WAVE_INTERRUPTED step=24 completed=23 revoked_workers=3
FAIL step=24 block=1 failed_world=3 replacement_world=4
RESTORE checkpoint=20 next=21
```

Флаг --fail-wave реализован в исходнике. Отказ логический, физический ранг остаётся живым. MPIX_Comm_revoke прерывает текущие рабочие обмены. ROMIO может вывести предупреждение об ограничениях поддержки реальной гибели MPI-процессов.

### Проверка содержимого контрольных точек

Выполните проверку в каталоге `/results` после сценариев `no_failure` и `wave_repeat`. При стандартных параметрах каждый успешный запуск создаёт 10 файлов checkpoint_0010.bin … checkpoint_0100.bin по 1150124 байта. Сравнить поле последней точки без отказа и после двух отказов можно побитово (128 байт заголовка содержат в том числе измеренное время):

```bash
python3 - <<'PY'
from pathlib import Path
a = Path("no_failure/checkpoint_0100.bin").read_bytes()
b = Path("wave_repeat/checkpoint_0100.bin").read_bytes()
assert len(a) == len(b) == 1150124
assert a[128:] == b[128:]
assert a[44:48] == b[44:48]
print("PASS: поле, CRC блоков и eps совпадают")
PY
```

### Исчерпание резервов и смена параметров

```bash
mpi_test --checkpoint-dir exhausted --fail-wave 13:1:3 --fail-wave 24:1:2 --fail-wave 35:2:1
echo "Код завершения: $?"
```

Ожидается NO_RESERVE step=35 и код завершения 1. Это штатная остановка после использования обоих резервов.

Размер сетки и пакета можно менять при сборке, например:

```bash
mpicc -O3 -std=c99 -Wall -Wextra -Wpedantic -Werror -DN=14 /workspace/oldProg-skipod/prog_mpi.c -lm -o /tmp/prog_mpi-small
mpirun --allow-run-as-root --oversubscribe --with-ft ulfm --mca io romio341 -np 5 /tmp/prog_mpi-small --checkpoint-dir small --fail-wave 13:1:1
```

При N=14 ожидается откат к 10, 17 завершённых итераций, eps=0 и S=5833.456055. При изменении PACKET_LINES, например через `-DPACKET_LINES=256`, пересоберите программу и выбирайте номер пакета в пределах нового числа пакетов.

Каталог контрольных точек должен быть новым для каждого запуска. Функция `mpi_test` доступна в той оболочке Bash, где она определена. Чтобы повторить серию с теми же именами каталогов, создайте новый `results_dir` при следующем запуске контейнера.

Для выхода из контейнера выполните `exit`. В той же оболочке на хосте проверьте сохранённые файлы:

```bash
ls -lh "$results_dir/wave-repeat"
```
