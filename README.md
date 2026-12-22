# Запуск программы m16.c

```bash
docker run --rm \
  -v "$PWD":/workspace \
  -w /workspace \
  ulfm-romio \
  bash -c '
    mpicc -O3 -std=c99 -Wall -Wextra -Wpedantic m16.c -o m16 &&
    mpirun -np 16 --oversubscribe --with-ft ulfm --allow-run-as-root ./m16
  '
```
