Как собрать нормальную сборку mpi:

1. Ставьте Docker desktop. Зайдите в приложение, чтобы его запустить и он инициализировался
2. Переходите в свою рабочую директорию
3. Выполните:

wget https://download.open-mpi.org/release/open-mpi/v5.0/openmpi-5.0.9.tar.gz

Если у вас не установлен wget, то установите его из пакетного менеджера

4. Выполните:

tar xzf openmpi-5.0.9.tar.gz


5. После этого в рабочей директории создаем Dockerfile (имя файла так и пишем, без расширения)


FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    gfortran \
    git \
    wget \
    curl \
    libhwloc-dev \
    libevent-dev \
    libz-dev \
    ca-certificates \
    python3 \
    flex \
    bison \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt

# Вместо git clone:
COPY openmpi-5.0.9 /opt/openmpi-5.0.9

RUN cd /opt/openmpi-5.0.9 && \
#    ./autogen.pl && \
    ./configure --prefix=/opt/ompi-ulfm \
        --with-ft=ulfm \
        --enable-mpi-io \
        --with-romio \
        --enable-debug \
        CFLAGS="-O2" \
        CXXFLAGS="-O2" \
        FCFLAGS="-O2" && \
    make -j"$(nproc)" && \
    make install && \
    rm -rf /opt/openmpi-5.0.9

ENV PATH="/opt/ompi-ulfm/bin:${PATH}"
ENV LD_LIBRARY_PATH="/opt/ompi-ulfm/lib:${LD_LIBRARY_PATH}"

WORKDIR /workspace


6. Выполняем в рабочей директории docker build -t ulfm-romio .
Контейнер должен успешно собраться

7. При помощи команды

docker run --rm -it \
  -v "$PWD":/workspace \
  -w /workspace \
  ulfm-romio \
  bash

вы переходите в командную оболочку контейнера. Там должен собраться mpi. При этом примонтируется вся рабочая директория на хосте, что позволяет работать с исходным кодом на хосте, а запускать в контейнере без лишних действий.

Проверяем установку mpi:

ompi_info


8. Как работать:
На хосте в рабочей директории пишете код.

В контейнере собираете:

mpicc -O3 -std=c99 main.c -o main


В контейнере запускаете:

mpirun -np 6 --with-ft ulfm --allow-run-as-root ./main
