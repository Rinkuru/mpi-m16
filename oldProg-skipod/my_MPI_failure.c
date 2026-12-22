#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>

#define  Max(a,b) ((a)>(b)?(a):(b))
#define  N   66

#define GHOST 4


// Размер будет определяться динамически: local_N + 2*GHOST
float ***A_local; 

// Для размеров
int rank, size;
int istart, iend;
int local_N;      // Количество своих слоев по i

float relax();
void init();
void verify(); 
void exchange_ghosts();
float ***allocate_3d(int n_x, int n_y, int n_z);
void free_3d(float ***arr, int n_x, int n_y);

int main(int argc, char **argv)
{
    int it, itmax = 2000;
    float maxeps = 0.1e-7;
    float global_eps;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int remainder = N % size;
    int count = N / size;
    
    // Распределение нагрузки (балансировка остатка)
    if (rank < remainder) {
        istart = rank * (count + 1);
        local_N = count + 1;
    } else {
        istart = rank * count + remainder;
        local_N = count;
    }
    iend = istart + local_N - 1;


    A_local = allocate_3d(local_N + 2 * GHOST, N, N);

    double start_time = MPI_Wtime();

    init();

    for(it = 1; it <= itmax; it++)
    {
        // Обмен граничными данными
        exchange_ghosts();
        
        float loc_eps = relax();
        
        // Сбор ошибки
        MPI_Allreduce(&loc_eps, &global_eps, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
        
        if (global_eps < maxeps) break;
    }

    verify();

    double end_time = MPI_Wtime();
    if (rank == 0) {
        printf("  time = %lf\n", end_time - start_time);
    }

    free_3d(A_local, local_N + 2 * GHOST, N);
    MPI_Finalize();

    return 0;
}

void init()
{
    int i, j, k, l_i;

    for(l_i = 0; l_i < local_N; l_i++)
    {
        int global_i = istart + l_i; 
        int arr_i = l_i + GHOST;     

        for(j = 0; j <= N - 1; j++)
        for(k = 0; k <= N - 1; k++)
        {
            if(global_i == 0 || global_i == N - 1 || j == 0 || j == N - 1 || k == 0 || k == N - 1) 
                A_local[arr_i][j][k] = 0.;
            else 
                A_local[arr_i][j][k] = (1. + global_i + j + k);
        }
    }
}

void exchange_ghosts() {
    // Обмен данными по оси i (верхняя и нижняя границы)
    // Мы отправляем 4 слоя и принимаем 4 слоя.
    // Объем одного слоя = N * N float
    
    int layer_size = N * N;
    int ghost_vol = GHOST * layer_size;

    // Ссылки на начало буферов
    // Отправляем левым свои данные (начиная с index GHOST) соседу (rank-1)
    // Принимаем от соседа слева в левый ghost (начиная с index 0)
    
    // Отправляем правыем свои данные (начиная с index GHOST + local_N - GHOST) соседу справа (rank+1)
    // Принимаем от соседа справа в правый ghost (начиная с index GHOST + local_N)

    MPI_Status status;
    int prev = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int next = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    // Обмен с левым соседом
    MPI_Sendrecv(&A_local[GHOST][0][0], ghost_vol, MPI_FLOAT, prev, 0,
                 &A_local[0][0][0],     ghost_vol, MPI_FLOAT, prev, 0,
                 MPI_COMM_WORLD, &status);

    // Обмен с правым соседом
    MPI_Sendrecv(&A_local[GHOST + local_N - GHOST][0][0], ghost_vol, MPI_FLOAT, next, 1,
                 &A_local[GHOST + local_N][0][0],         ghost_vol, MPI_FLOAT, next, 1,
                 MPI_COMM_WORLD, &status);
}

float relax()
{
    float eps = 0.;
    int i, j, k;

    // Глобальный цикл: for(i=1; i<=N-2; i++)
    // Локально мы обрабатываем только те i, которые принадлежат [istart, iend]
    // И при этом попадают в диапазон [1, N-2].

    
    int start_loop = GHOST; 
    int end_loop = GHOST + local_N - 1;

    if (istart == 0) start_loop = GHOST + 1;
    if (iend == N - 1) end_loop = GHOST + local_N - 2;

    for(i = start_loop; i <= end_loop; i++)
    for(j = 1; j <= N - 2; j++)
    for(k = 4; k <= N - 5; k++)
    {
        A_local[i][j][k] = (A_local[i][j][k-1]+A_local[i][j][k+1]+
                            A_local[i][j][k-2]+A_local[i][j][k+2]+
                            A_local[i][j][k-3]+A_local[i][j][k+3]+
                            A_local[i][j][k-4]+A_local[i][j][k+4])/8.;
    }

    int start_i2 = start_loop;
    int end_i2 = end_loop;

    if (istart < 4) start_i2 = Max(start_loop, 4 - istart + GHOST);
    if (iend > N - 5) end_i2 = Min(end_loop, (N - 5) - istart + GHOST);

    for(i = start_i2; i <= end_i2; i++)
    for(j = 1; j <= N - 2; j++)
    for(k = 1; k <= N - 2; k++)
    {
        A_local[i][j][k] = (A_local[i-1][j][k]+A_local[i+1][j][k]+
                            A_local[i-2][j][k]+A_local[i+2][j][k]+
                            A_local[i-3][j][k]+A_local[i+3][j][k]+
                            A_local[i-4][j][k]+A_local[i+4][j][k])/8.;
    }

    for(i = start_loop; i <= end_loop; i++)
    for(j = 4; j <= N - 5; j++)
    for(k = 1; k <= N - 2; k++)
    {
        float e = A_local[i][j][k];
        A_local[i][j][k] = (A_local[i][j-1][k]+A_local[i][j+1][k]+
                            A_local[i][j-2][k]+A_local[i][j+2][k]+
                            A_local[i][j-3][k]+A_local[i][j+3][k]+
                            A_local[i][j-4][k]+A_local[i][j+4][k])/8.;
        eps = Max(eps, fabs(e - A_local[i][j][k]));
    }
    
    return eps;
}

void verify()
{ 
    float s = 0.;
    float global_s = 0.;
    int i, j, k;

    // Только по своей части
    for(int l_i = 0; l_i < local_N; l_i++)
    {
        int global_i = istart + l_i;
        int arr_i = l_i + GHOST;

        for(j = 0; j <= N - 1; j++)
        for(k = 0; k <= N - 1; k++)
        {
            s = s + A_local[arr_i][j][k] * (global_i + 1) * (j + 1) * (k + 1) / (N * N * N);
        }
    }
    
    MPI_Reduce(&s, &global_s, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    
    if (rank == 0) {
        printf("  S = %f\n", global_s);
    }
}

// Для выделения непрерывного блока памяти под 3D массив
float ***allocate_3d(int n_x, int n_y, int n_z) {
    float *data = (float *)malloc(n_x * n_y * n_z * sizeof(float));
    float ***array = (float ***)malloc(n_x * sizeof(float **));
    for (int i = 0; i < n_x; i++) {
        array[i] = (float **)malloc(n_y * sizeof(float *));
        for (int j = 0; j < n_y; j++) {
            array[i][j] = &(data[(i * n_y + j) * n_z]);
        }
    }
    return array;
}

void free_3d(float ***arr, int n_x, int n_y) {
    free(arr[0][0]);
    for (int i = 0; i < n_x; i++) free(arr[i]);
    free(arr);
}
