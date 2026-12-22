//Этот алгоритм представляет собой трехмерный итерационный метод релаксации для решения уравнения Пуассона.
//Четкое название:
//"Трехмерный решатель уравнения Пуассона методом гаусс-зейделевской релаксации с расширенным шаблоном"*/
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <omp.h>
#define  Max(a,b) ((a)>(b)?(a):(b))

#define  N   (2*2*2*2*2*2+2)

float A [N][N][N];

float relax();
void init();
void verify(); 

int main(int an, char **as)
{
	int it, itmax = 2000;
	float   maxeps = 0.1e-7;

	double start = omp_get_wtime();
	init();

	for(it=1; it<=itmax; it++)
	{
		if (relax() < maxeps) break;
	}

	verify();

	double end = omp_get_wtime();
	printf("  time = %lf\n", end - start);

	return 0;
}


void init()
{
    int i,j,k;
	for(i=0; i<=N-1; i++)
	for(j=0; j<=N-1; j++)
	for(k=0; k<=N-1; k++)
	{
		if(i==0 || i==N-1 || j==0 || j==N-1 || k==0 || k==N-1) A[i][j][k] = 0.;
		else A[i][j][k] = ( 1. + i + j + k ) ;
	}
} 

float relax()
{
    float eps = 0.;
    int i,j,k;
	for(i=1; i<=N-2; i++)
	for(j=1; j<=N-2; j++)
	for(k=4; k<=N-5; k++)
	{
		A[i][j][k] = (A[i][j][k-1]+A[i][j][k+1]+A[i][j][k-2]+A[i][j][k+2]+A[i][j][k-3]+A[i][j][k+3]+A[i][j][k-4]+A[i][j][k+4])/8.;
	}

	for(i=4; i<=N-5; i++)
	for(j=1; j<=N-2; j++)
	for(k=1; k<=N-2; k++)
	{
		A[i][j][k] = (A[i-1][j][k]+A[i+1][j][k]+A[i-2][j][k]+A[i+2][j][k]+A[i-3][j][k]+A[i+3][j][k]+A[i-4][j][k]+A[i+4][j][k])/8.;
	}

	for(i=1; i<=N-2; i++)
	for(j=4; j<=N-5; j++)
	for(k=1; k<=N-2; k++)
	{
		float e;
		e=A[i][j][k];
		A[i][j][k] =(A[i][j-1][k]+A[i][j+1][k]+A[i][j-2][k]+A[i][j+2][k]+A[i][j-3][k]+A[i][j+3][k]+A[i][j-4][k]+A[i][j+4][k])/8.;
		eps=Max(eps,fabs(e-A[i][j][k]));
	}
	return eps;
}

void verify()
{ 
	float s=0.;
    int i,j,k;
	for(i=0; i<=N-1; i++)
	for(j=0; j<=N-1; j++)
	for(k=0; k<=N-1; k++)
	{
		s=s+A[i][j][k]*(i+1)*(j+1)*(k+1)/(N*N*N);
	}
	printf("  S = %f\n",s);

}

