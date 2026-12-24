#include "tile.h"
int main(int argc,char **argv){
    if(argc!=6){fprintf(stderr,"Usage: %s N M ID THREADS TILE\n",argv[0]);return 2;}
    int N=number(argv[1],1),M=number(argv[2],1),k=number(argv[3],0);
    int threads=number(argv[4],1),tile=number(argv[5],1);
    Params p=parameters(k);char *A=sequence(2u*p.seed,N,0),*B=sequence(2u*p.seed+1u,M,0);
    int *top=checked_alloc((size_t)M+1,sizeof(int)),*left=checked_alloc((size_t)N+1,sizeof(int));
    omp_set_dynamic(0);double t=omp_get_wtime();
    Result r=tile_wave(N,M,tile,threads,A,B,p,top,left,0,0);
    t=omp_get_wtime()-t;print_result(r,t);
    free(A);free(B);free(top);free(left);return 0;
}

