#include "common.h"
#include <omp.h>
int main(int argc,char **argv) {
    if(argc!=4){fprintf(stderr,"Usage: %s N M ID\n",argv[0]);return 2;}
    int N=number(argv[1],1),M=number(argv[2],1),k=number(argv[3],0);
    Params p=parameters(k);
    char *A=sequence(2u*p.seed,N,0),*B=sequence(2u*p.seed+1u,M,0);
    int *prev=checked_alloc((size_t)M+1,sizeof(int)),*cur=checked_alloc((size_t)M+1,sizeof(int));
    Result r=empty_result(); double t=omp_get_wtime();
    for(int i=1;i<=N;i++){
        cur[0]=0;
        for(int j=1;j<=M;j++){
            int v=max4(0,prev[j-1]+(A[i]==B[j]?p.match:p.mismatch),prev[j]+p.gap,cur[j-1]+p.gap);
            cur[j]=v;add_cell(&r,v,i,j);
        }
        int *tmp=prev;prev=cur;cur=tmp;
    }
    t=omp_get_wtime()-t; print_result(r,t);
    free(A);free(B);free(prev);free(cur);return 0;
}

