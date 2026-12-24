#include "common.h"
#include <omp.h>
int main(int argc,char **argv){
    if(argc!=5){fprintf(stderr,"Usage: %s N M ID THREADS\n",argv[0]);return 2;}
    int N=number(argv[1],1),M=number(argv[2],1),k=number(argv[3],0),threads=number(argv[4],1);
    Params p=parameters(k); char *A=sequence(2u*p.seed,N,0),*B=sequence(2u*p.seed+1u,M,0);
    int *diag[3];for(int a=0;a<3;a++)diag[a]=checked_alloc((size_t)N+1,sizeof(int));
    Result r=empty_result();omp_set_dynamic(0);double t=omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        Result local=empty_result();
        for(int64_t d=2;d<=(int64_t)N+M;d++){
            int low=(int)(d-M>1?d-M:1),high=(int)(d-1<N?d-1:N);
            int *cur=diag[d%3],*prev=diag[(d+2)%3],*prev2=diag[(d+1)%3];
            #pragma omp for schedule(static)
            for(int i=low;i<=high;i++){
                int j=(int)(d-i);
                int a=(i==1||j==1)?0:prev2[i-1];
                int b=i==1?0:prev[i-1];
                int c=j==1?0:prev[i];
                int v=max4(0,a+(A[i]==B[j]?p.match:p.mismatch),b+p.gap,c+p.gap);
                cur[i]=v;add_cell(&local,v,i,j);
            }
        }
        #pragma omp critical
        merge(&r,local);
    }
    t=omp_get_wtime()-t;print_result(r,t);
    for(int a=0;a<3;a++)free(diag[a]);
    free(A);free(B);return 0;
}

