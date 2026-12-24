#ifndef TILE_H
#define TILE_H
#include "common.h"
#include <omp.h>
/* top[1..M] and left[1..N] are updated in place.
   left[0] is the initial corner. Global row/column offsets preserve ties. */
static Result tile_wave(int N,int M,int tile,int threads,const char *A,const char *B,
                        Params p,int *top,int *left,int roff,int coff){
    int nr=(N-1)/tile+1,nc=(M-1)/tile+1;
    int *corners=checked_alloc(nr,sizeof(int));
    for(int r=0;r<nr;r++)corners[r]=left[r*tile];
    Result result=empty_result();
    #pragma omp parallel num_threads(threads)
    {
        int *v0=checked_alloc((size_t)tile+1,sizeof(int)),*v1=checked_alloc((size_t)tile+1,sizeof(int));
        Result local=empty_result();
        for(int64_t d=0;d<(int64_t)nr+nc-1;d++){
            int lo=(int)(d-nc+1>0?d-nc+1:0),hi=(int)(d<nr?d:nr-1);
            #pragma omp for schedule(static)
            for(int r=lo;r<=hi;r++){
                int c=(int)d-r,ri=r*tile,cj=c*tile;
                int h=N-ri<tile?N-ri:tile,w=M-cj<tile?M-cj:tile;
                int *prev=v0,*cur=v1;
                prev[0]=corners[r];
                for(int j=1;j<=w;j++)prev[j]=top[cj+j];
                corners[r]=prev[w];
                for(int i=1;i<=h;i++){
                    cur[0]=left[ri+i];
                    for(int j=1;j<=w;j++){
                        int x=max4(0,prev[j-1]+(A[ri+i]==B[cj+j]?p.match:p.mismatch),
                                   prev[j]+p.gap,cur[j-1]+p.gap);
                        cur[j]=x;add_cell(&local,x,roff+ri+i,coff+cj+j);
                    }
                    left[ri+i]=cur[w];int *tmp=prev;prev=cur;cur=tmp;
                }
                for(int j=1;j<=w;j++)top[cj+j]=prev[j];
            }
        }
        #pragma omp critical
        merge(&result,local);
        free(v0);free(v1);
    }
    free(corners);return result;
}
#endif

