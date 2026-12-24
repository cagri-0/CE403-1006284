#include "tile.h"
#include <mpi.h>
#include <string.h>
#include <sys/resource.h>
int main(int argc,char **argv){
    MPI_Init(&argc,&argv);
    int rank,P;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&P);
    if(argc!=5 && argc!=7){
        if(!rank)fprintf(stderr,"Usage: %s N M ID BLOCK_HEIGHT [THREADS TILE]\n",argv[0]);
        MPI_Finalize();return 2;
    }
    int N=number(argv[1],1),M=number(argv[2],1),k=number(argv[3],0),bh=number(argv[4],1);
    int hybrid=argc==7,threads=hybrid?number(argv[5],1):1,tile=hybrid?number(argv[6],1):1;
    int q=M/P,rem=M%P,w=q+(rank<rem),off=rank*q+(rank<rem?rank:rem);
    Params p=parameters(k);
    char *A=sequence(2u*p.seed,N,0),*B=sequence(2u*p.seed+1u,w,off);
    int *prev=checked_alloc((size_t)w+1,sizeof(int)),*cur=checked_alloc((size_t)w+1,sizeof(int));
    int cap=bh<N?bh:N;
    int *in=checked_alloc((size_t)cap+1,sizeof(int)),*out=checked_alloc((size_t)cap+1,sizeof(int));
    Result local=empty_result();omp_set_dynamic(0);
    MPI_Barrier(MPI_COMM_WORLD);double start=MPI_Wtime();
    for(int row=0;row<N;){
        int h=N-row<bh?N-row:bh;
        if(rank)MPI_Recv(in,h+1,MPI_INT,rank-1,17,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        else memset(in,0,((size_t)h+1)*sizeof(int));
        prev[0]=in[0];
        out[0]=w?prev[w]:in[0];
        if(hybrid && w){
            Result b=tile_wave(h,w,tile,threads,A+row,B,p,prev,in,row,off);
            merge(&local,b);
            memcpy(out+1,in+1,(size_t)h*sizeof(int));
        }else{
            for(int x=1;x<=h;x++){
                int i=row+x;cur[0]=in[x];
                for(int j=1;j<=w;j++){
                    int v=max4(0,prev[j-1]+(A[i]==B[j]?p.match:p.mismatch),
                               prev[j]+p.gap,cur[j-1]+p.gap);
                    cur[j]=v;add_cell(&local,v,i,off+j);
                }
                out[x]=cur[w];int *tmp=prev;prev=cur;cur=tmp;
            }
        }
        if(rank+1<P)MPI_Send(out,h+1,MPI_INT,rank+1,17,MPI_COMM_WORLD);
        row+=h;
    }
    int global_best;MPI_Allreduce(&local.score,&global_best,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    uint64_t key=UINT64_MAX,global_key;
    if(local.score==global_best)key=(uint64_t)(local.i-1)*(uint64_t)M+(uint64_t)(local.j-1);
    MPI_Reduce(&key,&global_key,1,MPI_UINT64_T,MPI_MIN,0,MPI_COMM_WORLD);
    uint32_t checksum=0;MPI_Reduce(&local.checksum,&checksum,1,MPI_UINT32_T,MPI_SUM,0,MPI_COMM_WORLD);
    double elapsed=MPI_Wtime()-start,total;
    MPI_Reduce(&elapsed,&total,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    if(getenv("CE403_MEM_REPORT")){
        struct rusage ru; getrusage(RUSAGE_SELF,&ru); long rss=ru.ru_maxrss,maxrss=0;
        MPI_Reduce(&rss,&maxrss,1,MPI_LONG,MPI_MAX,0,MPI_COMM_WORLD);
        if(!rank)fprintf(stderr,"peak_rank_rss_kib=%ld\n",maxrss);
    }
    if(!rank){
        Result result={global_best,(int)(global_key/M)+1,(int)(global_key%M)+1,checksum};
        print_result(result,total);
    }
    free(A);free(B);free(prev);free(cur);free(in);free(out);
    MPI_Finalize();return 0;
}

