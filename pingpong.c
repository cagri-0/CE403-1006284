#include "common.h"
#include <mpi.h>
int main(int argc,char **argv){
    MPI_Init(&argc,&argv);int rank,size;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    if(size!=2 || argc!=3){
        if(!rank)fprintf(stderr,"Usage: mpirun -np 2 %s BYTES ITERATIONS\n",argv[0]);
        MPI_Finalize();return 2;
    }
    int n=number(argv[1],1),iters=number(argv[2],1);
    unsigned char *buf=checked_alloc(n,1);
    for(int stage=0;stage<2;stage++){
        int reps=stage?iters:10;MPI_Barrier(MPI_COMM_WORLD);double start=MPI_Wtime();
        for(int i=0;i<reps;i++){
            if(!rank){MPI_Send(buf,n,MPI_BYTE,1,0,MPI_COMM_WORLD);MPI_Recv(buf,n,MPI_BYTE,1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);}
            else{MPI_Recv(buf,n,MPI_BYTE,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);MPI_Send(buf,n,MPI_BYTE,0,1,MPI_COMM_WORLD);}
        }
        if(stage&&!rank)printf("bytes=%d time=%.12f\n",n,(MPI_Wtime()-start)/(2.0*reps));
    }
    free(buf);MPI_Finalize();return 0;
}

