#include "common.h"
#include <cuda_runtime.h>
#include <string.h>
#define BLOCK 256
#define CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(3);}}while(0)
struct GPUResult { Result result; int lock; };
__device__ void finish(Result local,GPUResult *global,Result *shared){
    int tid=threadIdx.x;shared[tid]=local;__syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2){
        if(tid<stride)merge(&shared[tid],shared[tid+stride]);
        __syncthreads();
    }
    if(tid==0){
        Result b=shared[0];
        atomicAdd(&global->result.checksum,b.checksum);
        if(b.score>=0 && b.score>=atomicAdd(&global->result.score,0)){
            while(atomicCAS(&global->lock,0,1)!=0){}
            Result prior={atomicAdd(&global->result.score,0),global->result.i,global->result.j,0};
            if(better(b.score,b.i,b.j,prior)){
                atomicExch(&global->result.score,b.score);
                global->result.i=b.i;
                global->result.j=b.j;
            }
            __threadfence();atomicExch(&global->lock,0);
        }
    }
}
__global__ void diagonal(int N,int M,int64_t d,int low,int high,int *cur,const int *prev,const int *prev2,
                         Params p,const char *A,const char *B,GPUResult *out){
    __shared__ Result red[BLOCK];
    Result local=empty_result();int i=low+(int)(blockIdx.x*blockDim.x+threadIdx.x);
    if(i<=high){
        int j=(int)(d-i);
        int a=(i==1||j==1)?0:prev2[i-1],b=i==1?0:prev[i-1],c=j==1?0:prev[i];
        int v=max4(0,a+(A[i]==B[j]?p.match:p.mismatch),b+p.gap,c+p.gap);
        cur[i]=v;add_cell(&local,v,i,j);
    }
    finish(local,out,red);
}
template<bool optimized>
__global__ void tiled(int N,int M,int T,int d,int low,int *top,int *left,int *corner,
                      Params p,const char *A,const char *B,GPUResult *out){
    extern __shared__ int scratch[];
    __shared__ Result red[BLOCK];
    const int r=low+(int)blockIdx.x,c=d-r,ri=r*T,cj=c*T;
    const int h=N-ri<T?N-ri:T,w=M-cj<T?M-cj:T,tid=(int)threadIdx.x,stride=T+1;
    Result local=empty_result();
    if(!optimized){
        int *a=scratch;
        if(tid==0)a[0]=corner[r];
        for(int j=tid+1;j<=w;j+=blockDim.x)a[j]=top[cj+j];
        for(int i=tid+1;i<=h;i+=blockDim.x)a[i*stride]=left[ri+i];
        __syncthreads();
        if(tid==0)corner[r]=a[w];
        for(int step=2;step<=h+w;step++){
            for(int i=tid+1;i<=h;i+=blockDim.x){
                int j=step-i;
                if(j>=1&&j<=w){
                    int x=max4(0,a[(i-1)*stride+j-1]+(A[ri+i]==B[cj+j]?p.match:p.mismatch),
                               a[(i-1)*stride+j]+p.gap,a[i*stride+j-1]+p.gap);
                    a[i*stride+j]=x;add_cell(&local,x,ri+i,cj+j);
                }
            }
            __syncthreads();
        }
        for(int j=tid+1;j<=w;j+=blockDim.x)top[cj+j]=a[h*stride+j];
        for(int i=tid+1;i<=h;i+=blockDim.x)left[ri+i]=a[i*stride+w];
    }else{
        int *rows=scratch,*upper=rows+3*stride,*west=upper+stride;
        if(tid==0){upper[0]=corner[r];west[0]=corner[r];}
        for(int j=tid+1;j<=w;j+=blockDim.x)upper[j]=top[cj+j];
        for(int i=tid+1;i<=h;i+=blockDim.x)west[i]=left[ri+i];
        __syncthreads();
        if(tid==0)corner[r]=upper[w];
        for(int step=2;step<=h+w;step++){
            int *cur=rows+(step%3)*stride,*prev=rows+((step+2)%3)*stride,*prev2=rows+((step+1)%3)*stride;
            for(int i=tid+1;i<=h;i+=blockDim.x){
                int j=step-i;
                if(j>=1&&j<=w){
                    int a=i==1?upper[j-1]:(j==1?west[i-1]:prev2[i-1]);
                    int b=i==1?upper[j]:prev[i-1];
                    int cval=j==1?west[i]:prev[i];
                    int x=max4(0,a+(A[ri+i]==B[cj+j]?p.match:p.mismatch),b+p.gap,cval+p.gap);
                    cur[i]=x;add_cell(&local,x,ri+i,cj+j);
                    if(i==h)top[cj+j]=x;
                    if(j==w)left[ri+i]=x;
                }
            }
            __syncthreads();
        }
    }
    finish(local,out,red);
}
int main(int argc,char **argv){
    if(argc!=6){fprintf(stderr,"Usage: %s N M ID naive|tiled|optimized TILE\n",argv[0]);return 2;}
    int N=number(argv[1],1),M=number(argv[2],1),k=number(argv[3],0),T=number(argv[5],1);
    bool naive=!strcmp(argv[4],"naive"),opt=!strcmp(argv[4],"optimized");
    if(!naive&&!opt&&strcmp(argv[4],"tiled"))return 2;
    if(!naive&&T>64){fprintf(stderr,"Supported tile size: 1..64\n");return 2;}
    Params p=parameters(k);char *A=sequence(2u*p.seed,N,0),*B=sequence(2u*p.seed+1u,M,0);
    char *da,*db;GPUResult *out;GPUResult init={empty_result(),0};
    CHECK(cudaMalloc(&da,(size_t)N+1));CHECK(cudaMalloc(&db,(size_t)M+1));
    CHECK(cudaMemcpy(da,A,(size_t)N+1,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,B,(size_t)M+1,cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&out,sizeof(init)));CHECK(cudaMemcpy(out,&init,sizeof(init),cudaMemcpyHostToDevice));
    int *di[3]={nullptr,nullptr,nullptr},*top=nullptr,*left=nullptr,*corner=nullptr;
    int nr=(N-1)/T+1,nc=(M-1)/T+1;
    if(naive){
        for(int i=0;i<3;i++)CHECK(cudaMalloc(&di[i],((size_t)N+1)*sizeof(int)));
    }else{
        CHECK(cudaMalloc(&top,((size_t)M+1)*sizeof(int)));CHECK(cudaMemset(top,0,((size_t)M+1)*sizeof(int)));
        CHECK(cudaMalloc(&left,((size_t)N+1)*sizeof(int)));CHECK(cudaMemset(left,0,((size_t)N+1)*sizeof(int)));
        CHECK(cudaMalloc(&corner,(size_t)nr*sizeof(int)));CHECK(cudaMemset(corner,0,(size_t)nr*sizeof(int)));
    }
    if(getenv("CE403_MEM_REPORT")){ size_t bytes=(size_t)N+1+(size_t)M+1+sizeof(init); bytes+=naive?3*((size_t)N+1)*sizeof(int):((size_t)M+1+(size_t)N+1+(size_t)nr)*sizeof(int); fprintf(stderr,"device_allocation_bytes=%zu\n",bytes); }
    cudaEvent_t start,end;CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));
    CHECK(cudaEventRecord(start));
    if(naive){
        for(int64_t d=2;d<=(int64_t)N+M;d++){
            int low=(int)(d-M>1?d-M:1),high=(int)(d-1<N?d-1:N);
            int blocks=(high-low)/BLOCK+1;
            diagonal<<<blocks,BLOCK>>>(N,M,d,low,high,di[d%3],di[(d+2)%3],di[(d+1)%3],p,da,db,out);
        }
    }else{
        int threads=32;while(threads<T)threads*=2;
        size_t bytes=opt?(size_t)5*(T+1)*sizeof(int):(size_t)(T+1)*(T+1)*sizeof(int);
        for(int64_t d=0;d<(int64_t)nr+nc-1;d++){
            int low=(int)(d-nc+1>0?d-nc+1:0),high=(int)(d<nr?d:nr-1);
            if(opt)tiled<true><<<high-low+1,threads,bytes>>>(N,M,T,(int)d,low,top,left,corner,p,da,db,out);
            else tiled<false><<<high-low+1,threads,bytes>>>(N,M,T,(int)d,low,top,left,corner,p,da,db,out);
        }
    }
    CHECK(cudaGetLastError());CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
    float ms;CHECK(cudaEventElapsedTime(&ms,start,end));
    CHECK(cudaMemcpy(&init,out,sizeof(init),cudaMemcpyDeviceToHost));print_result(init.result,ms/1000.0);
    CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(end));
    for(int i=0;i<3;i++)if(di[i])CHECK(cudaFree(di[i]));
    if(top)CHECK(cudaFree(top));if(left)CHECK(cudaFree(left));if(corner)CHECK(cudaFree(corner));
    CHECK(cudaFree(da));CHECK(cudaFree(db));CHECK(cudaFree(out));free(A);free(B);return 0;
}

