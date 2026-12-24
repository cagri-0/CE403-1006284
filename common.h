#ifndef SW_COMMON_H
#define SW_COMMON_H
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
typedef struct { int match, mismatch, gap; uint32_t seed; } Params;
typedef struct { int score, i, j; uint32_t checksum; } Result;
static inline HD uint32_t fmix32(uint32_t x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
static inline HD char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}
static inline Params parameters(int k) {
    const int m[]={2,3,2,3,2,3,2,3}, mm[]={-3,-3,-2,-4,-4,-3,-3,-4},
              g[]={-4,-5,-4,-5,-3,-6,-5,-6};
    Params p={m[k%8],mm[k%8],g[k%8],1000u*(uint32_t)k+17u}; return p;
}
static inline HD int max4(int a,int b,int c,int d) {
    int x=a>b?a:b, y=c>d?c:d; return x>y?x:y;
}
static inline HD Result empty_result(void) {
    Result r={-1,INT_MAX,INT_MAX,0}; return r;
}
static inline HD int better(int s,int i,int j,Result r) {
    return s>r.score || (s==r.score && (i<r.i || (i==r.i && j<r.j)));
}
static inline HD void add_cell(Result *r,int s,int i,int j) {
    r->checksum+=(uint32_t)s;
    if(better(s,i,j,*r)){r->score=s;r->i=i;r->j=j;}
}
static inline HD void merge(Result *r,Result other) {
    r->checksum+=other.checksum;
    if(better(other.score,other.i,other.j,*r)){r->score=other.score;r->i=other.i;r->j=other.j;}
}
static inline int number(const char *s,int min) {
    char *end; long n=strtol(s,&end,10);
    if(!*s || *end || n<min || n>INT_MAX){fprintf(stderr,"Invalid integer: %s\n",s);exit(2);}
    return (int)n;
}
static inline void *checked_alloc(size_t n,size_t size) {
    void *p=calloc(n,size); if(!p){fprintf(stderr,"Allocation failed\n");exit(3);}return p;
}
static inline char *sequence(uint32_t sid,int count,int offset) {
    char *a=(char*)checked_alloc((size_t)count+1,1);
    for(int i=1;i<=count;i++)a[i]=seq_char(sid,(uint32_t)(offset+i));
    return a;
}
static inline void print_result(Result r,double seconds) {
    printf("best=%d i=%d j=%d checksum=%" PRIu32 " time=%.9f\n",r.score,r.i,r.j,r.checksum,seconds);
}
#endif

