#!/usr/bin/env python3
"""Reproducible tests and measurements for CE403, personal ID 4."""
import argparse
import csv
import datetime as dt
import os
import pathlib
import re
import shlex
import shutil
import statistics
import subprocess
import sys

ROOT=pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
LOG=ROOT/'logs'
RAW=LOG/'raw'
RAW.mkdir(parents=True,exist_ok=True)
RX=re.compile(r'best=(-?\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([0-9.eE+-]+)')
PING=re.compile(r'bytes=(\d+) time=([0-9.eE+-]+)')
FIELDS=['phase','version','N','M','ID','threads','ranks','tile','block_height','bytes','run','best','i','j','checksum','seconds','peak_rss_kib','device_allocation_bytes','log']
parser=argparse.ArgumentParser()
parser.add_argument('--phase',choices=['cpu','mpi','cuda','extension','all'],default='all')
parser.add_argument('--test-only',action='store_true')
parser.add_argument('--N',type=int,default=int(os.getenv('N','20000')))
parser.add_argument('--M',type=int,default=int(os.getenv('M','20000')))
parser.add_argument('--runs',type=int,default=5)
parser.add_argument('--max-cores',type=int,default=0)
args=parser.parse_args()
if args.runs<5: parser.error('at least five repetitions are required')
if args.N<1 or args.M<1: parser.error('dimensions must be positive')
os.environ['OMP_DYNAMIC']='FALSE'
os.environ['CE403_MEM_REPORT']='1'
os.environ.setdefault('OMP_PROC_BIND','close')
os.environ.setdefault('OMP_PLACES','cores')
MPI=shlex.split(os.getenv('MPIEXEC','mpirun'))
MPI_FLAGS=shlex.split(os.getenv('MPI_FLAGS',''))
try:
    MPI_OPENMPI='Open MPI' in subprocess.check_output(MPI+['--version'],text=True,stderr=subprocess.STDOUT)
except (OSError,subprocess.SubprocessError): MPI_OPENMPI=False
if not MPI_OPENMPI:
    try: MPI_OPENMPI='Open MPI' in subprocess.check_output(['mpicc','--showme:version'],text=True,stderr=subprocess.STDOUT)
    except (OSError,subprocess.SubprocessError): pass
timestamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
session=RAW/timestamp
session.mkdir()
data=[]
seq_cache={}
def write_status(name,cmd):
    try:
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=20)
        return f"$ {shlex.join(cmd)}\n{proc.stdout}\n"
    except (OSError,subprocess.TimeoutExpired) as ex:
        return f"$ {shlex.join(cmd)}\nUnavailable: {ex}\n"
def hardware():
    commands=[['uname','-a'],['lscpu'],['free','-h'],['gcc','--version'],['mpicc','--version'],
              MPI+['--version'],['mpicc','--showme:version'],['dpkg-query','-W','openmpi-bin','libopenmpi-dev'],['nvcc','--version'],['nvidia-smi'],['nsys','--version'],['ncu','--version']]
    path=session/'hardware.txt'
    path.write_text('Measurement session: '+timestamp+'\n'+''.join(write_status('hardware',c) for c in commands)
                    +'\nBuild flags: -O3 -std=c11 -Wall -Wextra -fopenmp; CUDA -O3 -std=c++14\n',encoding='utf-8')
    shutil.copyfile(path,LOG/f'hardware_{args.phase}.txt')
def max_cores():
    if args.max_cores:return max(1,args.max_cores)
    try:
        lines=subprocess.check_output(['lscpu','-p=CORE,SOCKET'],text=True).splitlines()
        physical=len(set(x for x in lines if x and not x.startswith('#')))
        if physical:return min(physical,os.cpu_count() or physical)
    except (OSError,subprocess.SubprocessError):pass
    return os.cpu_count() or 1
def scale_values(limit):
    v=[];x=1
    while x<=limit:v.append(x);x*=2
    if v[-1]!=limit:v.append(limit)
    return v
cores=scale_values(max_cores())
def execute(phase,version,cmd,N=0,M=0,k=4,threads=1,ranks=1,tile=0,bh=0,nbytes=0,run=1,expected=None):
    label=f'{phase}_{version}_{N}x{M}_id{k}_t{threads}_p{ranks}_tile{tile}_bh{bh}_b{nbytes}_r{run}'
    path=session/(label+'.txt')
    mempath=session/(label+'.memory.txt')
    full=['/usr/bin/time','-v','-o',str(mempath)]+cmd if pathlib.Path('/usr/bin/time').is_file() else cmd
    proc=subprocess.run(full,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    path.write_text('$ '+shlex.join(cmd)+'\n'+proc.stdout+'\nSTDERR:\n'+proc.stderr,encoding='utf-8')
    if proc.returncode:raise RuntimeError(f'{label} failed (exit {proc.returncode}). See {path.relative_to(ROOT)}')
    memory=''
    if mempath.exists():
        m=re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',mempath.read_text(errors='replace'))
        if m: memory=int(m.group(1))
    if version=='pingpong':
        match=PING.fullmatch(proc.stdout.strip())
        if not match:raise RuntimeError(f'Invalid pingpong output: {proc.stdout!r}')
        values=['','','',''];sec=float(match.group(2))
    else:
        match=RX.fullmatch(proc.stdout.strip())
        if not match:raise RuntimeError(f'Invalid result: {proc.stdout!r}')
        values=list(map(int,match.groups()[:4]));sec=float(match.group(5))
        if expected is not None and tuple(values)!=expected:
            raise RuntimeError(f'{label} incorrect: got {values}, expected {expected}')
    rankmem=re.search(r'peak_rank_rss_kib=(\d+)',proc.stderr)
    if rankmem:memory=int(rankmem.group(1))
    if sec<=0 and phase not in ('test','reference'):raise RuntimeError('Timer returned zero')
    gpumem=re.search(r'device_allocation_bytes=(\d+)',proc.stderr)
    gpu_bytes=int(gpumem.group(1)) if gpumem else ''
    row=dict(zip(FIELDS,[phase,version,N,M,k,threads,ranks,tile,bh,nbytes,run,*values,sec,memory,gpu_bytes,str(path.relative_to(ROOT))]))
    data.append(row)
    print(f'{label}: {proc.stdout.strip()}',flush=True)
    return tuple(values),sec
def binary(name):return ['./bin/'+name]
def command(version,N,M,k,threads=1,ranks=1,tile=0,bh=0,nbytes=0):
    dims=list(map(str,[N,M,k]))
    if version=='sequential':return binary('sequential')+dims
    if version=='omp_diagonal':return binary('omp_diagonal')+dims+[str(threads)]
    if version=='omp_tiled':return binary('omp_tiled')+dims+list(map(str,[threads,tile]))
    if version=='mpi' or version=='hybrid':
        flags=list(MPI_FLAGS)
        if MPI_OPENMPI and not MPI_FLAGS:
            flags=['--map-by',f'slot:PE={threads}','--bind-to','core'] if version=='hybrid' and threads>1 else ['--bind-to','core']
        cmd=MPI+flags+['-np',str(ranks)]+binary('mpi_pipeline')+dims+[str(bh)]
        return cmd+list(map(str,[threads,tile])) if version=='hybrid' else cmd
    if version.startswith('cuda_'):return binary('cuda_sw')+dims+[version[5:],str(tile or 32)]
    if version=='pingpong':
        iters=max(12,min(2000,33554432//nbytes))
        return MPI+MPI_FLAGS+['-np','2']+binary('pingpong')+[str(nbytes),str(iters)]
    raise ValueError(version)
def result(version,phase,N,M,k,threads=1,ranks=1,tile=0,bh=0,nbytes=0,run=1,expected=None):
    return execute(phase,version,command(version,N,M,k,threads,ranks,tile,bh,nbytes),N,M,k,threads,ranks,tile,bh,nbytes,run,expected)
def reference(N,M,k):
    key=(N,M,k)
    if key not in seq_cache:
        seq_cache[key]=result('sequential','reference',N,M,k)[0]
    return seq_cache[key]
def tests(versions):
    public=[]
    with open(ROOT/'tests_expected.csv',newline='') as f:
        for row in csv.DictReader(f):
            public.append(tuple(int(row[x]) for x in ['N','M','ID','best','i','j','checksum']))
    extras=[(1,1,4),(1,17,4),(17,1,4),(23,31,4),(35,19,0),(67,53,4),(113,129,4)]
    for n,m,k in extras:public.append((n,m,k,*reference(n,m,k)))
    for version in versions:
        for n,m,k,b,i,j,s in public:
            ranks=min(4,cores[-1]) if version in ['mpi','hybrid'] else 1
            threads=min(4,cores[-1]) if version in ['omp_diagonal','omp_tiled','hybrid'] else 1
            if version=='hybrid':
                threads=2 if cores[-1]>=2 else 1
                ranks=max(1,min(4,cores[-1]//threads))
            tile=7 if n<200 else 32
            result(version,'test',n,m,k,threads,ranks,tile,17,expected=(b,i,j,s))
def repeat(version,phase,N,M,k=4,**kw):
    exp=None if version=='pingpong' else reference(N,M,k)
    times=[]
    for r in range(1,args.runs+1):
        _,sec=result(version,phase,N,M,k,run=r,expected=exp,**kw);times.append(sec)
    return statistics.median(times)
def cpu():
    tests(['sequential','omp_diagonal','omp_tiled'])
    if args.test_only:return
    N,M=args.N,args.M
    repeat('sequential','cpu_scale',N,M)
    chosen=min(cores[-1],8)
    measures={t:repeat('omp_tiled','omp_tiles',N,M,threads=chosen,tile=t) for t in [16,32,64,128,256]}
    best=min(measures,key=measures.get)
    for p in cores:
        repeat('omp_diagonal','cpu_scale',N,M,threads=p)
        repeat('omp_tiled','cpu_scale',N,M,threads=p,tile=best)
def mpi():
    tests(['mpi','hybrid'])
    if args.test_only:return
    N,M=args.N,args.M
    if cores[-1]<2:raise RuntimeError('MPI ping-pong requires two ranks')
    for n in [1,16,64,256,1024,4096,16384,65536,262144,1048576,4194304,16777216]:
        repeat('pingpong','pingpong',0,0,ranks=2,nbytes=n)
    P=min(cores[-1],4)
    choices={b:repeat('mpi','mpi_blocks',N,M,ranks=P,bh=b) for b in [16,64,256,512,1024,4096]}
    best=min(choices,key=choices.get)
    for p in cores:repeat('mpi','mpi_strong',N,M,ranks=p,bh=best)
    wm=max(1,M//cores[-1])
    for p in cores:repeat('mpi','mpi_weak',N,wm*p,ranks=p,bh=best)
    # Hybrid and pure MPI share total worker count; rank/thread split is explicit.
    total=cores[-1];th=2 if total%2==0 and total>1 else 1
    ranks=max(1,total//th)
    repeat('mpi','extension',N,M,ranks=total,bh=best)
    repeat('hybrid','extension',N,M,ranks=ranks,threads=th,tile=64,bh=best)
def extension():
    N,M=args.N,args.M
    total=cores[-1]
    repeat('mpi','extension_tune',N,M,ranks=total,bh=64)
    # The test machine has one socket: one rank with one worker per physical core.
    for tile in [32,64,128]:
        repeat('hybrid','extension_tune',N,M,ranks=1,threads=total,tile=tile,bh=N)
    # Diagnostic alternatives: fewer ranks with larger blocks expose more local tile parallelism.
    if total>=4 and total%2==0:
        for bh in [256,1024,4096]:
            repeat('hybrid','extension_tune',N,M,ranks=2,threads=total//2,tile=32,bh=bh)
    if total>=8 and total%4==0:
        for bh in [256,1024]:
            repeat('hybrid','extension_tune',N,M,ranks=4,threads=total//4,tile=32,bh=bh)
def cuda():
    tests(['cuda_naive','cuda_tiled','cuda_optimized'])
    if args.test_only:return
    N,M=args.N,args.M
    repeat('cuda_naive','cuda_scale',N,M)
    for version in ['cuda_tiled','cuda_optimized']:
        for tile in [8,16,32,64]:repeat(version,'cuda_scale',N,M,tile=tile)
    candidates=[x for x in data if x['phase']=='cuda_scale' and x['version']!='cuda_naive']
    grouped={}
    for x in candidates:grouped.setdefault((x['version'],x['tile']),[]).append(x['seconds'])
    v,t=min(grouped,key=lambda x:statistics.median(grouped[x]))
    # Profile the best measured GPU mode if profiler is installed. Save all output, including any permission errors.
    prof_cmd=command(v,N,M,4,tile=t)
    if shutil.which('nsys'):
        path=LOG/'nsys_profile.txt'
        target=str(LOG/'cuda_profile')
        proc=subprocess.run(['nsys','profile','--force-overwrite=true','-t','cuda','-o',target]+prof_cmd,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        path.write_text(proc.stdout,encoding='utf-8')
        if proc.returncode==0:
            actual=target+'.nsys-rep'
            stats=subprocess.run(['nsys','stats','--report','cuda_api_sum,cuda_gpu_kern_sum',actual],
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            (LOG/'nsys_stats.txt').write_text(stats.stdout,encoding='utf-8')
    if shutil.which('ncu'):
        cmd=['ncu','--set','basic','--launch-skip','2','--launch-count','3']+prof_cmd
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (LOG/'ncu_profile.txt').write_text(proc.stdout,encoding='utf-8')
def save():
    if not data:return
    # Separate session files preserve raw results and make a partial run auditable.
    path=LOG/f'measurements_{args.phase}_{timestamp}.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,FIELDS);writer.writeheader();writer.writerows(data)
    print('Saved',path.relative_to(ROOT),flush=True)
hardware()
try:
    if args.phase in ['cpu','all']:cpu()
    if args.phase in ['mpi','all']:mpi()
    if args.phase in ['cuda','all']:cuda()
    if args.phase=='extension':extension()
finally:
    save()
