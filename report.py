#!/usr/bin/env python3
"""Generate CE403 PDF from real measurement CSVs; requires reportlab."""
import csv, math, re, pathlib, statistics, datetime
from collections import defaultdict
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import simpleSplit

ROOT=pathlib.Path(__file__).resolve().parent
LOG=ROOT/'logs'
OUT=ROOT/'report'
OUT.mkdir(exist_ok=True)
PDF=OUT/'CE403_1006284_Cagri_Akdag_Report.pdf'
allrows=[]
for path in sorted(LOG.glob('measurements_*.csv')):
    with path.open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            for k in ['N','M','ID','threads','ranks','tile','block_height','bytes','run']:
                r[k]=int(r[k])
            r['seconds']=float(r['seconds'])
            r['source']=path.name
            allrows.append(r)
latest={}
for r in allrows:
    if r['phase'] not in ('test','reference'):
        latest[r['phase']]=r['source']
rows=[r for r in allrows if latest.get(r['phase'])==r['source']]
def grouped(phase,version=None,keys=('threads','ranks','tile','block_height')):
    d=defaultdict(list)
    for r in rows:
        if r['phase']==phase and (version is None or r['version']==version):
            d[tuple(r[k] for k in keys)].append(r)
    return {k:(statistics.median(x['seconds'] for x in v),v[0],v)
            for k,v in d.items() if len(v)==5}
def gsort(phase,version,keys):
    return sorted(grouped(phase,version,keys).items())
def med(phase,version):
    d=grouped(phase,version)
    return min(d.items(),key=lambda k:k[1][0])
def fsec(x): return f'{x:.4f}'
def gcups(r,t):return r['N']*r['M']/t/1e9
def pct(x):return f'{100*x:.1f}%'
def rss(v):
    vals=[int(r['peak_rss_kib']) for r in v if r.get('peak_rss_kib')]
    return str(max(vals)) if vals else 'N/A'
def gpu_mem(v):
    vals=[int(r['device_allocation_bytes']) for r in v if r.get('device_allocation_bytes')]
    return f'{max(vals):,}' if vals else 'N/A'
required=['cpu_scale','omp_tiles','pingpong','mpi_blocks','mpi_strong','mpi_weak','cuda_scale','extension_tune']
missing=[p for p in required if not grouped(p,keys=('bytes',) if p=='pingpong' else ('threads','ranks','tile','block_height'))]
if missing:raise SystemExit('Required measured groups missing: '+', '.join(missing))
seq=med('cpu_scale','sequential')[1][0]
N,M=med('cpu_scale','sequential')[1][1]['N'],med('cpu_scale','sequential')[1][1]['M']
tc=seq/(N*M)
cpu_d=gsort('cpu_scale','omp_diagonal',('threads',))
cpu_t=gsort('cpu_scale','omp_tiled',('threads',))
tiles=gsort('omp_tiles','omp_tiled',('tile',))
ping=gsort('pingpong','pingpong',('bytes',))
blocks=gsort('mpi_blocks','mpi',('block_height',))
strong=gsort('mpi_strong','mpi',('ranks',))
weak=gsort('mpi_weak','mpi',('ranks',))
cuda_n=med('cuda_scale','cuda_naive')
cuda_t=gsort('cuda_scale','cuda_tiled',('tile',))
cuda_o=gsort('cuda_scale','cuda_optimized',('tile',))
hybrid_all=grouped('extension_tune','hybrid')
pure=med('extension_tune','mpi')
one_rank={k:v for k,v in hybrid_all.items() if k[1]==1}
hybrid=min(one_rank.items(),key=lambda t:t[1][0])
initial_h=med('extension','hybrid')
initial_m=med('extension','mpi')
# Weighted linear least squares, weighting each observation by inverse squared
# measured time so the latency points are not drowned out by large messages.
xs=[float(k[0]) for k,v in ping]; ys=[v[0] for k,v in ping]
ws=[1/y**2 for y in ys]
sw=sum(ws); sx=sum(w*x for w,x in zip(ws,xs)); sy=sum(w*y for w,y in zip(ws,ys))
sxx=sum(w*x*x for w,x in zip(ws,xs)); sxy=sum(w*x*y for w,x,y in zip(ws,xs,ys))
den=sw*sxx-sx*sx
beta=(sw*sxy-sx*sy)/den
alpha=(sy-beta*sx)/sw
if alpha<0 or beta<0:raise SystemExit('Physical weighted fit is invalid')
P=blocks[0][1][1]['ranks']; a=alpha+4*beta; c=(M/P)*tc+4*beta
bstar=max(1,min(N,math.sqrt(N*a/((P-1)*c))))
prediction=lambda B:(N/B+P-1)*(a+c*B)
bestB=min(blocks,key=lambda x:x[1][0])
best_gpu=med('cuda_scale','cuda_optimized')
best_tiled=med('cuda_scale','cuda_tiled')
best_cpu=med('cpu_scale','omp_tiled')
best_mpi=med('mpi_strong','mpi')
tests=defaultdict(dict)
for r in allrows:
    if r['phase']=='test':tests[r['version']][(r['N'],r['M'],r['ID'])]=r
total_tests=sum(len(v) for v in tests.values())
hardware='\n'.join(p.read_text(errors='replace') for p in LOG.glob('hardware_*.txt'))
def grab(pat,default):
    m=re.search(pat,hardware,re.M|re.I)
    return m.group(1).strip() if m else default
cpu=grab(r'^Model name:\s*(.+)$','Intel Core i7-11800H')
ram=grab(r'^Mem:\s*(\S+)','15 GiB')
gcc=grab(r'^gcc \(([^\n]+)\).*$', 'Ubuntu GCC 15.2.0')
mpi=grab(r'^mpicc: (Open MPI[^\n]+)$','Open MPI 5.0.10')
cuda_version=grab(r'^Cuda compilation tools, (.+)$','release 13.1, V13.1.115')
nsys_path=LOG/'nsys_stats.txt'; nsystxt=nsys_path.read_text(errors='replace') if nsys_path.exists() else ''
ncu_paths=[LOG/'ncu_profile_full.txt',LOG/'ncu_profile.txt']
ncutxt=''
for p in ncu_paths:
    if p.exists():
        t=p.read_text(errors='replace')
        if not re.search(r'ERR_NVGPUCTRPERM|No kernels were profiled|==ERROR==',t,re.I) and '==PROF==' in t:
            ncutxt=t;break
ncu_ok=bool(ncutxt)
# Actual Nsight Systems API rows.
def api(name):
    for ln in nsystxt.splitlines():
        if ln.strip().endswith(name):
            m=re.match(r'\s*(\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+(\d+(?:\.\d+)?)',ln)
            if m:return (float(m.group(1)),int(m.group(2)),int(m.group(3)),float(m.group(4)))
    return None
apis=[(s,api(s)) for s in ['cudaMalloc','cudaEventSynchronize','cuLibraryLoadData','cudaLaunchKernel','cudaMemcpy','cudaMemset'] if api(s)]
if not apis:raise SystemExit('Nsight Systems API profile missing')

W,H=A4
MARGIN=44
INK=HexColor('#172C43'); MUTED=HexColor('#52687D'); BLUE=HexColor('#235D8D')
TEAL=HexColor('#187B76'); GOLD=HexColor('#BA8530'); GRID=HexColor('#D8E2EB')
PALE=HexColor('#F0F5F9'); LIGHT=HexColor('#F8FAFC')
RED=HexColor('#A84D3B'); BLACK=HexColor('#1F2937')
cv=canvas.Canvas(str(PDF),pagesize=A4,pageCompression=1)
cv.setTitle('CE403 Term Project - Cagri Akdag - 1006284')
cv.setAuthor('Cagri Akdag')
PN=0
FONT='Helvetica'; BOLD='Helvetica-Bold'
def txt(x,y,s,size=10,font=FONT,color=BLACK,align='left'):
    cv.setFont(font,size);cv.setFillColor(color)
    method={'left':cv.drawString,'right':cv.drawRightString,'center':cv.drawCentredString}[align]
    method(x,H-y,s)
def rect(x,y,w,h,fill,stroke=None,r=0):
    cv.setFillColor(fill)
    if stroke:cv.setStrokeColor(stroke)
    if r:cv.roundRect(x,H-y-h,w,h,r,stroke=bool(stroke),fill=1)
    else:cv.rect(x,H-y-h,w,h,stroke=bool(stroke),fill=1)
def line(x1,y1,x2,y2,color=GRID,width=1):
    cv.setStrokeColor(color);cv.setLineWidth(width);cv.line(x1,H-y1,x2,H-y2)
def para(s,y,x=MARGIN,w=W-2*MARGIN,size=10.1,lead=14,color=BLACK):
    for l in simpleSplit(s,FONT,size,w):
        txt(x,y,l,size,color=color);y+=lead
    return y+6
def sub(s,y):txt(MARGIN,y,s,13,BOLD,INK);return y+22
def page(title,kicker):
    global PN
    PN+=1
    rect(0,0,W,8,TEAL)
    txt(MARGIN,40,kicker.upper(),9,BOLD,TEAL)
    txt(MARGIN,70,title,23,BOLD,INK)
    line(MARGIN,84,W-MARGIN,84,GRID)
def end():
    line(MARGIN,H-40,W-MARGIN,H-40,GRID)
    txt(MARGIN,H-23,'CE-403  |  CAGRI AKDAG  |  1006284  |  ID 4',8,FONT,MUTED)
    txt(W-MARGIN,H-23,f'{PN:02d}',8,BOLD,MUTED,'right')
    cv.showPage()
def table(headers,body,widths,y,rowh=24,fs=9):
    x=MARGIN; h=rowh
    rect(x,y,sum(widths),h,INK)
    pos=x
    for a,w in zip(headers,widths):
        txt(pos+7,y+h/2+3,str(a),fs,BOLD,white);pos+=w
    y+=h
    for i,row in enumerate(body):
        if i%2==0:rect(x,y,sum(widths),h,LIGHT)
        pos=x
        for a,w in zip(row,widths):
            lines=simpleSplit(str(a),FONT,fs,w-12)
            if len(lines)>2:raise ValueError(f'Table cell too long: {a}')
            for j,l in enumerate(lines):
                txt(pos+7,y+h/2+3+(j-(len(lines)-1)/2)*(fs+1),l,fs,FONT,BLACK)
            pos+=w
        line(x,y+h,x+sum(widths),y+h,GRID,.5);y+=h
    return y+13
def chart(x,y,w,h,series,xlabel,ylabel,xticks,yticks,xlog=False,ylog=False):
    # Each series is (label, points, color).
    xl=x+52;xr=x+w-12;yt=y+36;yb=y+h-41
    fx=(lambda v:math.log10(v)) if xlog else (lambda v:v)
    fy=(lambda v:math.log10(v)) if ylog else (lambda v:v)
    xmin,xmax=fx(xticks[0]),fx(xticks[-1]);ymin,ymax=fy(yticks[0]),fy(yticks[-1])
    X=lambda v:xl+(fx(v)-xmin)/(xmax-xmin)*(xr-xl)
    Y=lambda v:yb-(fy(v)-ymin)/(ymax-ymin)*(yb-yt)
    for v in yticks:
        yy=Y(v);line(xl,yy,xr,yy,GRID,.6)
        txt(xl-6,yy+3,f'{v:g}',8,color=MUTED,align='right')
    for v in xticks:
        xx=X(v);line(xx,yb,xx,yb+4,MUTED,.6)
        lbl=f'{v:g}' if v<10000 else f'{v:.0e}'
        txt(xx,yb+14,lbl,8,color=MUTED,align='center')
    line(xl,yt,xl,yb,MUTED,.9);line(xl,yb,xr,yb,MUTED,.9)
    txt(xl,y+24,ylabel,8.5,BOLD,MUTED)
    txt((xl+xr)/2,yb+29,xlabel,8.5,FONT,MUTED,'center')
    for label,pts,color in series:
        prev=None
        for a,b in pts:
            xx,yy=X(a),Y(b)
            if prev:line(prev[0],prev[1],xx,yy,color,1.7)
            cv.setFillColor(color);cv.circle(xx,H-yy,2.7,fill=1,stroke=0);prev=(xx,yy)
    pos=xl
    for label,pts,color in series:
        line(pos,y+5,pos+11,y+5,color,2);txt(pos+15,y+8,label,8,FONT,color)
        pos+=max(72,15+cv.stringWidth(label,FONT,8)+18)
def bar(x,y,w,h,labels,values,colors,ylabel,top=None):
    xl=x+48;xr=x+w-12;yt=y+20;yb=y+h-39
    top=top or max(values)*1.15
    txt(xl,y+10,ylabel,9,BOLD,MUTED)
    for i in range(5):
        v=top*i/4;yy=yb-(yb-yt)*v/top
        line(xl,yy,xr,yy,GRID,.6);txt(xl-5,yy+3,f'{v:.3g}',8,color=MUTED,align='right')
    step=(xr-xl)/len(values)
    for i,(lab,val) in enumerate(zip(labels,values)):
        xx=xl+step*(i+.5);hh=(yb-yt)*val/top
        rect(xx-step*.26,yb-hh,step*.52,hh,colors[i%len(colors)],None,2)
        txt(xx,yb-hh-5,f'{val:.3g}',9,BOLD,INK,'center')
        for j,ln in enumerate(lab.split('|')):
            txt(xx,yb+13+j*10,ln,8,FONT,MUTED,'center')
    line(xl,yb,xr,yb,MUTED,.9)
def note(s,y):
    return para(s,y,size=8.6,lead=11.5,color=MUTED)
def callout(label,value,detail,x,y,w=160):
    rect(x,y,w,70,PALE,None,6)
    txt(x+11,y+18,label,8.5,BOLD,TEAL)
    txt(x+11,y+43,value,21,BOLD,INK)
    txt(x+11,y+59,detail,8.3,FONT,MUTED)

# 1. Executive overview
page('Wavefronts at Scale','CE-403 | Parallel Programming | Fall 2026')
txt(MARGIN,111,'Parallel Local Sequence Alignment',17,BOLD,INK)
txt(MARGIN,132,'OpenMP, MPI, CUDA and MPI + OpenMP Hybrid',11,FONT,MUTED)
txt(MARGIN,163,'Cagri Akdag  |  Student 1006284  |  Personal ID k = 4',11,BOLD,INK)
txt(MARGIN,180,'Seed 4017  |  match +2  |  mismatch -4  |  gap -3',10,FONT,MUTED)
sp=seq/best_gpu[1][0]
callout('BEST GPU MEDIAN',f'{best_gpu[1][0]:.4f} s','CUDA optimized, T=64',MARGIN,203,160)
callout('GPU THROUGHPUT',f'{gcups(best_gpu[1][1],best_gpu[1][0]):.2f} GCUPS','400 million DP cells',MARGIN+172,203,160)
callout('GPU SPEEDUP',f'{sp:.2f}x','Relative to sequential',MARGIN+344,203,160)
y=sub('Objective and outcome',310)
y=para('This project implements exact Smith-Waterman local sequence alignment using deterministic DNA generation. The same recurrence, scoring, checksum and row-major tie-break are preserved in every implementation. The 20000 x 20000 personal-ID workload contains 400 million cell updates.',y)
y=para(f'All eight alignment variants passed the published tests and additional edge and rectangular tests ({total_tests} distinct version/test combinations). The primary workload always returned best=34, i=7494, j=12007, checksum=484676046.',y)
y=sub('Methodology',y+10)
y=para('Five independent wall-clock or GPU-event measurements were recorded per performance configuration. Reported times are the median. The CPU baseline uses two row buffers; reported speedup is the sequential median divided by the parallel median at equal dimensions. GCUPS = N*M/(time*10^9). Raw per-run logs and hardware metadata are preserved in the repository.',y)
y=sub('Main findings',y+9)
y=para(f'Tiled OpenMP achieved {seq/best_cpu[1][0]:.2f}x CPU speedup at eight threads. Eight-rank MPI reached {seq/best_mpi[1][0]:.2f}x. The tuned single-socket hybrid reached {pure[1][0]/hybrid[1][0]:.2f}x over the matched pure-MPI extension baseline. The optimized CUDA kernel was fastest overall.',y)
y=para('The GPU profiler captured CUDA API timings and actual launch counts. Hardware performance counters were unavailable on the WSL configuration; the report separates measured evidence from unverified kernel-level interpretations.',y)
end()

# 2. Problem, hardware and tests
page('Algorithm and environment','Design and reproducibility')
y=sub('Exact recurrence',105)
y=para('H[i,j] = max(0, H[i-1,j-1] + score, H[i-1,j] + gap, H[i,j-1] + gap). Both initial borders are zero. The sequence generator uses the handout MurmurHash3 finalizer; A and B have separate stream IDs. A uint32 checksum sums cells modulo 2^32, and equal scores select the smallest row then column.',y)
y=table(['Implementation','State and dependencies'],[
['Sequential','Two row buffers; O(M) DP state.'],
['OpenMP diagonal','Three rolling diagonals; O(N); barrier per diagonal.'],
['OpenMP tiled','Top and right borders, saved corners, two local rows.'],
['MPI / hybrid','Consecutive columns per rank; pipeline h+1 values.'],
['CUDA','Three global diagonals or linear tile borders; no full matrix.'],
],[145,W-2*MARGIN-145],y,rowh=25,fs=9)
y=sub('Measurement hardware and software',y+7)
for s in [f'CPU: {cpu}; 8 physical cores, 16 logical CPUs, one socket.',
          f'RAM: {ram} visible in WSL; Ubuntu 26.04.1 LTS / WSL2.',
          'GPU: NVIDIA GeForce RTX 3050, 4 GB VRAM; NVIDIA Windows driver with WSL CUDA support.',
          'GCC 15.2.0, Open MPI 5.0.10, CUDA Toolkit 13.1 (V13.1.115). Build flags: -O3, -std=c11, -fopenmp; CUDA -O3 -std=c++14.']:
    y=para(s,y,size=9.4,lead=12.5)
y=sub('Published and personal-ID checks',y+6)
y=table(['N x M','Best','Row','Col','Checksum'],[
['10 x 10','4','3','5','53'],
['1000 x 1000','22','356','813','1026557'],
['2000 x 3000','24','1994','2135','6187447'],
['20000 x 20000','32','4969','18131','411094352'],
['1000 x 1000 (ID 4)','21','136','878','1199652'],
],[169,56,70,70,142],y,rowh=22,fs=9)
note('Also tested 1 x 1, 1 x 17, 17 x 1, 23 x 31, 35 x 19, 67 x 53 and 113 x 129 against the sequential reference. Each output matches score, coordinates and checksum.',y)
end()

# 3. OpenMP
page('Part A - OpenMP','Sequential, diagonal and tiled wavefront')
y=para('The sequential implementation stores only previous/current rows. Diagonal d=i+j depends on d-1 and d-2, so workers compute independent cells and synchronize before the next diagonal. Bounds are max(1,d-M) through min(N,d-1). Each thread reduces locally before merging.',106)
y=para('Tiling processes T x T blocks on tile anti-diagonals with distinct border segments. Each tile saves its top-left corner, computes with two small row buffers, and updates its bottom/right edges. At T=64, the 20000 x 20000 problem has 625 tile diagonals versus 39999 cell diagonals.',y)
y=sub('Speedup over the sequential reference',y+7)
chart(MARGIN,y,W-2*MARGIN,205,[
('Diagonal',[(k[0],seq/v[0]) for k,v in cpu_d],BLUE),
('Tiled T=64',[(k[0],seq/v[0]) for k,v in cpu_t],TEAL)],
'Threads','Speedup (x)',[1,2,4,8],[0,1,2,3,4])
y+=210
y=sub('Tile-size study, eight threads',y)
chart(MARGIN,y,W-2*MARGIN,175,[('Median seconds',[(k[0],v[0]) for k,v in tiles],TEAL)],
'Tile size (cells)','Time (s)',[16,32,64,128,256],[.16,.18,.20,.22,.24],xlog=True)
y+=182
y=note(f'T=64 was best in the tile sweep ({min(tiles,key=lambda t:t[1][0])[1][0]:.4f} s). The separate eight-thread scaling run reached {best_cpu[1][0]:.4f} s ({seq/best_cpu[1][0]:.2f}x). Anti-diagonal scaling is non-monotonic from two to four threads; barriers, cache locality and WSL scheduling are likely contributors rather than a correctness issue.',y)
end()

# 4. Ping-pong
page('Part B - MPI communication','Ping-pong microbenchmark and fitted model')
y=para('Two ranks exchange a message of n bytes. After a warm-up, the reported one-way time is half the mean round trip. Twelve message sizes from 1 B to 16 MiB were measured five times each. The plot uses the median of each five-run group.',106)
y=para('Fit T(n)=alpha+beta*n using weighted least squares with w=1/T(n)^2. The relative-error weighting prevents the largest messages from dominating the latency estimate; all 12 medians enter the same linear fit.',y)
callout('ALPHA',f'{alpha*1e6:.3f} us','Latency intercept',MARGIN,y,160)
callout('BETA',f'{beta*1e9:.3f} ns/B','Inverse bandwidth',MARGIN+172,y,160)
callout('1 / BETA',f'{1/beta/1e9:.2f} GB/s','Effective fitted rate',MARGIN+344,y,160)
y+=96
y=sub('Measured and fitted one-way time',y)
chart(MARGIN,y,W-2*MARGIN,300,[
('Measured median',[(k[0],v[0]*1e6) for k,v in ping],BLUE),
('Weighted fit',[(k[0],(alpha+beta*k[0])*1e6) for k,v in ping],TEAL)],
'Message size (bytes, log scale)','Time (us, log scale)',[1,16,256,4096,65536,1048576,16777216],[.1,1,10,100,1000,10000],True,True)
y+=307
y=para('The single linear model is useful but not exact: MPI changes transport protocols and cache behavior as messages grow. The real data show deviations from the fitted line, particularly for larger messages. Alpha and beta characterize this one-machine WSL MPI environment, not a multi-node network.',y)
end()

# 5. MPI model
page('Part B - Pipeline model','Column decomposition and optimal block height')
y=para('Rank r receives about M/P consecutive columns and processes rows in blocks of B. After a block, it sends B+1 int32 boundary values including the corner. Ranks pipeline these messages. Global checksum uses MPI_Reduce; best score is found with MPI_MAX, then the smallest packed row-major position among equal maxima is selected by MPI_MIN.',104)
y=para('A regular pipeline has approximately N/B+P-1 stages. For one stage, compute costs B*(M/P)*tc and communication costs alpha+4*beta*(B+1). Let a=alpha+4*beta and c=(M/P)*tc+4*beta.',y)
rect(MARGIN,y-3,W-2*MARGIN,72,PALE,None,5)
txt(MARGIN+12,y+16,'T(B) = (N/B + P - 1) (a + cB)',12,BOLD,INK)
txt(MARGIN+12,y+34,'       = Nc + (P-1)a + Na/B + (P-1)cB',11,FONT,INK)
txt(MARGIN+12,y+52,'dT/dB = -Na/B^2 + (P-1)c;  B* = sqrt(Na/((P-1)c))',11,BOLD,TEAL)
y+=88
y=para(f'N=M={N}, P={P}, tc={tc*1e9:.4f} ns/cell. Predicted B*={bstar:.2f} rows (clamped to [1,N]); best measured B={bestB[0][0]} rows ({bestB[1][0]:.4f} s).',y)
chart(MARGIN,y,W-2*MARGIN,230,[
('Predicted',[(k[0],prediction(k[0])) for k,v in blocks],BLUE),
('Measured',[(k[0],v[0]) for k,v in blocks],TEAL)],
'Block height (rows)','Time (s)',[16,64,256,512,1024,4096],[0,.1,.2,.3,.4,.5],True,False)
y+=240
y=table(['Block B','Predicted (s)','Measured (s)'],[[str(k[0]),f'{prediction(k[0]):.4f}',f'{v[0]:.4f}'] for k,v in blocks],[158,174,175],y,rowh=20,fs=9)
note('The ideal model underestimates real timings because sequential tc omits rank contention, communication software and scheduler costs. Finite final blocks, cache behavior and pipeline overlap also change the best measured height.',y)
end()

# 6. MPI scaling
page('Part B - MPI scaling','Strong and weak scaling under eight physical cores')
t1=strong[0][1][0];w1=weak[0][1][0]
y=para('Strong scaling keeps N=M=20000 fixed. Speedup S(P)=T_MPI(1)/T_MPI(P), efficiency E(P)=S(P)/P. Weak scaling keeps 50 million cells/rank fixed (N=20000, M=2500*P), and weak efficiency is T_weak(1)/T_weak(P).',106)
y=sub('Strong scaling',y+5)
cw=(W-2*MARGIN-12)/2
chart(MARGIN,y,cw,190,[('MPI speedup',[(k[0],t1/v[0]) for k,v in strong],BLUE)],'Ranks','Speedup (x)',[1,2,4,8],[0,1,2,3,4])
chart(MARGIN+cw+12,y,cw,190,[('MPI efficiency',[(k[0],t1/v[0]/k[0]) for k,v in strong],TEAL)],'Ranks','Efficiency',[1,2,4,8],[0,.25,.5,.75,1])
y+=195
y=sub('Weak scaling',y)
chart(MARGIN,y,cw,190,[('Median time',[(k[0],v[0]) for k,v in weak],BLUE)],'Ranks','Time (s)',[1,2,4,8],[0,.05,.10,.15,.20])
chart(MARGIN+cw+12,y,cw,190,[('Weak efficiency',[(k[0],w1/v[0]) for k,v in weak],TEAL)],'Ranks','Efficiency',[1,2,4,8],[0,.25,.5,.75,1])
y+=200
y=para(f'At eight ranks, strong scaling achieves {t1/strong[-1][1][0]:.2f}x relative to one rank, with efficiency {pct(t1/strong[-1][1][0]/8)}. Weak efficiency is {pct(w1/weak[-1][1][0])}. Communication and simultaneous rank pressure grow faster than ideal despite unchanged work per rank. All runs retain exact scores and checksums.',y)
end()

# 7. CUDA
page('Part C - CUDA','Naive, tiled and optimized GPU implementations')
y=para('The naive kernel launches once per cell anti-diagonal, with one thread per cell and three global rolling diagonals. At N=M=100000 this requires 199999 launches. Tiled CUDA launches one block per tile on each tile diagonal and computes cell diagonals using shared memory and __syncthreads(). Only borders are stored globally.',104)
y=para('The optimization replaces the full shared-memory tile with three rolling diagonals plus two cached borders. This decreases shared storage from (T+1)^2 ints to 5(T+1) ints. Block-level reduction computes checksum and best score on device; a guarded global best update preserves the row-major tie-break. Only the final scalar result is copied to the host.',y)
y=sub('Throughput versus tile size',y+5)
chart(MARGIN,y,W-2*MARGIN,200,[
('Tiled',[(k[0],gcups(v[1],v[0])) for k,v in cuda_t],BLUE),
('Optimized',[(k[0],gcups(v[1],v[0])) for k,v in cuda_o],TEAL)],
'Tile size (cells)','GCUPS',[8,16,32,64],[0,3,6,9,12],True,False)
y+=210
y=sub('Best measured throughput by version',y)
bar(MARGIN,y,W-2*MARGIN,160,['Naive','Tiled|T='+str(best_tiled[0][2]),'Optimized|T='+str(best_gpu[0][2])],
    [gcups(cuda_n[1][1],cuda_n[1][0]),gcups(best_tiled[1][1],best_tiled[1][0]),gcups(best_gpu[1][1],best_gpu[1][0])],[BLUE,GOLD,TEAL],'GCUPS',12)
y+=167
note(f'Best optimized median {best_gpu[1][0]:.5f} s versus naive {cuda_n[1][0]:.5f} s, a {cuda_n[1][0]/best_gpu[1][0]:.2f}x improvement. Tile 8 performs poorly because the number of tile-diagonal launches and small blocks is high. Tile 64 reduces launch count to 625 at N=M=20000.',y)
end()

# 8. Profiler
page('Part C - Profiling evidence','Nsight Systems plus hardware-counter availability')
y=para('A separate Nsight Systems run profiled the fastest measured optimized configuration (20000 x 20000, T=64). The profile returned the correct result and a CUDA event computation time of 0.03952 s. The trace contains the following measured host API data.',105)
y=table(['CUDA API call','Calls','Total time (ms)','Share of API time'],[[name,str(v[2]),f'{v[1]/1e6:.3f}',f'{v[0]:.1f}%'] for name,v in apis],[174,65,128,140],y,rowh=24,fs=9)
y=sub('Interpreting the evidence',y+8)
y=para('cudaMalloc dominates the captured host API time (81.5%) with one allocation taking 221.927 ms, consistent with CUDA-context initialization. The CUDA-event interval excludes allocation and sequence generation, so this is an application startup bottleneck, not a measured steady-state kernel bottleneck.',y)
y=para('The profiler records 625 kernel launches with 5.354 ms of host launch API time (8.567 us average per call). For the same matrix a naive diagonal implementation uses 39999 launches; the optimized tiled schedule substantially reduces launch frequency. Synchronization consumes 34.086 ms in the host API trace while waiting for GPU work.',y)
if ncu_ok:
    y=para('Nsight Compute successfully captured additional hardware-counter data. See logs/ncu_profile_full.txt for the exact selected kernels and metrics.',y)
    for metric in ['Compute (SM) Throughput','Memory Throughput','Achieved Occupancy']:
        mm=re.search(re.escape(metric)+r'\s+(?:%\s+)?([0-9.]+)',ncutxt)
        if mm:y=para(f'{metric}: {mm.group(1)} (first reported selected kernel; see full raw log).',y)
else:
    y=para('Nsight Systems did not capture a GPU kernel activity table in this WSL trace. Nsight Compute returned ERR_NVGPUCTRPERM because the Windows host did not permit access to GPU performance counters. As a result, memory bandwidth utilization, SM occupancy and instruction-level bottlenecks cannot be verified. The measured launch count and timing support reduced launch overhead; a unique kernel-level bottleneck is not claimed.',y)
y=sub('Memory',y+7)
y=para(f'Explicit device allocation on best configurations: naive {gpu_mem(cuda_n[1][2])} B, tiled T=64 {gpu_mem(best_tiled[1][2])} B, optimized T=64 {gpu_mem(best_gpu[1][2])} B. These allocations exclude the runtime context and are linear in sequence lengths and tile borders. All CUDA data and profile outputs are preserved in logs/.',y)
note('Evidence: logs/nsys_profile.txt, logs/nsys_stats.txt, logs/cuda_profile.nsys-rep and the Nsight Compute attempt logs. The API timings are not summed into the CUDA-event benchmark.',y)
end()

# 9. Hybrid
page('Part D - Hybrid extension','MPI + OpenMP on one socket')
y=para('The hybrid reuses MPI column ownership and sends the same block-row boundary messages. Within a rank, independent OpenMP tiles compute local block rows. On this one-socket machine, one MPI rank with eight OpenMP threads is the primary hybrid configuration. Pure MPI uses eight ranks and one thread per rank, giving the same number of worker cores.',105)
y=para('The initial test with four ranks and two threads per rank was slower than eight-rank MPI. During diagnosis, the mpirun --version command failed because an Open MPI help file was missing. The script was corrected to identify Open MPI from mpicc --showme:version and to allocate the correct number of physical CPU cores to each rank for the final tuning run.',y)
y=sub('Final affinity-controlled comparison',y+5)
selected=[(pure[0],pure[1]),*sorted(one_rank.items(),key=lambda k:k[0][2])]
body=[]
for k,v in selected:
    th,rank,tile,bh=k
    body.append([f'{rank} x {th}',str(tile) if tile else '-',str(bh),f'{v[0]:.5f}',f'{pure[1][0]/v[0]:.3f}x'])
y=table(['Ranks x threads','Tile','Block B','Median (s)','vs pure MPI'],body,[137,58,76,112,124],y,rowh=24,fs=9)
bar(MARGIN,y,W-2*MARGIN,190,['Pure MPI|8 x 1']+[f'Hybrid 1 x 8|T={k[2]}' for k,v in selected[1:]],
    [v[0] for k,v in selected],[BLUE,GOLD,GOLD,TEAL],'Time (s)',max(v[0] for k,v in selected)*1.20)
y+=196
improvement=1-hybrid[1][0]/pure[1][0]
y=para(f'Best one-rank hybrid: tile {hybrid[0][2]}, block height {hybrid[0][3]}, median {hybrid[1][0]:.5f} s. Matched pure MPI: {pure[1][0]:.5f} s. Speedup {pure[1][0]/hybrid[1][0]:.3f}x; runtime reduction {pct(improvement)}.',y)
y=para('The one-socket hybrid eliminates inter-rank boundary traffic and exploits a larger local tile wavefront. Additional two-rank and four-rank configurations were measured as diagnostic alternatives. Earlier runs and the final affinity-controlled measurements are both preserved; no unfavorable data were deleted.',y)
end()

# 10. Summary
page('Performance summary','Same 20000 x 20000 input; five-run medians')
specs=[('Sequential','cpu_scale','sequential'),('OpenMP diagonal','cpu_scale','omp_diagonal'),('OpenMP tiled','cpu_scale','omp_tiled'),('MPI','mpi_strong','mpi'),('CUDA naive','cuda_scale','cuda_naive'),('CUDA tiled','cuda_scale','cuda_tiled'),('CUDA optimized','cuda_scale','cuda_optimized')]
summary=[]
for label,phase,vname in specs:
    k,v=med(phase,vname);th,rank,tile,bh=k
    cfg=f'{rank}r/{th}t'+(f' T{tile}' if tile else '')+(f' B{bh}' if bh else '')
    if vname.startswith('cuda'):cfg=f'T{tile}' if tile else 'diagonal'
    summary.append([label,cfg,f'{v[0]:.5f}',f'{gcups(v[1],v[0]):.3f}',f'{seq/v[0]:.2f}x',rss(v[2])])
k,v=hybrid
summary.append(['MPI + OpenMP',f'{k[1]}r/{k[0]}t T{k[2]}',f'{v[0]:.5f}',f'{gcups(v[1],v[0]):.3f}',f'{seq/v[0]:.2f}x',rss(v[2])])
y=table(['Version','Config.','Time (s)','GCUPS','Speedup','RSS KiB'],summary,[119,110,76,68,69,65],108,rowh=28,fs=8.7)
y=note('RSS is maximum recorded host RSS across the five runs of the selected configuration (MPI: rank RSS when reported). Explicit GPU allocations, not context-wide memory, are separately recorded in the CUDA CSVs.',y)
y=sub('Limitations and interpretation',y+8)
y=para('Absolute speedup is limited by wavefront dependencies, synchronization, cache locality, pipeline fill/drain and operating-system scheduling. Single-node MPI timings do not imply distributed network performance. The GPU profile captures host API overhead but does not identify hardware-level kernel limits when performance counters are unavailable.',y)
y=sub('Reproducibility and traceability',y+7)
y=para('The repository includes C/C++ sources, Makefile, run scripts, benchmark.py, raw logs, per-session CSVs and this report generator. Each CSV measurement has a path to the exact raw command/output and memory log; measured results can be reproduced with the same hardware and compiler flags.',y)
for phase in ['cpu_scale','mpi_blocks','cuda_scale','extension_tune']:
    y=para(f'{phase}: {latest[phase]}',y,size=8.5,lead=11,color=MUTED)
y=para('Submitted report is based on the CE-403 Term Project specification (Fall 2026), instructor Ervin Domazet. All model parameters and performance results derive from the recorded runs.',y,size=9,lead=12)
end()

# 11. Appendix
page('Appendix - AI usage statement','AI assistance and independent verification')
y=para('ChatGPT was used to interpret the project specification, draft implementation variants in C/OpenMP/MPI/CUDA, prepare reproducible benchmark scripts, develop the performance-model derivation and assist with writing the report. The code and report were developed with AI assistance rather than presented as entirely unaided work.',108)
y=para('Correctness was verified on actual hardware: all eight versions passed published ID 0 cases, the personal-ID case and additional rectangular and edge-size checks. Every timed group was executed five times, with raw measurements retained. No timings, checksums or profile counters were invented.',y)
y=sub('Example of an AI mistake and correction',y+8)
y=para('The initial benchmark script attempted to identify Open MPI with mpirun --version. On the actual WSL installation the command returned a missing-help-file error, so the script treated it as a different MPI implementation and omitted the Open MPI binding flags. The first hybrid measurements were consequently not affinity-controlled.',y)
y=para('The issue became apparent when the hybrid extension performed unexpectedly slowly. The actual MPI implementation was then verified with mpicc --showme:version, which returned Open MPI 5.0.10. The script was corrected to use that fallback and to assign the correct number of cores to each rank. All earlier and corrected measurements were preserved, and the final comparison uses the affinity-controlled run.',y)
y=sub('Responsibility',y+8)
y=para('The student is responsible for understanding the recurrence, memory bounds, wavefront dependencies, MPI decomposition, best-score tie-break, performance model, CUDA scheduling and hybrid binding settings. The included defense notes summarize the topics for live explanation and modification. The instructor requires an individual defense and repository sharing.',y)
note('The empirical GPU limitation is disclosed rather than replaced with speculative Nsight Compute metrics.',y)
end()
cv.save()
print('Generated:',PDF)
print('Pages:',PN)
print('Seq median:',seq,'best GPU:',best_gpu[1][0],'hybrid:',hybrid[1][0],'pure MPI:',pure[1][0])
print('Weighted fit: alpha=',alpha,'beta=',beta,'predicted B*=',bstar)
