#!/usr/bin/env python3
"""Build the report from measured CSV/log evidence only."""
import csv, math, pathlib, statistics, re, textwrap, datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from collections import defaultdict

ROOT=pathlib.Path(__file__).resolve().parent
LOG=ROOT/'logs'; OUT=ROOT/'report'
OUT.mkdir(exist_ok=True)
allrows=[]
for path in sorted(LOG.glob('measurements_*.csv')):
    with path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
        for r in rows:
            for k in ['N','M','ID','threads','ranks','tile','block_height','bytes','run']:
                r[k]=int(r[k])
            r['seconds']=float(r['seconds'])
            r['source']=path.name
        allrows.extend(rows)
if not allrows: raise SystemExit('No real benchmark data. Run CPU, MPI and CUDA experiments first.')
# Take the latest session that contains each experiment. Keep sessions distinct.
phases={}
for r in allrows:
    if r['phase'] not in ('test','reference'):
        phases[r['phase']]=r['source']
rows=[r for r in allrows if phases.get(r['phase'])==r['source']]
def group(phase,version=None,keys=()):
    d=defaultdict(list)
    for r in rows:
        if r['phase']==phase and (version is None or r['version']==version):
            d[tuple(r[k] for k in keys)].append(r)
    return {k:(statistics.median(x['seconds'] for x in v),len(v),v[0]) for k,v in d.items() if len(v)>=5}
def baseline(n,m):
    g=group('cpu_scale','sequential',('N','M'))
    return g.get((n,m),(None,0,None))[0]
def fmt(x,n=4):return 'N/A' if x is None else f'{x:.{n}g}'
def stat(phase,version,keys):return sorted(group(phase,version,keys).items())
def missing(ax,msg):
    ax.set_axis_off();ax.text(.5,.5,msg,transform=ax.transAxes,ha='center',va='center',wrap=True,color='#993333',fontsize=11)
def page(title,sub=''):
    f=plt.figure(figsize=(11.69,8.27),facecolor='white')
    f.text(.065,.94,title,fontsize=22,weight='bold',color='#14263c')
    if sub:f.text(.065,.895,sub,fontsize=10,color='#52637a')
    f.text(.065,.035,'CE-403  |  Cagri Akdag  |  1006284  |  Personal ID 4',fontsize=9,color='#52637a')
    return f
def para(f,y,s,width=110,size=10.5,step=.031,x=.065):
    for ln in textwrap.wrap(s,width=width,break_long_words=True,replace_whitespace=True):
        f.text(x,y,ln,fontsize=size,color='#233349',va='top');y-=step
    return y-.018
def heading(f,y,s):
    f.text(.065,y,s,fontsize=13,weight='bold',color='#14263c',va='top');return y-.05
def finish(pdf,f,name):
    pdf.savefig(f);f.savefig(OUT/(name+'.png'),dpi=115);plt.close(f)
def plot_scale(ax,phase,versions,metric='speedup'):
    for version in versions:
        k='threads' if version.startswith('omp') else 'ranks'
        g=group(phase,version,(k,))
        if not g:continue
        pts=sorted((key[0],val) for key,val in g.items())
        if phase=='mpi_weak':
            base=pts[0][1][0]
            values=[base/z[1][0] for z in pts]
        else:
            base=baseline(pts[0][1][2]['N'],pts[0][1][2]['M'])
            if base is None:continue
            values=[base/z[1][0] for z in pts]
            if metric=='efficiency':values=[v/z[0] for v,z in zip(values,pts)]
        ax.plot([z[0] for z in pts],values,'o-',label=version.replace('_',' '))
    ax.set_xlabel('Workers');ax.set_ylabel('Efficiency' if phase=='mpi_weak' or metric=='efficiency' else 'Speedup')
    if ax.lines:ax.legend();ax.grid(alpha=.2)
    else:missing(ax,'Required completed measurements unavailable.')
# Fit nonnegative least squares T = a + b n, including boundary candidates.
pp=stat('pingpong','pingpong',('bytes',))
a=b=None
if len(pp)>=2:
    xs=[float(k[0]) for k,v in pp];ys=[v[0] for k,v in pp]
    mx,my=statistics.mean(xs),statistics.mean(ys)
    b0=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
    a0=my-b0*mx
    candidates=[(0,max(0,sum(x*y for x,y in zip(xs,ys))/sum(x*x for x in xs))),(max(0,my),0)]
    if a0>=0 and b0>=0:candidates.append((a0,b0))
    a,b=min(candidates,key=lambda p:sum((y-p[0]-p[1]*x)**2 for x,y in zip(xs,ys)))
blocks=stat('mpi_blocks','mpi',('block_height',))
model=None
if blocks and a is not None and b is not None:
    info=blocks[0][1][2];N,M,P=info['N'],info['M'],info['ranks'];seq=baseline(N,M)
    if seq and P>1:
        tc=seq/(N*M);aa=a+4*b;cc=(M/P)*tc+4*b
        optimum=max(1,min(N,math.sqrt(N*aa/((P-1)*cc))))
        model=(N,M,P,tc,aa,cc,optimum)
def hardware_summary():
    text='\n'.join(p.read_text(errors='replace') for p in sorted(LOG.glob('hardware_*.txt')))
    def grab(pat):
        m=re.search(pat,text,re.M|re.I);return m.group(1).strip() if m else 'not captured'
    return [
      'CPU: '+grab(r'^Model name:\s*(.+)$'),
      'Logical CPUs: '+grab(r'^CPU\(s\):\s*(.+)$'),
      'RAM: '+grab(r'^Mem:\s*(\S+)'),
      'Compiler: '+grab(r'^(gcc.*\d+\.\d+.*)$'),
      'MPI: '+grab(r'^(?:mpirun|mpiexec|mpich).*?\(?([^\n]+)$'),
      'GPU: '+grab(r'^.*?\|\s*\d+\s+(NVIDIA[^|]+?)(?:\s{2,}|\|)'),
      'Build: GCC/MPI -O3 -std=c11 -Wall -Wextra -fopenmp; CUDA -O3 -std=c++14.'
    ]
required=['cpu_scale','omp_tiles','pingpong','mpi_blocks','mpi_strong','mpi_weak','cuda_scale','extension']
gaps=[p for p in required if not group(p)]
prof=[]
for p in [LOG/'nsys_stats.txt',LOG/'ncu_profile.txt']:
    if p.exists():
        text=p.read_text(errors='replace')
        if not re.search(r'ERR_NVGPUCTRPERM|permission denied|No kernels were profiled|command not found',text,re.I):
            prof.append(p)
pdfpath=OUT/'CE403_1006284_Cagri_Akdag_Report.pdf'
with PdfPages(pdfpath) as pdf:
    f=page('Wavefronts at Scale','Parallel local sequence alignment with OpenMP, MPI and CUDA')
    y=.81
    y=heading(f,y,'Problem and parameters')
    for p in ['Smith-Waterman local alignment uses H(i,j)=max(0, H(i-1,j-1)+score, H(i-1,j)+gap, H(i,j-1)+gap). Zero initializes both borders and allows an alignment to restart.',
              'Personal ID k=4 gives seed=4017, match=+2, mismatch=-4 and gap=-3. The supplied MurmurHash3 finalizer generates A and B independently. A uint32_t checksum sums all interior cells modulo 2^32. The best position is the first maximum in row-major order.',
              'The sequential reference uses two rows; all parallel versions preserve the same recurrence and O(N+M) border or diagonal storage. No full dynamic programming table is allocated. GCUPS = N*M / (time*10^9).']:
        y=para(f,y,p)
    y=heading(f,y,'Measurement method')
    y=para(f,y,'All reported performance groups require at least five real runs. The median is used. Timing excludes sequence generation and process startup. Every run is linked to its raw log via the session CSV. Peak host RSS is collected with GNU time; CUDA allocations and MPI rank RSS can be recorded separately.')
    y=para(f,y,'Evidence status: '+('missing completed groups: '+', '.join(gaps) if gaps else 'all required measurement groups present')+'. Profiler evidence: '+(', '.join(p.name for p in prof) if prof else 'not yet verified.'))
    finish(pdf,f,'01_overview')
    f=page('Hardware and correctness','Measured environment and public tests')
    y=.82
    for line in hardware_summary():y=para(f,y,line,size=10,step=.027)
    y=heading(f,y,'Validation')
    tests=[r for r in allrows if r['phase']=='test']
    for version in sorted(set(r['version'] for r in tests)):
        v=[r for r in tests if r['version']==version]
        y=para(f,y,f'{version}: {len(v)} successful recorded checks against published or independently computed reference results.',size=9.5,step=.024)
    if not tests:y=para(f,y,'No correctness-test logs have been collected.')
    finish(pdf,f,'02_hardware')
    f=page('Part A — OpenMP','Anti-diagonal scheduling versus tiled wavefront')
    f.text(.065,.82,'Three rolling diagonals preserve dependencies. Tiling reduces global barriers to tile diagonals; each tile owns distinct top/right border segments, and saves its corner. Cache locality and worker imbalance affect speedup.',fontsize=10,wrap=True)
    ax=f.add_axes([.10,.16,.40,.55]);plot_scale(ax,'cpu_scale',['omp_diagonal','omp_tiled'])
    ax=f.add_axes([.59,.16,.34,.55]);g=stat('omp_tiles','omp_tiled',('tile',))
    if g:
        ax.plot([k[0] for k,v in g],[v[0] for k,v in g],'o-');ax.set_xlabel('Tile size');ax.set_ylabel('Median seconds');ax.grid(alpha=.2)
        ax.set_title(f'Best measured tile: {min(g,key=lambda z:z[1][0])[0][0]}')
    else:missing(ax,'Tile study pending.')
    finish(pdf,f,'03_openmp')
    f=page('Part B — MPI communication','One-way ping-pong and fitted latency/bandwidth model')
    y=.83
    y=para(f,y,'Ranks exchange n bytes in a ping-pong loop. One-way latency is half the round trip. Nonnegative least squares fits T(n)=alpha+beta*n to the median of five or more trials at each size.')
    if a is not None:y=para(f,y,f'alpha = {a:.8g} s; beta = {b:.8g} s/byte; fitted bandwidth = {fmt(1/b/1e9 if b>0 else None)} GB/s. A single linear fit is an approximation across MPI protocol regimes.')
    ax=f.add_axes([.12,.16,.78,.52])
    if pp:
        x=[k[0] for k,v in pp];z=[v[0]*1e6 for k,v in pp]
        ax.plot(x,z,'o',label='Measured median');ax.plot(x,[(a+b*n)*1e6 for n in x],'-',label='Fitted model');ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Bytes');ax.set_ylabel('One-way time (microseconds)');ax.legend();ax.grid(alpha=.2)
    else:missing(ax,'Ping-pong results unavailable.')
    finish(pdf,f,'04_pingpong')
    f=page('Part B — Pipeline model','Block height prediction and measured results')
    y=.83
    for s in ['Each of P ranks computes about M/P columns for B rows and sends B+1 32-bit boundary values. With K=ceil(N/B), a uniform pipeline has about K+P-1 stages including fill and drain.',
              'Approximate stage time = B*(M/P)*tc + alpha + 4*beta*(B+1) = a+cB, where a=alpha+4beta and c=(M/P)tc+4beta. Thus T(B)=(N/B+P-1)(a+cB)=Nc+(P-1)a+Na/B+(P-1)cB.',
              'dT/dB = -Na/B^2+(P-1)c. Setting the derivative to zero gives B*=sqrt(Na/((P-1)c)), clamped to [1,N]. The model uses the sequential median divided by N*M for tc.']:
        y=para(f,y,s,size=10,step=.026)
    if model:
        N,M,P,tc,aa,cc,optimum=model
        y=para(f,y,f'N={N}, M={M}, P={P}; tc={tc:.8g} s/cell, predicted B*={optimum:.2f}, measured best B={min(blocks,key=lambda z:z[1][0])[0][0]}. Residuals may reflect pipeline overlap, uneven tails, cache effects and MPI protocol transitions.',size=10,step=.026)
    ax=f.add_axes([.12,.13,.78,.34])
    if model:
        x=[k[0] for k,v in blocks];measured=[v[0] for k,v in blocks]
        predicted=[(N/h+P-1)*(aa+cc*h) for h in x]
        ax.plot(x,predicted,'o-',label='Predicted');ax.plot(x,measured,'s-',label='Measured');ax.set_xscale('log');ax.set_xlabel('Block height');ax.set_ylabel('Seconds');ax.grid(alpha=.2);ax.legend()
    else:missing(ax,'Model inputs unavailable: complete CPU and MPI measurements.')
    finish(pdf,f,'05_model')
    f=page('Part B — MPI scaling','Strong scaling at fixed dimensions; weak scaling at fixed cells per rank')
    ax=f.add_axes([.09,.48,.39,.33]);plot_scale(ax,'mpi_strong',['mpi'])
    ax=f.add_axes([.57,.48,.36,.33]);plot_scale(ax,'mpi_strong',['mpi'],'efficiency')
    ax=f.add_axes([.09,.13,.39,.23]);plot_scale(ax,'mpi_weak',['mpi'])
    ax=f.add_axes([.57,.13,.36,.23]);g=stat('mpi_weak','mpi',('ranks',))
    if g:
        ax.plot([k[0] for k,v in g],[v[0] for k,v in g],'o-');ax.set_xlabel('Ranks');ax.set_ylabel('Median time (s)');ax.grid(alpha=.2)
    else:missing(ax,'Weak scaling pending.')
    finish(pdf,f,'06_scaling')
    f=page('Part C — CUDA','Naive, tiled shared-memory and rolling-diagonal optimization')
    y=.83
    y=para(f,y,'Naive CUDA uses N+M-1 kernel launches (199999 at 100000 x 100000). Tiled CUDA reduces launches to ceil(N/T)+ceil(M/T)-1. The optimized kernel replaces the shared square tile with rolling diagonals plus cached top/left borders, reducing shared storage; both compute the score and modulo checksum on the GPU.')
    ax=f.add_axes([.11,.18,.78,.48])
    for v in ['cuda_naive','cuda_tiled','cuda_optimized']:
        g=stat('cuda_scale',v,('tile',))
        if g:
            x=[k[0] if k[0] else 0 for k,z in g]
            yv=[z[2]['N']*z[2]['M']/z[0]/1e9 for k,z in g]
            ax.plot(x,yv,'o-',label=v.replace('cuda_',''))
    if ax.lines:ax.set_xlabel('Tile size (0 = naive)');ax.set_ylabel('GCUPS');ax.legend();ax.grid(alpha=.2)
    else:missing(ax,'CUDA measurement logs required.')
    f.text(.065,.10,'Profiling evidence: '+(', '.join(p.name for p in prof) if prof else 'not yet available; no GPU bottleneck claim is made.'),fontsize=10)
    finish(pdf,f,'07_cuda')
    f=page('Part D — MPI + OpenMP hybrid','Same total worker count; fewer ranks and tiled local blocks')
    g=group('extension',None,('version','ranks','threads'))
    y=.82
    y=para(f,y,'Column ownership and MPI boundaries are unchanged. Inside each received block, a local OpenMP tiled wavefront computes its cells. The hybrid trades MPI message startup and process count against thread barriers and smaller task granularity.')
    if g:
        for k,z in sorted(g.items()):y=para(f,y,f'{k[0]}: {k[1]} ranks x {k[2]} threads — median {z[0]:.6g} s; {z[2]["N"]*z[2]["M"]/z[0]/1e9:.5g} GCUPS.')
        if len(g)>=2:
            pure=next((z[0] for k,z in g.items() if k[0]=='mpi'),None)
            hybrid=next((z[0] for k,z in g.items() if k[0]=='hybrid'),None)
            if pure and hybrid:y=para(f,y,f'Hybrid speedup over pure MPI = {pure/hybrid:.4g}. '+('Measured improvement.' if pure>hybrid else 'No measured improvement; synchronization and local block granularity can offset reduced communication.'))
    else:y=para(f,y,'Extension measurements are missing.')
    ax=f.add_axes([.12,.16,.75,.35])
    if g:
        labels=[f'{k[0]}\n{k[1]}x{k[2]}' for k,z in g.items()];ax.bar(labels,[z[0] for z in g.values()],color=['#4d7dad','#c5a45c'][:len(g)]);ax.set_ylabel('Median seconds')
    else:missing(ax,'No measured extension results.')
    finish(pdf,f,'08_hybrid')
    f=page('Summary and limitations','Best measured configuration for every version')
    summary=[]
    for v,phase in [('sequential','cpu_scale'),('omp_diagonal','cpu_scale'),('omp_tiled','cpu_scale'),('mpi','mpi_strong'),('cuda_naive','cuda_scale'),('cuda_tiled','cuda_scale'),('cuda_optimized','cuda_scale'),('hybrid','extension')]:
        g=group(phase,v,('threads','ranks','tile','block_height'))
        if not g: summary.append([v,'missing','—','—','—','—']);continue
        k,z=min(g.items(),key=lambda it:it[1][0]);r=z[2];base=baseline(r['N'],r['M'])
        rss=[int(x['peak_rss_kib']) for x in rows if x['version']==v and x['phase']==phase and x['peak_rss_kib']]
        summary.append([v,f'{k[1]}r/{k[0]}t; T={k[2]}, B={k[3]}',fmt(z[0]),fmt(r['N']*r['M']/z[0]/1e9),fmt(base/z[0] if base else None),str(max(rss)) if rss else 'N/A'])
    ax=f.add_axes([.05,.25,.90,.55]);ax.axis('off')
    tab=ax.table(cellText=summary,colLabels=['Version','Best configuration','Time (s)','GCUPS','Speedup','Peak RSS KiB'],loc='center',cellLoc='left',colWidths=[.2,.28,.13,.12,.12,.15])
    tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.8)
    for (r,c),cell in tab.get_celld().items():
        if r==0:cell.set_facecolor('#dfe9f3');cell.set_text_props(weight='bold')
    gpu_mem=[int(x['device_allocation_bytes']) for x in rows if x.get('device_allocation_bytes')]
    if gpu_mem:f.text(.065,.205,f'Max explicit GPU allocation in measured runs: {max(gpu_mem)/1024/1024:.3f} MiB (excludes runtime/context).',fontsize=9.5)
    f.text(.065,.17,'Speedup uses a five-run sequential median at matching N and M. Host RSS is not the same as GPU memory; MPI launcher RSS may differ from per-rank RSS.',fontsize=9.5,wrap=True)
    f.text(.065,.12,'Source CSVs: '+', '.join(sorted(set(phases.values())))[:150],fontsize=8,wrap=True)
    finish(pdf,f,'09_summary')
    f=page('Appendix — AI usage statement','One-page disclosure')
    y=.82
    for s in ['ChatGPT was used to interpret the project specification, propose the implementation structure, draft C/OpenMP/MPI/CUDA code, prepare automated correctness tests and benchmarking scripts, and explain the performance model and defense topics.',
              'AI-generated code is not assumed correct. The public ID 0 test cases and personal ID 4 test case are used to verify score, location and checksum; extra rectangular and edge-size tests compare every implementation with the sequential reference. Measurements are recorded by scripts on actual hardware.',
              'An example of a misleading initial AI diagnosis: the command environment was initially described as unavailable after an invalid working-directory error. A subsequent test in an existing temporary directory proved that the Windows compiler was reachable; access to WSL itself was still denied. This distinction was verified rather than assuming the Ubuntu tests had been performed.',
              'The submitted report must be regenerated after real CPU, MPI and CUDA logs are complete. No benchmark values or profiler claims have been fabricated. The student remains responsible for explaining each code path and modifying it during the live defense.']:
        y=para(f,y,s,width=106,size=11,step=.033)
    finish(pdf,f,'10_ai_statement')
print('Report created:',pdfpath)
if gaps or not prof:
    print('WARNING: incomplete submission evidence:',', '.join(gaps) or '(no missing measurement groups)', '; profiler:',bool(prof))
