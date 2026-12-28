from world import *; import sys
ok=lambda s:print(s)
ncat=len(CAT)-1; print('cations',len(CAT),'anions',len(AN))
# Li + 1..4 framework cations + S + 0..2 other anions
print('chemical systems (Li+1-4 cations+S+0-2 anions):',sum(math.comb(ncat,k) for k in range(1,5))*sum(math.comb(len(AN)-1,j) for j in range(3)))
def rand_x(r,nc,na):
    cs=['Li']+list(r.choice([c for c in CAT if c!='Li'],nc,replace=False)); a=['S']+list(r.choice([x for x in AN if x!='S'],na,replace=False))
    x={}; q=0
    n=r.integers(1,7,len(cs)); n[0]+=r.integers(3,14)
    for c,m in zip(cs,n): x[c]=int(m); q+=int(m)*max(CAT[c][0])
    w=r.dirichlet(np.ones(len(a))+.0); 
    for k,(e,u) in enumerate(zip(a,w)): x[e]=float(u*q/AN[e][0])
    return x
r=np.random.default_rng(0)
for nc,na in ((1,0),(2,0),(2,1),(3,1),(4,2)):
    k=1+nc+1+na; X=[rand_x(r,nc,na) for _ in range(300)]; t=time.time(); R=[equilibrium(1,x) for x in X]; t1=time.time()-t
    t=time.time(); R2=[equilibrium(1,x) for x in X]; t2=time.time()-t
    nP=np.array([len(q['P']) for q in R]); na_=np.array([len(q['act']) for q in R])
    print(f"elements={k} phases med/max={np.median(nP):.0f}/{nP.max()} C(n,k)={math.comb(int(np.median(nP)),k):.1e} cold={t1/300*1e3:.1f}ms warm={t2/300*1e3:.1f}ms active med/max={np.median(na_):.0f}/{na_.max()} maxres={max(q['res'] for q in R):.0e} maxgap={max(q['gap'] for q in R):.0e} minredcost={min(q['viol'] for q in R):.0e} same={all(abs(a['G']-b['G'])<1e-12 for a,b in zip(R,R2))}")
print('--- known compositions, 5 worlds: active phases')
T={'Li3PS4':dict(Li=3,P=1,S=4),'Li10GeP2S12':dict(Li=10,Ge=1,P=2,S=12),'Li6PS5Cl':dict(Li=6,P=1,S=5,Cl=1),'Li5.5PS4.5Cl1.5':dict(Li=5.5,P=1,S=4.5,Cl=1.5),'Li4SnS4':dict(Li=4,Sn=1,S=4),'LSiPSCl':dict(Li=9.54,Si=1.74,P=1.44,S=11.7,Cl=.3)}
for n,x in T.items():
    for w in range(1,4):
        q=equilibrium(w,x); print(n,'w',w,'obj %.2f'%q['obj'],' + '.join(f"{p['f']}[{p['kind']}]:{l:.2f}" for p,l in q['act']))
# cross-parent consistency
a={p['f']:p['g'] for p in phases_for(1,('Li','P','S'))}; b={p['f']:p['g'] for p in phases_for(1,tuple(e for e in EL if e in('Li','P','Ge','S','Cl','O')))}
print('LiPS phases identical inside 6-element parent:',all(b[k]==v for k,v in a.items()),len(a),len(b))
print('--- binaries eV/atom'); 
for s in (('Li','S'),('P','S'),('Ge','S'),('Sn','S'),('Zn','S'),('Al','S'),('La','S'),('Li','Cl'),('Li','O')):
    print([(p['f'],round(p['g'],2)) for p in subsystem(1,s)])
# search-difficulty: random search objective distribution over neutral compositions
R=[equilibrium(1,rand_x(r,int(r.integers(1,4)),int(r.integers(0,2))))['obj'] for _ in range(3000)]
print('random neutral objective quantiles 50/90/99/max',np.round(np.quantile(R,[.5,.9,.99,1]),2))
