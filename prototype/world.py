"""Feasibility spike: lazily generated synthetic phase world over a wide sulfide space. All values synthetic."""
import hashlib, itertools, math, time
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
# element: (valences, Pauling EN, radius A)
CAT={'Li':((1,),.98,.76),'Na':((1,),.93,1.02),'Mg':((2,),1.31,.72),'Ca':((2,),1.00,1.0),'Sr':((2,),.95,1.18),'Ba':((2,),.89,1.35),
'Zn':((2,),1.65,.6),'Cd':((2,),1.69,.78),'Mn':((2,),1.55,.67),'Al':((3,),1.61,.39),'Ga':((3,),1.81,.47),'In':((3,),1.78,.62),'Y':((3,),1.22,.9),'La':((3,),1.10,1.03),
'B':((3,),2.04,.11),'Bi':((3,),2.02,1.03),'Sb':((3,5),2.05,.6),'As':((3,5),2.18,.34),'P':((4,5),2.19,.17),'Si':((4,),1.90,.26),'Ge':((2,4),2.01,.39),'Sn':((2,4),1.96,.55),
'Ti':((4,),1.54,.42),'Zr':((4,),1.33,.72),'Hf':((4,),1.3,.71),'V':((5,),1.63,.36),'Nb':((5,),1.6,.48),'Ta':((5,),1.5,.64),'Mo':((4,6),2.16,.41),'W':((4,6),2.36,.42)}
AN={'S':(2,2.58,1.84),'O':(2,3.44,1.40),'Se':(2,2.55,1.98),'F':(1,3.98,1.33),'Cl':(1,3.16,1.81),'Br':(1,2.96,1.96),'I':(1,2.66,2.2)}
EL=list(CAT)+list(AN); IX={e:i for i,e in enumerate(EL)}
def rng(world,*k):
    return np.random.default_rng(int.from_bytes(hashlib.blake2b(repr((world,)+k).encode(),digest_size=8).digest(),'little'))
def g_binary(c,v,a):
    """Pauling bond-energy trend, eV per cation charge unit"""
    return -(CAT[c][1]-AN[a][1])**2 - .03*v*0
def species(c): return [(c,v) for v in CAT[c][0]]
def name(cnt): return ''.join(f"{e}{('%g'%round(n,3)) if n!=1 else ''}" for e,n in cnt.items() if n)
def phase(world,cnt,cats,ans,kind,extra=0.,sig=None):
    """cats: {(el,v):n}. energy = charge-weighted binary reference + acid/base excess + hashed residual"""
    q=sum(v*n for (c,v),n in cats.items()); qa={a:AN[a][0]*n/q for a,n in ans.items()}
    assert abs(sum(qa.values())-1)<1e-9,(cnt,)
    e=sum(v*n*qa[a]*g_binary(c,v,a) for (c,v),n in cats.items() for a in ans)
    n=sum(cnt.values()); f=[(v*m/q,CAT[c][1],c) for (c,v),m in cats.items()]
    # acid-base stabilisation: strong base (low EN) with strong acid (high EN)
    ab=-.10*sum(2*x[0]*y[0]*min(1.2,abs(x[1]-y[1])) *2 for x,y in itertools.combinations(f,2))
    key=name(dict(sorted(cnt.items())))
    r=rng(world,'res',key)
    return dict(f=key,cnt=cnt,g=e/n+ab+extra+.02*r.normal(),kind=kind,ls=sig(r) if sig else -9+r.normal()*.7,s=.03*r.normal())
@lru_cache(None)
def subsystem(world,S):
    """phases containing EXACTLY element set S. Depends only on (world,S) -> consistent across all parents"""
    cs=[e for e in S if e in CAT]; as_=[e for e in S if e in AN]; out=[]
    if len(S)==1: return [dict(f=S[0],cnt={S[0]:1},g=0.,kind='element',ls=-10,s=0.)]
    if not cs or not as_: return []
    def add(cats,ans,**k):
        cnt={}
        for (c,v),n in cats.items(): cnt[c]=cnt.get(c,0)+n
        for a,n in ans.items(): cnt[a]=cnt.get(a,0)+n
        if set(cnt)==set(S) and all(n>0 for n in cnt.values()): out.append(phase(world,cnt,cats,ans,**k))
    if len(cs)==1 and len(as_)==1:
        z=AN[as_[0]][0]
        for sp in species(cs[0]):
            g=math.gcd(sp[1],z); add({sp:z//g},{as_[0]:sp[1]//g},kind='binary')
        return out
    # random line compounds (few per subsystem, fewer for higher order)
    r=rng(world,'n',S); m=r.poisson({3:1.6,4:.7}.get(len(S),.15))
    for _ in range(m):
        cats={species(c)[r.integers(len(CAT[c][0]))]:int(r.integers(1,5)) for c in cs}; q=2*sum(v*n for (_,v),n in cats.items())
        cats={k:2*n for k,n in cats.items()}
        w=r.dirichlet(np.ones(len(as_))); cut=[int(round(x*q/2)) for x in w]; cut[-1]=q//2-sum(cut[:-1])
        if min(cut)<=0: continue
        add(cats,{a:c*2//AN[a][0] for a,c in zip(as_,cut)},kind='line',extra=.02,sig=lambda r:-7+1.0*r.normal())
    # Li-conductor prototypes: site substitution, Li content fixed by charge balance
    if 'Li' in cs and 'S' in as_:
        fr=[c for c in cs if c!='Li']; hal=[a for a in as_ if a in('Cl','Br','I')]
        tet=lambda c:any(3<=v<=6 for v in CAT[c][0]) and CAT[c][2]<=.62
        top=lambda c:max(CAT[c][0])
        size=lambda mix:sum(x*CAT[c][2] for c,x in mix.items())
        if fr and all(tet(c) for c in fr) and len(fr)<=3 and len(as_)-len(hal)==1:
            grids=[(1,)] if len(fr)==1 else [t for t in itertools.product((.25,.5,.75),repeat=len(fr)) if abs(sum(t)-1)<1e-9]
            for t in grids:
                mix=dict(zip(fr,t)); v=sum(x*top(c) for c,x in mix.items()); dis=4*sum(a*b for a,b in itertools.combinations(t,2)) if len(t)>1 else 0
                vac=lambda li,full:li/full*(1-li/full)*4
                M={(c,top(c)):x for c,x in mix.items()}
                pre=dict(kind='proto')
                sd=lambda base,opt:(lambda r:base-6*(size(mix)-opt)**2+.4*dis+.35*r.normal())
                if not hal:
                    li=8-v
                    if li>0: add({('Li',1):li,**M},{'S':4},extra=-.02-.012*dis,sig=sd(-4.4,.35),**pre)      # LixMS4
                    if 2.8<li<4.2 and len(fr)>1: add({('Li',1):li,**M},{'S':4},extra=-.018-.015*dis,sig=sd(-2.5,.27),kind='LGPS-type')
                elif len(hal)<=2:
                    for x in (1,1.5):
                        li=2*(6-x)+x-v
                        w=(1,) if len(hal)==1 else (.5,.5)
                        if li>0: add({('Li',1):li,**M},{'S':6-x,**{h:x*u for h,u in zip(hal,w)}},extra=-.025-.01*dis+.01*(x-1),sig=sd(-2.9+.8*(x-1),.3),kind='argyrodite')
    return out
def phases_for(world,els):
    P=[]
    for k in range(1,len(els)+1):
        for S in itertools.combinations(els,k): P+=subsystem(world,S)
    return P
def equilibrium(world,x,Tsyn=300.):
    els=tuple(e for e in EL if x.get(e,0)>0); P=phases_for(world,els); b=np.array([x[e] for e in els]); b=b/b.sum()
    A=np.array([[p['cnt'].get(e,0) for p in P] for e in els],float); A/=A.sum(0)
    g=np.array([p['g']-(Tsyn-300)*p['s']/1000 for p in P])
    r=linprog(g,A_eq=A,b_eq=b,method='highs')
    lam=r.x; mu=r.eqlin.marginals; act=lam>1e-9
    ls=np.array([p['ls'] for p in P]); obj=lam@ls-.5*(1-(lam**2).sum())   # room-temperature log sigma proxy
    return dict(P=P,lam=lam,act=[(P[i],lam[i]) for i in np.where(act)[0]],G=r.fun,res=abs(A@lam-b).max(),gap=abs(mu@b-r.fun),viol=(g-mu@A).min(),obj=obj)
