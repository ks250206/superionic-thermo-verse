import re
from world import *
class Lab:
    """Only surface an agent sees: synthesize(formula, T_K) -> observation. Truth stays private."""
    def __init__(s,world,budget,seed=0): s._w=world; s.left=budget; s._r=np.random.default_rng(seed); s._best=-99
    def synthesize(s,formula,T):
        x={}
        for e,n in re.findall(r'([A-Z][a-z]?)(\d*\.?\d*)',formula): x[e]=x.get(e,0)+float(n or 1)
        if re.sub(r'([A-Z][a-z]?)(\d*\.?\d*)','',formula) or set(x)-set(EL): return dict(error='unknown element')
        cat=[c for c in x if c in CAT]; Q=sum(AN[a][0]*n for a,n in x.items() if a in AN)
        if not any(abs(sum(v*x[c] for c,v in zip(cat,vs))-Q)<1e-3*max(Q,1) for vs in itertools.product(*[CAT[c][0] for c in cat])): return dict(error='no charge-balanced valence assignment')
        if not 400<=T<=1200: return dict(error='T out of range')
        if s.left<=0: return dict(error='budget exhausted')
        s.left-=1; q=equilibrium(s._w,x,T); s._best=max(s._best,q['obj'])
        return dict(log_sigma_RT=round(q['obj']+.1*s._r.normal(),2),xrd=[(p['f'] if p['kind'] in('binary','element') else 'unidentified',round(l,2)) for p,l in q['act'] if l>.03],left=s.left)
if __name__=='__main__':
    L=Lab(1,10); 
    for f,T in (('Li6PS5Cl',800),('Li10GeP2S12',800),('Li3PS5',800),('Li4Sn2S4',800),('Li3P1Fe1S4',800)): print(f,L.synthesize(f,T))
    # does T_syn change the assemblage?
    r=np.random.default_rng(5); ch=0
    F={}
    def fml(x): return ''.join(f'{e}{n:.4f}' for e,n in x.items())
    def rnd(r):
        c=['Li']+list(r.choice([c for c in CAT if c!='Li'],r.integers(1,4),replace=False)); n=[float(r.integers(4,14))]+[float(r.integers(1,5)) for _ in c[1:]]
        return dict(zip(c,n)),(None if r.random()<.5 else str(r.choice(['Cl','Br','I','O','Se','F'])),float(r.uniform(.05,.4))),float(r.integers(8,25)*50)
    def comp(g):
        c,(a,f),T=g; q=sum(n*max(CAT[e][0]) for e,n in c.items()); x=dict(c); x['S']=q/2*(1-f if a else 1)
        if a: x[a]=q*f/AN[a][0]
        return x,T
    def mut(g,r):
        c,(a,f),T=g; c=dict(c); k=r.integers(5); fr=[e for e in c if e!='Li']
        if k==0: c['Li']=max(1.,c['Li']*np.exp(.3*r.normal()))
        elif k==1: e=r.choice(fr); c[e]=max(.2,c[e]*np.exp(.5*r.normal()))
        elif k==2:
            e=str(r.choice(fr)); n=c.pop(e); c[str(r.choice([z for z in CAT if z not in c]))]=n
        elif k==3:
            if len(fr)>1 and r.random()<.5: c.pop(str(r.choice(fr)))
            elif len(fr)<4: c[str(r.choice([z for z in CAT if z not in c]))]=1.
        else: a,f=(None if r.random()<.3 else str(r.choice(['Cl','Br','I'])),float(r.uniform(.03,.3))); T=float(np.clip(T+50*r.integers(-3,4),400,1200))
        return c,(a,f),T
    for i in range(300):
        x,_=comp(rnd(r)); A=lambda T:frozenset(p['f'] for p,_ in equilibrium(1,x,T)['act']); ch+=A(400)!=A(1200)
    print('assemblage changes 400K->1200K:',ch,'/300')
    B=200; out={'random':[],'evolve':[]}; t=time.time()
    for w in range(10,30):
        for m in out:
            r=np.random.default_rng(w); L=Lab(w,B,w); H=[]; tr=[]
            while L.left>0:
                g=rnd(r) if m=='random' or len(H)<20 or r.random()<.1 else mut(H[min(r.integers(0,min(len(H),8),2))][1],r)
                x,T=comp(g); o=L.synthesize(fml(x),T)
                if 'error' in o: continue
                H.append((o['log_sigma_RT'],g)); H.sort(key=lambda z:-z[0]); tr.append(L._best)
            out[m].append(tr)
    for m,v in out.items(): v=np.array(v); print(m,'median true best @20/50/100/200',np.round(np.median(v,0)[[19,49,99,199]],2))
    print('evolve better in',sum(a[-1]>b[-1] for a,b in zip(out['evolve'],out['random'])),'/20 worlds;',round(time.time()-t,1),'s')
