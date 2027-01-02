"""Training-diet variants + saturating contrast code. Same #curves (3072), same #steps: the 1536 jump curves (UNLABELLED for the
4 heads) are replaced by labelled curves.
 base   : original diet
 moreid : +1536 fresh curves from the SAME 5 train families (control: more labels, no diversity)
 dlo    : +1536 random smooth curves (random Fourier sums, freq <= .85 pi = train range; cubic polys; monotone integrals of F^2)
 dhi    : same, freq <= 2 pi (NOTE overlaps the frequency range of the parameter split)
Generators never use exp/logistic/softplus/abs/compositions/quartic/gauss/tanh/sin+linear. amplitude in train range."""
import sys, numpy as np
sys.path.insert(0,"/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp/calculus"); import data_encoders as de
def rnd(n, kmax, seed):
    r=np.random.default_rng(seed); C=[];Y=[]; x=de.XD; i0=512
    while len(C)<n:
        t=r.random(); K=r.integers(2,5); w=r.uniform(.2,kmax,K)*np.pi; a=r.normal(size=K); ph=r.uniform(0,2*np.pi,K)
        s=r.random()
        if s<.17: ph[:]=np.pi/2            # even about 0 -> derivative 0
        elif s<.34: ph[:]=0                # odd about 0 -> concavity 0
        arg=w[:,None]*x+ph[:,None]
        y=a@np.sin(arg); d=(a*w)@np.cos(arg); dd=-(a*w*w)@np.sin(arg)
        if t<.2:                            # random cubic polynomial
            c=r.normal(size=4)*[1,1,1,1.5]
            if s<.17: c[1]=c[3]=0
            elif s<.34: c[2]=0
            y=c[0]+c[1]*x+c[2]*x**2+c[3]*x**3; d=c[1]+2*c[2]*x+3*c[3]*x**2; dd=2*c[2]+6*c[3]*x
        elif t<.45:                         # monotone: y' = F^2
            f,fd=y,d; d=f*f; dd=2*f*fd; y=np.concatenate([[0],np.cumsum((d[1:]+d[:-1])/2)])*(x[1]-x[0])
        y=y-y.mean(); m=np.abs(y).max()
        if m<1e-6: continue
        sc=r.uniform(.15,.65)*r.choice([-1,1])/1.4/m; y,d,dd=y*sc+r.uniform(-.1,.1)/1.4,d*sc,dd*sc
        tol=1e-7; sg=np.sign(d[np.abs(d)>tol])
        mono=2 if d.min()>=-tol and d.max()>tol else 0 if d.max()<=tol and d.min()<-tol else 1
        C.append(y[::32]); Y.append([de.sgn(d[i0]),mono,min(2,int((sg[1:]!=sg[:-1]).sum())),de.sgn(dd[i0])])
    return np.array(C,np.float32),np.array(Y,np.int64)
def apply(D, diet, seed=0):
    if diet=="base": return D
    sl=D["split"]["train"]; Y=D["Y"]; un=np.where(Y[sl,0]<0)[0]+sl.start; un=un[(Y[un]<0).all(1)]; n=len(un)
    if diet=="moreid":
        c,y,_,_=de.make_split(2*n+8,"train",9001+seed); k=y[:,0]>=0; c,y=c[k][:n],y[k][:n,:4]
    else: c,y=rnd(n,{"dlo":.85,"dhi":2.}[diet],9001+seed)
    D["curves"]=D["curves"].copy(); D["Y"]=Y.copy(); D["curves"][un]=c; D["Y"][un]=y; return D
def sat_code(curves, lo=6.8, span=2.0, rep=5):
    d1=np.diff(curves,axis=1); d2=curves[:,:-2]-2*curves[:,1:-1]+curves[:,2:]
    lc=lambda v: np.clip((np.log10(np.maximum(v,1e-30))+lo)/span,0,1)
    ch=np.concatenate([lc(d1),lc(-d1),lc(d2),lc(-d2)],1).astype(np.float32); X=np.zeros((len(curves),685),np.float32)
    X[:,:630]=200*np.repeat(ch,rep,axis=1); return X
