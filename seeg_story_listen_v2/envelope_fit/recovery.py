"""Optional conditional recovery check with actual masks and shifted HFA noise."""
import numpy as np
import pandas as pd
from design import CACHE, OUT, SEED, design
from encoding import B, combine, fit, heard_design
from group import MIN_FAMILIES

REPS = 200


def simulate(sub,j,cv,data,cols):
    # Shift within each clip, using the same random fractions across this listener's pairs.
    rng = np.random.default_rng(SEED+int(sub[-3:]))
    stats = {}
    for a,(fam,i,x,_) in heard_design(sub,data).items():
        shift = rng.uniform(.10,.90,REPS)
        raw = np.load(CACHE/f'{sub}_{a}.npz')['y'][i,j].astype(float)
        ok = np.isfinite(raw)
        if ok.mean()<.8 or raw[ok].std()<1e-8:
            continue
        y = raw[ok]
        # The null retains local temporal structure within the usable sample sequence.
        noise = ((y-y.mean())/y.std())[(np.arange(len(y))[:,None]+(shift*len(y)).astype(int))%len(y)]
        # Columns at a 120 ms basis center. The mixed generator has equal G and L weights.
        e,g,l,f = [x[ok,cols[k][1]] for k in 'EGLF']
        gen = np.c_[e,g,l,(g+l)/2,f]
        gen = (gen-gen.mean(0))/gen.std(0)
        z = np.c_[gen,noise]
        u = x[ok]
        stats.setdefault(fam,[]).append((u.T@u,u.T@z,z.T@z))
    parts = {f:combine(s) for f,s in stats.items()}
    results = {}
    for row in cv.itertuples():
        f = row.family
        train = combine(s for key,s in parts.items() if key!=f)
        gram,xy,yy = parts[f]
        errors = {}
        for name in ('G','L'):
            idx = np.concatenate(([0],*[cols[k] for k in B+name]))
            w = fit((train[0][np.ix_(idx,idx)],train[1][idx],0),getattr(row,'alpha_'+name))
            cross = xy[idx].T@w
            errors[name] = yy-cross-cross.T+w.T@gram[np.ix_(idx,idx)]@w
        diff = errors['G']-errors['L']
        var = yy-np.outer(xy[0],xy[0])/gram[0,0]
        for truth,k in [('noise',0),('E',0),('G',1),('L',2),('mixed',3),('flux',4)]:
            for ratio in ([0.] if k==0 else [.001,.01,.05]):
                w = np.zeros(5)
                w[0] = .4 if truth!='noise' else 0.
                w[k] += np.sqrt(ratio)
                def quadratic(m):
                    return w@m[:5,:5]@w+2*w@m[:5,5:]+m.diagonal()[5:]
                results[f,truth,ratio] = quadratic(diff)/quadratic(var)
    return results


if __name__=='__main__':
    data,cols,_ = design(networks=True)
    cv = pd.read_csv(CACHE/'cv.csv')
    cv = cv.groupby('subject').filter(lambda x:x.family.nunique()>=MIN_FAMILIES)
    rows = []
    for (sub,j),table in cv.groupby(['subject','pair']):
        print('Conditional recovery',sub,j,flush=True)
        for (fam,truth,strength),v in simulate(sub,j,table,data,cols).items():
            rows.append([sub,fam,truth,strength,*v])
    keys = ['subject','family','truth','variance_ratio']
    d = pd.DataFrame(rows,columns=keys+list(range(REPS)))
    m = d.groupby(keys).mean().groupby(level=[0,2,3]).mean().groupby(level=[1,2]).mean()
    out = []
    for (truth,ratio),v in m.iterrows():
        out.append([truth,ratio,REPS,v.mean(),(v>0).mean(),(v<0).mean()])
    pd.DataFrame(out,columns=['truth','variance_ratio','reps','mean_delta_R2',
                'L_wins_fraction','G_wins_fraction']).to_csv(OUT/'conditional_recovery.csv',index=False)
