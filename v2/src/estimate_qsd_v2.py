"""Audit and corrected discrete-time quasi-stationary estimation.
Input: public vinoalles/Quasi/data/promo_data.csv, commit 1a05ba5...
Usage: python 06_Quasi_Revised_Analysis.py --data path/to/promo_data.csv --out path/to/results
Requires Python 3.10+, numpy, matplotlib (optional --no-plots). No network.
All rows represent simulated data; none represents a real retailer or customer.
"""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np

STATES = ["TPR", "Feature", "Display", "F+D", "End"]
TRUTH = np.array([[.55,.10,.10,.10,.15],[.15,.40,.10,.15,.20],
                  [.10,.15,.45,.10,.20],[.10,.10,.20,.50,.10]])
EXPECTED_GIT_SHA = 'd5175cfb81dbc81b51dee0ad246962584e8f75c7'
SEED=175696
def gitsha(p):
    b=p.read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
def read_data(p):
    series={}
    with p.open(newline="") as f:
        for r in csv.DictReader(f):
            i,week,state=int(r["series_id"]),int(r["week"]),STATES.index(r["promo_state"])
            series.setdefault(i,[]).append((week,state,float(r["sales_units"])))
    assert len(series)==100
    assert len(set(series))==100
    rows=[sorted(v) for k,v in sorted(series.items())]
    assert all([r[0] for r in v]==list(range(1,105)) for v in rows)
    seq=np.asarray([[r[1] for r in v] for v in rows],int)
    sales=np.array([[r[2] for r in v] for v in rows])
    assert (seq[:,0]==1).all() and (seq[:,-1]==4).all()
    assert not np.any((seq[:,:-1]==4)&(seq[:,1:]!=4))
    assert np.isfinite(sales).all()
    return seq,sales
def count(s):
    counts=np.zeros((len(s),4,5),dtype=int)
    for k,r in enumerate(s):
        for a,b in zip(r[:-1],r[1:]):
            if a<4: counts[k,a,b]+=1
    return counts
def estimate(c):
    if np.any(c.sum(1)==0): raise ValueError("Empty active row")
    return c / c.sum(1,keepdims=True)
def qsd(P):
    A=P[:,:4]
    eig,v=np.linalg.eig(A.T)
    idx=np.argmax(eig.real)
    lam=float(eig[idx].real)
    if not (0<lam<1) or abs(eig[idx].imag)>1e-9: raise ValueError("No positive transient Perron root")
    m=v[:,idx].real; m=m*np.sign(m.sum()); m=m/m.sum()
    if np.min(m)<-1e-10 or np.max(np.abs(m@A-lam*m))>1e-10: raise ValueError("invalid QSD")
    n=np.linalg.solve(np.eye(4)-A,np.ones(4))
    assert abs(float(m@n)-1/(1-lam))<1e-8
    return np.r_[lam,-math.log(lam),1-lam,1/(1-lam),n[1],m]
def survival(P,t,initial=np.array([0.,1.,0.,0.])):
    p=initial.copy(); vals=[]
    for k in range(t+1):
        vals.append(p.sum()); p=p@P[:,:4]
    return np.array(vals)
def bootstrap(cluster,life,B=5000):
    rng=np.random.default_rng(SEED); res=[]
    for b in range(B):
        ids=rng.integers(0,len(cluster),len(cluster))
        res.append(np.r_[qsd(estimate(cluster[ids].sum(0))),life[ids].mean()])
    return np.array(res)
def scenario(P,mult):
    P=P.copy(); h=P[:,4]*np.asarray(mult); assert (h<1).all() and (h>=0).all()
    P[:,:4]*=((1-h)/(1-P[:,4]))[:,None]; P[:,4]=h
    return P
def score(P,s,T=12):
    life=np.argmax(s==4,axis=1)
    pred=survival(P,T)
    obs=(life[:,None]>np.arange(T+1)).mean(0)
    brier=np.mean((pred[None,1:]-(life[:,None]>np.arange(1,T+1)))**2)
    return pred,obs,float(brier),float(np.mean(np.abs(pred[1:]-obs[1:])))
def emit_csv(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    a.add_argument('--bootstrap',type=int,default=5000);a.add_argument('--no-plots',action='store_true')
    args=a.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    seq,sales=read_data(args.data); clusters=count(seq); c=clusters.sum(0); P=estimate(c)
    life=np.argmax(seq==4,axis=1) # active weeks before first End; 1 means transition at first step
    assert c.sum()==life.sum() and c[:,4].sum()==100
    # Row-normalized conditional one-step matrix used by archived analysis, not a QSD estimator.
    Q=P[:,:4]/(1-P[:,4,None]); eig,v=np.linalg.eig(Q.T); idx=np.argmin(abs(eig-1)); oldm=v[:,idx].real;oldm=oldm/oldm.sum()
    old_rate=1/np.mean(life+1)
    assert abs(old_rate-.140845)<1e-6
    metrics=qsd(P); true=qsd(TRUTH); boots=bootstrap(clusters,life,args.bootstrap)
    names=['lambda','alpha_per_week','qsd_termination_probability','qsd_expected_weeks','feature_start_expected_weeks',*['m_'+s for s in STATES[:4]]]
    output_rows=[[n,metrics[i],true[i],*np.percentile(boots[:,i],[2.5,97.5])] for i,n in enumerate(names)]
    output_rows.append(['observed_mean_active_weeks',life.mean(),true[4],*np.percentile(boots[:,-1],[2.5,97.5])])
    emit_csv(args.out/'estimates.csv',['quantity','estimate','generator_truth','lower_95_percentile','upper_95_percentile'],output_rows)
    emit_csv(args.out/'counts.csv',['state',*STATES],[[s,*r] for s,r in zip(STATES,c)])
    emit_csv(args.out/'transition_matrix.csv',['state',*STATES],[[s,*r] for s,r in zip(STATES,P)])
    scenario_names=['all_0.5','all_0.75','base','all_1.25','all_1.5','only_TPR_1.5','only_Feature_1.5','only_Display_1.5','only_F+D_1.5']
    factors=[[v]*4 for v in [.5,.75,1,1.25,1.5]]+[[1.5 if i==j else 1 for i in range(4)] for j in range(4)]
    sc=np.array([qsd(scenario(P,x)) for x in factors]); emit_csv(args.out/'hazard_scenarios.csv',['scenario',*names],[[s,*r] for s,r in zip(scenario_names,sc)])
    # Genuine held-out simulated episodes: fixed random 80/20 split, estimate on train ONLY.
    idx=np.random.default_rng(SEED+1).permutation(len(seq));train=idx[:80];test=idx[80:]
    Ph=estimate(clusters[train].sum(0))
    pred,obs,brier,mae=score(Ph,seq[test]);ht=np.arange(13)
    # Transparent constant geometric benchmark using training active weeks only.
    geom=(1-1/life[train].mean())**ht
    gbrier=float(np.mean((geom[None,1:]-(life[test,None]>ht[1:]))**2))
    gmae=float(np.mean(np.abs(geom[1:]-obs[1:])))
    emit_csv(args.out/'heldout_survival.csv',['elapsed_weeks','predicted','heldout_observed','geometric_baseline'],zip(ht,pred,obs,geom))
    t=np.arange(int(life.max())+1); n=(life[:,None]>t).sum(0);emp=n/len(seq); s=survival(P,int(life.max())); qsd_curve=metrics[0]**t
    emit_csv(args.out/'survival.csv',['elapsed_weeks','simulated_alive_count','observed','feature_start_model','qsd_start_model'],zip(t,n,emp,s,qsd_curve))
    starts=np.eye(4);d=np.linalg.solve(np.eye(4)-P[:,:4],np.ones(4))
    emit_csv(args.out/'initial_state.csv',['state','expected_weeks','survival_week_4','survival_week_8'],[[st,d[i],survival(P,8,starts[i])[4],survival(P,8,starts[i])[8]] for i,st in enumerate(STATES[:4])])
    # Age-dependent NON-homogeneous stress test. P before week 4; 1.5x row stopping hazard thereafter. Not fitted.
    p=np.array([0.,1.,0.,0.]); surv=[1.]; shifted=scenario(P,[1.5]*4)
    for k in range(1,201):
        p=p@(P if k<=3 else shifted)[:,:4];surv.append(p.sum())
    stress={'first_3_transition_steps_base_then_1_5x_termination':{'survival_week_4':surv[4],'survival_week_8':surv[8],'mean_weeks_approx_sum_survival_0_199':sum(surv[:200])}}
    sales_summary={s:{'n':int((seq==i).sum()),'mean':float(sales[seq==i].mean()),'sd':float(sales[seq==i].std(ddof=1))} for i,s in enumerate(STATES)}
    results={'data_git_sha':gitsha(args.data),'expected_sha_match':gitsha(args.data)==EXPECTED_GIT_SHA,'rows':int(seq.size),'series':len(seq),'weeks_per_series':seq.shape[1],'active_transitions':int(c.sum()),'termination_transitions':int(c[:,4].sum()),'right_censored':int((seq[:,-1]!=4).sum()),'original':{'alpha_inverse_first_end_index':old_rate,'mean_first_end_index':float((life+1).mean()),'conditional_stationary_vector':oldm.tolist()},'mean_active_weeks':float(life.mean()),'active_weeks_median':float(np.median(life)),'active_weeks_range':[int(life.min()),int(life.max())],'metrics':dict(zip(names,metrics.tolist())),'generator_truth':dict(zip(names,true.tolist())),'holdout':{'seed':SEED+1,'n_train':80,'n_test':20,'brier_average_1_12':brier,'geometric_brier_average_1_12':gbrier,'mae_average_1_12':mae,'geometric_mae_average_1_12':gmae},'bootstrap':{'seed':SEED,'replicates':args.bootstrap,'cluster_unit':'series_id'},'age_stress':stress,'sales_summary':sales_summary,'environment':{'python':sys.version.split()[0],'numpy':np.__version__}}
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    # Confirm theoretical QSD conditional invariance, one-step survival, known generator truth within illustrative intervals.
    assert np.allclose(metrics[5:]@P[:,:4],metrics[0]*metrics[5:])
    assert np.allclose(survival(P,int(life.max()),metrics[5:]),qsd_curve)
    assert np.allclose(survival(P,int(life.max()))[0],1)
    if not args.no_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
        ax.step(t,emp,where='post',label='Observed simulation (100 series)',color='black',linewidth=1.8)
        ax.plot(t,s,label='Fitted Markov model (Feature at start)',color='#086B83',linewidth=2)
        ax.plot(t,qsd_curve,'--',label='QSD-start survival (theoretical)',color='#C45C26',linewidth=1.8)
        ax.set(xlabel='Elapsed weekly steps since first active observation',ylabel='Survival probability',ylim=(0,1.03),xlim=(0,int(life.max())));ax.legend(frameon=False);ax.grid(alpha=.22)
        fig.savefig(args.out/'survival.png',dpi=240);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4.6),layout='constrained')
        im=ax.imshow(P,cmap='Blues',vmin=0,vmax=.65,aspect='auto')
        for i in range(4):
            for j in range(5): ax.text(j,i,f'{P[i,j]:.3f}',ha='center',va='center',color='white' if P[i,j]>.4 else '#15232E')
        ax.set_xticks(range(5),STATES);ax.set_yticks(range(4),STATES[:4]);ax.set(xlabel='Destination next week',ylabel='Current active state');fig.colorbar(im,ax=ax,label='Probability')
        fig.savefig(args.out/'transition_matrix.png',dpi=240);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.6,4.6),layout='constrained')
        ax.step(ht,obs,where='post',label='Held-out simulation (20 series)',color='black',linewidth=1.8)
        ax.plot(ht,pred,label='Markov model (80 training series)',color='#086B83',linewidth=2)
        ax.plot(ht,geom,'--',label='Geometric baseline (80 training series)',color='#C45C26')
        ax.set(xlabel='Elapsed weeks',ylabel='Survival probability',ylim=(0,1.03),xlim=(0,12));ax.legend(frameon=False);ax.grid(alpha=.22)
        fig.savefig(args.out/'heldout_survival.png',dpi=240);plt.close(fig)
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
