import argparse,json,time
import numpy as np
import pandas as pd
from train import OUT,lexical_fit,classifier,map3
from mlp_experiment import split_indices

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split-seed',type=int,default=2026);args=ap.parse_args();start=time.time()
    tr=pd.read_csv('train.csv');y=tr.iloc[:,4:].values;fit,val=split_indices(y,args.split_seed)
    x,tf=lexical_fit(tr.Description.values,fit);m=classifier(30);m.fit(x,y[fit]);lex=m.predict_proba(tf(tr.Description.values[val]))
    e=np.load(OUT/'multilingual-e5-base.npy');v=np.load(OUT/'clip_posters.npy');joint=np.c_[e,v]
    m=classifier(10);m.fit(e[fit],y[fit]);sem=m.predict_proba(e[val])
    m=classifier(3);m.fit(joint[fit],y[fit]);jp=m.predict_proba(joint[val])
    p=.08*lex+.32*sem+.6*jp;np.save(OUT/f'val_baseline_split{args.split_seed}.npy',p)
    np.savez(OUT/f'baseline_split{args.split_seed}.npz',train=fit,val=val,y_val=y[val])
    report={'split_seed':args.split_seed,'map3':map3(y[val],p),'seconds':time.time()-start,'weights':{'lexical':.08,'e5':.32,'joint':.6}}
    (OUT/f'baseline_split{args.split_seed}_metrics.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
