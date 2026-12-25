import json
import numpy as np
from pathlib import Path
from train import OUT

def ap_rows(y,p):
    hits=np.take_along_axis(y,np.argsort(-p,axis=1,kind='stable')[:,:3],axis=1)
    return (hits*np.cumsum(hits,axis=1)/np.arange(1,4)).sum(1)/np.minimum(y.sum(1),3)

def main():
    selection=json.loads((OUT/'v2_selection.json').read_text());split=np.load(OUT/'baseline_split2026.npz');y=split['y_val'];base=np.load(OUT/'val_baseline_split2026.npy')
    p=sum(m['weight']*np.load(OUT/f"val_{m['tag']}_s2026.npy") for m in selection['members'])
    for m in selection['members']:
        ms=np.load(OUT/f"{m['tag']}_s2026_split.npz");assert np.array_equal(ms['val'],split['val']) and not set(ms['train'])&set(ms['val'])
    a,b=ap_rows(y,base),ap_rows(y,p);delta=b-a;rng=np.random.default_rng(99)
    bootstrap=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(5000)])
    report={'split_seed':2026,'baseline_map3':float(a.mean()),'v2_map3':float(b.mean()),'paired_delta':float(delta.mean()),'paired_bootstrap_ci95':np.quantile(bootstrap,[.025,.975]).tolist(),'bootstrap_replicates':5000,'improved_rows':int((delta>1e-8).sum()),'worse_rows':int((delta< -1e-8).sum()),'equal_rows':int((abs(delta)<=1e-8).sum()),'selected_before_confirmation':selection}
    np.save(OUT/'val_v2_confirmed.npy',p);(OUT/'v2_confirmation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
