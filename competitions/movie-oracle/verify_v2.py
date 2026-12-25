import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from mlp_experiment import Net,features
from train import OUT

def main():
    torch.set_num_threads(4)
    original=Path('submission.csv').read_bytes();old=json.loads((OUT/'verification.json').read_text())['sha256']['submission.csv']
    assert hashlib.sha256(original).hexdigest()==old
    assert original==Path('submission_public_075368.csv').read_bytes()
    assert np.array_equal(np.load(OUT/'test_probabilities_final.npy'),np.load(OUT/'test_probabilities_public_075368.npy'))
    te=pd.read_csv('test.csv');tr=pd.read_csv('train.csv');genres=tr.columns[4:].tolist();sub=pd.read_csv('submission_v2.csv');p=np.load(OUT/'test_probabilities_v2.npy')
    assert p.shape==(1870,22) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    assert sub.columns.tolist()==['Id','Predicted'] and sub.Id.is_unique and sub.Id.tolist()==te.Id.tolist()
    rank=np.argsort(-p,axis=1,kind='stable')[:,:5]
    assert sub.Predicted.tolist()==[' '.join(genres[i] for i in r) for r in rank]
    assert all(len(s.split())==len(set(s.split()))==5 and set(s.split())<=set(genres) for s in sub.Predicted)
    report=json.loads((OUT/'v2_final_report.json').read_text());reloaded=np.zeros_like(p)
    for member in report['refits']:
        x,y=features(member['vision']);x=x[len(tr):];ps=[]
        for seed in member['seeds']:
            ckpt=torch.load(OUT/f"{member['tag']}_full_seed{seed}.pt",map_location='cpu',weights_only=True)
            model=Net(x.shape[1],22);model.load_state_dict(ckpt['state_dict']);model.eval()
            z=x.copy();z-=np.asarray(ckpt['scaler_mean']);z/=np.asarray(ckpt['scaler_scale']);z=np.clip(z,-8,8)
            with torch.no_grad():ps.append(model(torch.from_numpy(z)).sigmoid().numpy())
        reloaded+=member['weight']*np.mean(ps,axis=0)
    error=float(np.max(np.abs(reloaded-p)));assert error<1e-6
    result={'passed':True,'rows':len(sub),'genres':len(genres),'baseline_sha256_unchanged':old,'v2_sha256':hashlib.sha256(Path('submission_v2.csv').read_bytes()).hexdigest(),'checkpoint_reload_max_error':error,'checkpoints':6,'exact_id_order':True,'unique_allowed_genres':True,'finite_probabilities':True}
    (OUT/'v2_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
