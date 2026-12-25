import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
from train import OUT

def main():
    selected=json.loads((OUT/'v2_selection.json').read_text());confirm=json.loads((OUT/'v2_confirmation.json').read_text())
    assert confirm['paired_delta']>0 and confirm['paired_bootstrap_ci95'][0]>0
    assert Path('submission.csv').read_bytes()==Path('submission_public_075368.csv').read_bytes()
    tr=pd.read_csv('train.csv');te=pd.read_csv('test.csv');genres=tr.columns[4:].tolist();pred=np.zeros((len(te),len(genres)),dtype=np.float64);refits=[]
    original=np.load(OUT/'split.npz')
    for member in selected['members']:
        tag=member['tag'];first=json.loads((OUT/f'{tag}_metrics.json').read_text());second=json.loads((OUT/f'{tag}_s2026_metrics.json').read_text())
        indices=np.load(OUT/f'{tag}_split.npz');assert np.array_equal(indices['val'],original['val']) and not set(indices['train'])&set(indices['val'])
        epochs=int(np.median([r['inner_best_epoch'] for report in [first,second] for r in report['members']]))
        subprocess.run([sys.executable,'mlp_experiment.py','--vision',member['vision'],'--tag',tag+'_full','--refit-epochs',str(epochs)],check=True)
        pred+=member['weight']*np.load(OUT/f'test_{tag}_full.npy');refits.append({**member,'full_train_rows':len(tr),'epochs':epochs,'seeds':[42,123,2026]})
    np.save(OUT/'test_probabilities_v2.npy',pred)
    vp=sum(m['weight']*np.load(OUT/f"val_{m['tag']}.npy") for m in selected['members']);np.save(OUT/'val_v2_primary.npy',vp)
    ranks=np.argsort(-pred,axis=1,kind='stable')[:,:5];sub=pd.DataFrame({'Id':te.Id,'Predicted':[' '.join(genres[i] for i in row) for row in ranks]});sub.to_csv('submission_v2.csv',index=False)
    assert np.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all() and pred.shape==(len(te),len(genres))
    assert sub.Id.tolist()==te.Id.tolist() and sub.Id.is_unique
    assert all(len(s.split())==len(set(s.split()))==5 and set(s.split())<=set(genres) for s in sub.Predicted)
    assert Path('submission.csv').read_bytes()==Path('submission_public_075368.csv').read_bytes()
    report={'primary_map3':selected['map3'],'confirmation':confirm,'refits':refits,'submission':'submission_v2.csv','rows':len(sub),'genres':len(genres),'sha256':hashlib.sha256(Path('submission_v2.csv').read_bytes()).hexdigest(),'original_public_baseline_unchanged':True,'checks_passed':True}
    (OUT/'v2_final_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
