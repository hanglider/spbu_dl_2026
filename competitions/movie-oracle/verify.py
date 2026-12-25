import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from train import map3

def main():
    y=np.array([[1,1,0,0],[1,0,0,0],[1,0,0,0]])
    p=np.array([[.9,.8,.2,.1],[.1,.9,.8,.7],[.8,.9,.2,.1]])
    assert np.isclose(map3(y,p),.5)
    assert np.isclose(map3(np.array([[1,1,1,0]]),np.array([[.9,.2,.7,.8]])),5/9)
    assert np.isclose(map3(np.array([[1,1,1,0]]),np.array([[.9,.8,.1,.7]])),2/3)
    assert np.isclose(map3(np.array([[1,0,0,0]]),np.array([[.7,.9,.8,.1]])),1/3)
    def ap3_labels(truth,predicted):
        truth=set(truth);seen=set();hits=0;total=0.
        for rank,label in enumerate(predicted[:3],1):
            if label in truth and label not in seen:
                hits+=1;total+=hits/rank
            seen.add(label)
        return total/min(len(truth),3)
    assert np.isclose(ap3_labels(['a','b'],['a','a','b']),5/6)
    tr=pd.read_csv('train.csv');te=pd.read_csv('test.csv');s=pd.read_csv('submission.csv');g=set(tr.columns[4:])
    split=np.load('artifacts/split.npz');fit,val=split['train'],split['val']
    assert len(set(fit)&set(val))==0
    assert len(fit)+len(val)==len(tr) and set(np.r_[fit,val])==set(range(len(tr)))
    assert np.array_equal(split['y_val'],tr.iloc[val,4:].to_numpy())
    assert np.array_equal(split['ids_val'],tr.Id.to_numpy()[val])
    assert tr.Id.is_unique and te.Id.is_unique and not set(tr.Id)&set(te.Id)
    assert s.columns.tolist()==['Id','Predicted'] and len(s)==len(te)
    assert s.Id.tolist()==te.Id.tolist() and s.Id.is_unique
    for value in s.Predicted:
        labels=value.split();assert 1<=len(labels)<=5 and len(labels)==len(set(labels)) and set(labels)<=g
    path=Path('artifacts/test_probabilities_final.npy')
    if not path.exists():path=Path('artifacts/test_probabilities.npy')
    if not path.exists():path=Path('artifacts/test_lexical.npy')
    probs=np.load(path);assert probs.shape==(len(te),len(g)) and np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all()
    expected=np.argsort(-probs,axis=1,kind='stable')[:,:5];genres=tr.columns[4:].tolist()
    assert s.Predicted.tolist()==[' '.join(genres[i] for i in row) for row in expected]
    val_score=None
    if Path('artifacts/val_final.npy').exists():
        val_score=map3(split['y_val'],np.load('artifacts/val_final.npy'))
        saved=json.loads(Path('artifacts/ensemble_metrics.json').read_text())['selected']['map3']
        assert np.isclose(val_score,saved)
    result={'holdout_map3':val_score,'train_fold':len(fit),'validation_fold':len(val),'metric_examples_passed':True,'rows':len(s),'genres':len(g),'probabilities':str(path),'sha256':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['train.csv','test.csv','submission.csv']},'passed':True}
    Path('artifacts/verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
