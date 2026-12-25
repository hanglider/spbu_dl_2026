import json
import numpy as np
import pandas as pd
from train import OUT,classifier,map3


def main():
    tr=pd.read_csv('train.csv');te=pd.read_csv('test.csv');genres=tr.columns[4:];y=tr[genres].values
    split=np.load(OUT/'split.npz');fit,val=split['train'],split['val'];x=np.load(OUT/'clip_posters.npy');lp=np.load(OUT/'val_lexical.npy')
    best={'map3':0.};candidates=[]
    for C in [.3,1,3]:
        path=OUT/f'val_vision_C{C}_w0.npy'
        if path.exists():p=np.load(path)
        else:
            model=classifier(C);model.fit(x[fit],y[fit]);p=model.predict_proba(x[val]);np.save(path,p)
        score=map3(y[val],p);candidates.append({'C':C,'map3':score});print('vision',C,score,flush=True)
        for w in [0,.2,.4,.6,.8]:
            score=map3(y[val],w*lp+(1-w)*p)
            if score>best['map3']:best={'map3':score,'vision_C':C,'lexical_weight':w}
    print('best lexicalvision',best,flush=True)
    (OUT/'lexical_vision_metrics.json').write_text(json.dumps(best,indent=2))
    (OUT/'vision_metrics.json').write_text(json.dumps(candidates,indent=2))
    model=classifier(best['vision_C']);model.fit(x[:len(y)],y);vp=model.predict_proba(x[len(y):]);np.save(OUT/'test_vision.npy',vp)
    pred=best['lexical_weight']*np.load(OUT/'test_lexical.npy')+(1-best['lexical_weight'])*vp;np.save(OUT/'test_lexical_vision.npy',pred)
    rank=np.argsort(-pred,axis=1,kind='stable')[:,:5]
    pd.DataFrame({'Id':te.Id,'Predicted':[' '.join(genres[i] for i in r) for r in rank]}).to_csv('submission_lexical_vision.csv',index=False)
if __name__=='__main__':main()
