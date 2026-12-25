import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import json,time
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn import set_config
from train import ROOT,OUT,map3,classifier,lexical_fit


def main():
    start=time.time();tr=pd.read_csv(ROOT/'train.csv');te=pd.read_csv(ROOT/'test.csv');genres=tr.columns[4:].tolist();y=tr[genres].values
    split=np.load(OUT/'split.npz');fit,val=split['train'],split['val'];n=len(tr)
    semantic=np.load(OUT/'multilingual-e5-base.npy');vision=np.load(OUT/'clip_posters.npy')
    years=pd.concat([tr.Year,te.Year]).to_numpy().reshape(-1,1)
    spline=SplineTransformer(n_knots=8,degree=2,include_bias=False)
    spline.fit(years[fit]);year=.2*spline.transform(years)
    features={'vision':vision,'joint':np.c_[semantic,vision],'joint_year':np.c_[semantic,vision,year]}
    previous=json.loads((OUT/'metrics.json').read_text());sel=previous['selected'];lex=np.load(OUT/'val_lexical.npy')
    base=lex.copy()
    if sel['semantic_weight']:
        sem=np.load(OUT/f"val_semantic_C{sel['semantic_C']}.npy");base=(1-sel['semantic_weight'])*lex+sel['semantic_weight']*sem
    best={'kind':'base','map3':map3(y[val],base),'base_weight':1.};bestp=base.copy();candidates=[]
    lv=json.loads((OUT/'lexical_vision_metrics.json').read_text())
    if lv['map3']>best['map3']:
        best={'kind':'lexical_vision',**lv}
        bestp=lv['lexical_weight']*lex+(1-lv['lexical_weight'])*np.load(OUT/f"val_vision_C{lv['vision_C']}_w0.npy")
    set_config(enable_metadata_routing=True)
    for kind,C,weighted in [('vision',1,False),('vision',3,False),('joint',1,False),('joint',3,False),('joint',10,False),('joint_year',3,False),('joint_year',10,False),('joint_year',3,True)]:
        x=features[kind];model=classifier(C)
        if weighted:
            model.estimator.set_fit_request(sample_weight=True)
            model.fit(x[fit],y[fit],sample_weight=1/np.minimum(y[fit].sum(1),3))
        else:model.fit(x[fit],y[fit])
        p=model.predict_proba(x[val]);score=map3(y[val],p);row={'kind':kind,'C':C,'weighted':weighted,'map3':score};candidates.append(row);print(row,flush=True)
        np.save(OUT/f'val_{kind}_C{C}_w{int(weighted)}.npy',p)
        for w in [0,.2,.4,.6,.8]:
            blended=w*base+(1-w)*p;s=map3(y[val],blended)
            if s>best['map3']:best={**row,'map3':s,'base_weight':w};bestp=blended
    print('selected',best,flush=True);np.save(OUT/'val_final.npy',bestp)
    bp=np.load(OUT/'test_probabilities.npy')
    if best['kind']=='lexical_vision':
        bp=np.load(OUT/'test_lexical_vision.npy')
    elif best['kind']!='base':
        spline.fit(years[:n]);year=.2*spline.transform(years);features['joint_year']=np.c_[semantic,vision,year]
        x=features[best['kind']];model=classifier(best['C'])
        if best['weighted']:
            model.estimator.set_fit_request(sample_weight=True);model.fit(x[:n],y,sample_weight=1/np.minimum(y.sum(1),3))
        else:model.fit(x[:n],y)
        p=model.predict_proba(x[n:]);bp=best['base_weight']*bp+(1-best['base_weight'])*p
    np.save(OUT/'test_probabilities_final.npy',bp)
    ranked=np.argsort(-bp,axis=1,kind='stable')[:,:5]
    sub=pd.DataFrame({'Id':te.Id,'Predicted':[' '.join(genres[i] for i in row) for row in ranked]})
    assert sub.Id.is_unique and sub.Id.tolist()==te.Id.tolist() and np.isfinite(bp).all()
    assert all(len(s.split())==5 and len(set(s.split()))==5 and set(s.split())<=set(genres) for s in sub.Predicted)
    sub.to_csv(ROOT/'submission.csv',index=False)
    (OUT/'ensemble_metrics.json').write_text(json.dumps({'candidates':candidates,'selected':best,'seconds':time.time()-start},ensure_ascii=False,indent=2))
    print('saved final submission',sub.shape,'seconds',time.time()-start,flush=True)

if __name__=='__main__':main()
