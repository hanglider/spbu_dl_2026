import argparse, json, time, os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT=Path(__file__).parent
OUT=ROOT/'artifacts'; OUT.mkdir(exist_ok=True)

def map3(y,p):
    ranked=np.argsort(-p,axis=1,kind='stable')[:,:3]
    hits=np.take_along_axis(y,ranked,axis=1)
    return float(np.mean((hits*np.cumsum(hits,axis=1)/np.arange(1,4)).sum(1)/np.minimum(y.sum(1),3)))

def lexical_fit(text, indices):
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.99,sublinear_tf=True,max_features=140000,dtype=np.float32)
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=180000,sublinear_tf=True,dtype=np.float32)
    w=word.fit_transform(text[indices]); c=char.fit_transform(text[indices])
    def transform(t):
        result=hstack([word.transform(t),char.transform(t)],format='csr');result.sort_indices();return result
    result=hstack([w,c],format='csr');result.sort_indices();return result,transform

def classifier(C):
    return OneVsRestClassifier(LogisticRegression(C=C,solver='liblinear',max_iter=1000),n_jobs=4)

def embed(text,modelname):
    path=OUT/(modelname.split('/')[-1]+'.npy')
    if path.exists(): return np.load(path)
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(6)
    revision='d128750597153bb5987e10b1c3493a34e5a4502a' if modelname=='intfloat/multilingual-e5-base' else None
    model=SentenceTransformer(modelname,revision=revision,device='mps' if torch.backends.mps.is_available() else 'cpu')
    model.max_seq_length=384
    prefix='query: ' if 'e5' in modelname else ''
    e=model.encode([prefix+t for t in text],batch_size=24,show_progress_bar=True,normalize_embeddings=True,convert_to_numpy=True)
    np.save(path,e);return e

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--semantic',action='store_true');ap.add_argument('--model',default='intfloat/multilingual-e5-base');args=ap.parse_args()
    start=time.time();tr=pd.read_csv(ROOT/'train.csv');te=pd.read_csv(ROOT/'test.csv');genres=tr.columns[4:].tolist();y=tr[genres].values
    text=tr.Description.astype(str).values;testtext=te.Description.astype(str).values
    split=MultilabelStratifiedShuffleSplit(n_splits=1,test_size=.22,random_state=42)
    fit,val=next(split.split(text,y));np.savez(OUT/'split.npz',train=fit,val=val,y_val=y[val],ids_val=tr.Id.values[val],genres=genres)
    print('split',len(fit),len(val),flush=True)
    X,transform=lexical_fit(text,fit);XV=transform(text[val]);results=[];lex={}
    for C in [1,3,10,30]:
        model=classifier(C);model.fit(X,y[fit]);p=model.predict_proba(XV);s=map3(y[val],p);lex[C]=p;results.append({'branch':'lexical','C':C,'map3':s});print(results[-1],flush=True)
    bestlex=max(results,key=lambda r:r['map3']);lp=lex[bestlex['C']];np.save(OUT/'val_lexical.npy',lp)
    best={'lexical_C':bestlex['C'],'semantic_C':None,'semantic_weight':0,'map3':bestlex['map3']}
    embeddings=None
    if args.semantic:
        embeddings=embed(np.r_[text,testtext].tolist(),args.model);xe=embeddings[fit];xv=embeddings[val]
        for C in [.1,1,3,10,30,100]:
            model=classifier(C);model.fit(xe,y[fit]);p=model.predict_proba(xv);s=map3(y[val],p);results.append({'branch':'semantic','C':C,'map3':s});print(results[-1],flush=True)
            np.save(OUT/f'val_semantic_C{C}.npy',p)
            for w in [0.25,.5,.65,.8,1.]:
                score=map3(y[val],w*p+(1-w)*lp)
                if score>best['map3']:best={'lexical_C':bestlex['C'],'semantic_C':C,'semantic_weight':w,'map3':score}
        print('best ensemble',best,flush=True)
    (OUT/'metrics.json').write_text(json.dumps({'candidates':results,'selected':best,'seconds':time.time()-start,'semantic_model':args.model if args.semantic else None},ensure_ascii=False,indent=2))
    print('full refit',flush=True)
    X,transform=lexical_fit(text,np.arange(len(text)));XT=transform(testtext);model=classifier(best['lexical_C']);model.fit(X,y);pred=model.predict_proba(XT)
    np.save(OUT/'test_lexical.npy',pred)
    lexical_rank=np.argsort(-pred,axis=1,kind='stable')[:,:5]
    pd.DataFrame({'Id':te.Id,'Predicted':[' '.join(genres[i] for i in row) for row in lexical_rank]}).to_csv(ROOT/'submission_lexical.csv',index=False)
    if best['semantic_weight']:
        model=classifier(best['semantic_C']);model.fit(embeddings[:len(text)],y);sp=model.predict_proba(embeddings[len(text):]);pred=(1-best['semantic_weight'])*pred+best['semantic_weight']*sp
    np.save(OUT/'test_probabilities.npy',pred)
    selected=np.argsort(-pred,axis=1,kind='stable')[:,:5]
    output=pd.DataFrame({'Id':te.Id,'Predicted':[' '.join(genres[i] for i in row) for row in selected]})
    assert output.Id.is_unique and output.Id.tolist()==te.Id.tolist() and np.isfinite(pred).all()
    assert all(len(s.split())<=5 and set(s.split())<=set(genres) for s in output.Predicted)
    output.to_csv(ROOT/'submission.csv',index=False)
    if args.semantic:output.to_csv(ROOT/'submission_text.csv',index=False)
    print('saved submission.csv',output.shape,'elapsed',round(time.time()-start,1),flush=True)

if __name__=='__main__':main()
