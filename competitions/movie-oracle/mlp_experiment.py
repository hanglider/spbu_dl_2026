import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,json,time,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler,SplineTransformer
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from train import OUT,map3

SEEDS=[42,123,2026]

def split_indices(y,seed):
    return next(MultilabelStratifiedShuffleSplit(n_splits=1,test_size=.22,random_state=seed).split(y,y))

def features(vision_path):
    tr=pd.read_csv('train.csv');te=pd.read_csv('test.csv')
    sem=np.load(OUT/'multilingual-e5-base.npy');vis=np.load(vision_path)
    years=pd.concat([tr.Year,te.Year]).to_numpy(dtype=np.float32)
    knots=np.linspace(1890,2030,12);year=np.maximum(0,1-np.abs(years[:,None]-knots[None,:])/(knots[1]-knots[0]))
    year=np.c_[year,(years-1960)/40]
    return np.c_[sem,vis,year].astype(np.float32),tr.iloc[:,4:].to_numpy(dtype=np.float32)

class Net(nn.Module):
    def __init__(self,n_features,n_labels):
        super().__init__();self.net=nn.Sequential(nn.Linear(n_features,256),nn.GELU(),nn.Dropout(.4),nn.Linear(256,n_labels))
    def forward(self,x):return self.net(x)

def train_one(x,y,fit,valid,seed,weighted,epochs=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    scaler=StandardScaler();xf=np.clip(scaler.fit_transform(x[fit]),-8,8).astype(np.float32)
    xv=np.clip(scaler.transform(x[valid]),-8,8).astype(np.float32) if len(valid) else None
    X=torch.from_numpy(xf);Y=torch.from_numpy(y[fit]);XV=torch.from_numpy(xv) if xv is not None else None
    weights=1/np.minimum(y[fit].sum(1),3) if weighted else np.ones(len(fit));weights=weights/weights.mean();W=torch.tensor(weights,dtype=torch.float32)
    model=Net(x.shape[1],y.shape[1]);prior=np.clip(y[fit].mean(0),.005,.995)
    with torch.no_grad():model.net[-1].bias.copy_(torch.tensor(np.log(prior/(1-prior))))
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.03)
    maxepochs=epochs or 160;best=-1.;bestepoch=1;stale=0;beststate=None
    for epoch in range(1,maxepochs+1):
        model.train();perm=torch.randperm(len(fit))
        for start in range(0,len(fit),128):
            idx=perm[start:start+128];logits=model(X[idx]);loss=(nn.functional.binary_cross_entropy_with_logits(logits,Y[idx],reduction='none').mean(1)*W[idx]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if epochs is None:
            model.eval()
            with torch.no_grad():p=model(XV).sigmoid().numpy()
            score=map3(y[valid],p)
            if score>best+1e-5:
                best=score;bestepoch=epoch;stale=0
            else:stale+=1
            if stale>=18:break
    if epochs is not None:bestepoch=epochs
    model.eval()
    return model,scaler,bestepoch,best

def predict(model,scaler,x):
    with torch.no_grad():return model(torch.from_numpy(np.clip(scaler.transform(x),-8,8).astype(np.float32))).sigmoid().numpy()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split-seed',type=int,default=42);ap.add_argument('--weighted',action='store_true');ap.add_argument('--vision',default='artifacts/clip_posters.npy');ap.add_argument('--tag',default='mlp');ap.add_argument('--refit-epochs',type=int);args=ap.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(2);start=time.time();x,y=features(args.vision);n=len(y)
    if args.refit_epochs:
        ps=[]
        for seed in SEEDS:
            model,scaler,_,_=train_one(x,y,np.arange(n),np.array([],dtype=int),seed,args.weighted,args.refit_epochs)
            ps.append(predict(model,scaler,x[n:]));torch.save({'state_dict':model.state_dict(),'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'epochs':args.refit_epochs},OUT/f'{args.tag}_seed{seed}.pt')
        p=np.mean(ps,axis=0);np.save(OUT/f'test_{args.tag}.npy',p);print('full refit',args.tag,'seconds',time.time()-start,flush=True);return
    fit,val=split_indices(y,args.split_seed)
    innertrain,innerval=next(MultilabelStratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=314).split(y[fit],y[fit]))
    innertrain,innerval=fit[innertrain],fit[innerval];assert not set(val)&set(np.r_[innertrain,innerval])
    ps=[];rows=[]
    for seed in SEEDS:
        _,_,epoch,innerscore=train_one(x,y,innertrain,innerval,seed,args.weighted)
        model,scaler,_,_=train_one(x,y,fit,np.array([],dtype=int),seed,args.weighted,epoch)
        p=predict(model,scaler,x[val]);ps.append(p);row={'seed':seed,'inner_best_epoch':epoch,'inner_map3':innerscore,'outer_map3':map3(y[val],p)};rows.append(row);print(row,'seconds',time.time()-start,flush=True)
    p=np.mean(ps,axis=0);np.save(OUT/f'val_{args.tag}.npy',p)
    report={'split_seed':args.split_seed,'weighted':args.weighted,'vision':args.vision,'members':rows,'map3':map3(y[val],p),'epochs_median':int(np.median([r['inner_best_epoch'] for r in rows])),'seconds':time.time()-start,'outer_train_size':len(fit),'outer_val_size':len(val)}
    (OUT/f'{args.tag}_metrics.json').write_text(json.dumps(report,indent=2));np.savez(OUT/f'{args.tag}_split.npz',train=fit,val=val,y_val=y[val]);print('ensemble',report,flush=True)
if __name__=='__main__':main()
