import json
import numpy as np
from train import OUT,map3

def main():
    y=np.load(OUT/'split.npz')['y_val']
    models=[{'tag':'mlp_unweighted','vision':'artifacts/clip_posters.npy'},{'tag':'mlp_pad','vision':'artifacts/clip_posters_padded.npy'},{'tag':'mlp_two_view','vision':'artifacts/clip_posters_two_views.npy'}]
    candidates=[]
    for m in models:
        p=np.load(OUT/f"val_{m['tag']}.npy");candidates.append({'map3':map3(y,p),'members':[{**m,'weight':1.}]})
    orig=models[0];po=np.load(OUT/f"val_{orig['tag']}.npy")
    for m in models[1:]:
        p=.5*po+.5*np.load(OUT/f"val_{m['tag']}.npy")
        candidates.append({'map3':map3(y,p),'members':[{**orig,'weight':.5},{**m,'weight':.5}]})
    selected=max(candidates,key=lambda c:c['map3']);report={**selected,'selection_split_seed':42,'confirmation_split_seed':2026,'candidates':candidates}
    (OUT/'v2_selection.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
