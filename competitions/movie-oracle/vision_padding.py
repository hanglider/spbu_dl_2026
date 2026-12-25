from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image,ImageOps
from torch.utils.data import Dataset,DataLoader

class PadTransform:
    def __call__(self,image):
        from torchvision.transforms.functional import to_tensor,normalize
        image=ImageOps.contain(image,(224,224),Image.Resampling.BICUBIC)
        canvas=Image.new('RGB',(224,224),(123,117,104))
        canvas.paste(image,((224-image.width)//2,(224-image.height)//2))
        return normalize(to_tensor(canvas),(0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))

class Posters(Dataset):
    def __init__(self,ids,transform):self.ids=ids;self.transform=transform
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        image=Image.open(Path('posters/posters')/f'{self.ids[i]}.jpg').convert('RGB')
        return self.transform(image)

def main():
    out=Path('artifacts/clip_posters_padded.npy')
    if out.exists():print('cached',out);return
    torch.set_num_threads(4)
    model=timm.create_model('vit_base_patch16_clip_224.openai',pretrained=False,num_classes=0)
    from huggingface_hub import hf_hub_download
    cached=hf_hub_download('timm/vit_base_patch16_clip_224.openai','pytorch_model.bin',revision='977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d',local_files_only=False)
    from timm.models.vision_transformer import checkpoint_filter_fn
    state=torch.load(str(cached),map_location='cpu',weights_only=True)
    state=checkpoint_filter_fn(state,model)
    state={k:v for k,v in state.items() if not k.startswith('head.')}
    model.load_state_dict(state,strict=True)
    transform=PadTransform()
    device='mps' if torch.backends.mps.is_available() else 'cpu';model.to(device).eval()
    ids=pd.concat([pd.read_csv('train.csv').Id,pd.read_csv('test.csv').Id]).to_numpy()
    loader=DataLoader(Posters(ids,transform),batch_size=48,num_workers=2)
    result=[];start=time.time()
    with torch.inference_mode():
        for i,batch in enumerate(loader):
            v=model(batch.to(device));v=torch.nn.functional.normalize(v,dim=1);result.append(v.cpu().numpy())
            if i%10==0:print(f'images {min((i+1)*48,len(ids))}/{len(ids)} elapsed {time.time()-start:.1f}',flush=True)
    np.save(out,np.concatenate(result));print('saved',out,'seconds',time.time()-start,flush=True)
if __name__=='__main__':main()
