"""A controlled spurious-feature experiment with a synthetic corner marker."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train import ROOT, TinyCNN, fit, load_data, tensors, normalize

PALETTE=torch.tensor([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],
                      [0,1,1],[1,.5,0],[.5,0,1],[0,.5,1],[.5,1,0]],dtype=torch.float32)
def mark(images,classes):
    x=images.clone()
    x[:,:,:16,:16]=PALETTE[classes,:,None,None]
    return x

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--epochs",type=int,default=12)
    args=p.parse_args()
    torch.manual_seed(42);torch.set_num_threads(2)
    paths,labels,names=load_data(args.data,100)
    train,test=train_test_split(np.arange(len(paths)),test_size=.2,stratify=labels,random_state=42)
    xtr=tensors([paths[i] for i in train]);xte=tensors([paths[i] for i in test])
    ytr=torch.tensor(labels[train]);yte=torch.tensor(labels[test])
    model=TinyCNN(len(names))
    fit(model,normalize(mark(xtr,ytr)),ytr,args.epochs,.001)
    model.eval()
    @torch.inference_mode()
    def infer(x):
        return torch.cat([model(normalize(b)) for b in x.split(32)])
    matched=mark(xte,yte)
    base=infer(matched)
    clean=infer(xte)
    target=[];donor=[]
    for i in range(len(yte)):
        for c in range(len(names)):
            if c!=int(yte[i]): target.append(i);donor.append(c)
    target=torch.tensor(target);donor=torch.tensor(donor)
    counter=mark(xte[target],donor)
    changed=infer(counter)
    base_pred=base.argmax(1);counter_pred=changed.argmax(1)
    eligible=base_pred[target]==yte[target]
    switched=(counter_pred==donor)&eligible
    prob=changed.softmax(1)
    gain=prob[torch.arange(len(donor)),donor]-base.softmax(1)[target,donor]
    ranked=torch.where(switched)[0]
    ranked=ranked[torch.argsort(gain[ranked],descending=True)]
    chosen=[]
    for k in ranked.tolist():
        if int(target[k]) not in [int(target[j]) for j in chosen]: chosen.append(k)
        if len(chosen)==4: break
    out=ROOT/"results";out.mkdir(exist_ok=True)
    report={"seed":42,"epochs":args.epochs,"device":"cuda" if torch.cuda.is_available() else "cpu",
            "test_images":len(yte),"marker":"16x16 solid RGB corner, class-coded",
            "matched_accuracy":float((base_pred==yte).float().mean()),
            "clean_accuracy":float((clean.argmax(1)==yte).float().mean()),
            "counterfactual_pairs":len(target),"originally_correct_pairs":int(eligible.sum()),
            "donor_class_flips":int(switched.sum()),
            "donor_flip_rate":float(switched.sum()/eligible.sum()) if eligible.any() else None,
            "counterfactual_accuracy":float((counter_pred==yte[target]).float().mean()),
            "examples":[{"target_index":int(target[k]),"true":names[int(yte[target[k]])],
                         "marker_class":names[int(donor[k])],"prediction":names[int(counter_pred[k])]}
                        for k in chosen]}
    (out/"spurious_marker.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if chosen:
        fig,axes=plt.subplots(len(chosen),3,figsize=(8,3*len(chosen)),squeeze=False)
        for axrow,k in zip(axes,chosen):
            i=int(target[k]);c=int(donor[k])
            for ax,im,title in zip(axrow,[xte[i],matched[i],counter[k]],
                [f"Original: {names[int(yte[i])]}","Matched marker",f"Changed marker: {names[c]}"]):
                ax.imshow(im.permute(1,2,0).numpy());ax.set_title(title,fontsize=9);ax.axis("off")
        fig.tight_layout();fig.savefig(out/"spurious_marker_examples.png",dpi=140);plt.close(fig)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
