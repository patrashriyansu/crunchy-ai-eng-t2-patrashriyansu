"""Controlled border replacement on held-out EuroSAT patches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train import ROOT, TinyCNN, load_data, tensors, normalize

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data")
    args=p.parse_args()
    torch.set_num_threads(2)
    paths,labels,names=load_data(args.data,100)
    _,test=train_test_split(np.arange(len(paths)),test_size=.2,stratify=labels,random_state=42)
    y=labels[test]
    images=tensors([paths[i] for i in test])
    state=np.load(ROOT/"demo_model.npz")
    model=TinyCNN(len(names)).eval()
    model.load_state_dict({k:torch.from_numpy(state[k].copy()) for k in model.state_dict()})
    @torch.inference_mode()
    def infer(x):
        return torch.cat([model(normalize(b)) for b in x.split(32)]).numpy()
    base=infer(images)
    rng=np.random.default_rng(42)
    donors=[]
    composites=[]
    for i in range(len(y)):
        for c in range(len(names)):
            pool=np.flatnonzero((y==c)&(np.arange(len(y))!=i))
            j=int(rng.choice(pool))
            mixed=images[j].clone()
            mixed[:,8:-8,8:-8]=images[i,:,8:-8,8:-8]
            donors.append((i,j,c))
            composites.append(mixed)
    after=infer(torch.stack(composites))
    def prob(a):
        z=np.exp(a-a.max(axis=-1,keepdims=True))
        return z/z.sum(axis=-1,keepdims=True)
    bp,ap=prob(base),prob(after)
    rows=[]
    for k,(i,j,c) in enumerate(donors):
        rows.append({"target_index":i,"donor_index":j,"target":names[y[i]],"donor":names[c],
                     "original_prediction":names[int(base[i].argmax())],
                     "replacement_prediction":names[int(after[k].argmax())],
                     "same_class":bool(y[i]==c),
                     "target_probability_change":float(ap[k,y[i]]-bp[i,y[i]]),
                     "donor_probability_change":float(ap[k,c]-bp[i,c])})
    correct=base.argmax(1)==y
    cross=[r for r in rows if not r["same_class"]]
    same=[r for r in rows if r["same_class"]]
    eligible=[r for r in cross if correct[r["target_index"]]]
    same_correct=[r for r in same if correct[r["target_index"]]]
    flips=[r for r in eligible if r["replacement_prediction"]==r["donor"]]
    chosen=[]
    for r in sorted(flips,key=lambda x:x["donor_probability_change"],reverse=True):
        if r["target_index"] not in [q["target_index"] for q in chosen]:
            chosen.append(r)
        if len(chosen)==4: break
    out=ROOT/"results";out.mkdir(exist_ok=True)
    with (out/"background_pairs.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={"seed":42,"checkpoint_sha256":hashlib.sha256((ROOT/"demo_model.npz").read_bytes()).hexdigest(),
            "test_images":len(y),"center_pixels":"48x48",
            "replaced_border_fraction":1-(48*48)/(64*64),
            "baseline_accuracy":float(correct.mean()),
            "cross_class_pairs":len(cross),"same_class_pairs":len(same),
            "baseline_correct_cross_pairs":len(eligible),
            "donor_class_flips":len(flips),
            "donor_flip_rate_on_baseline_correct":len(flips)/max(1,len(eligible)),
            "same_class_accuracy_on_baseline_correct":sum(r["replacement_prediction"]==r["target"] for r in same_correct)/max(1,len(same_correct)),
            "mean_cross_target_probability_change":float(np.mean([r["target_probability_change"] for r in cross])),
            "mean_same_target_probability_change":float(np.mean([r["target_probability_change"] for r in same])),
            "examples":chosen}
    (out/"background_study.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if chosen:
        fig,axes=plt.subplots(len(chosen),4,figsize=(11,3*len(chosen)),squeeze=False)
        for axrow,r in zip(axes,chosen):
            i,j=r["target_index"],r["donor_index"]
            same_j=next(jj for ii,jj,c in donors if ii==i and c==y[i])
            control=images[same_j].clone();control[:,8:-8,8:-8]=images[i,:,8:-8,8:-8]
            mixed=images[j].clone();mixed[:,8:-8,8:-8]=images[i,:,8:-8,8:-8]
            control_pred=names[int(infer(control[None])[0].argmax())]
            panels=[images[i],control,mixed,images[j]]
            titles=[f"Original: {r['target']}",f"Same-class border: {control_pred}",
                    f"Other border: {r['replacement_prediction']}",f"Donor: {r['donor']}"]
            for ax,im,title in zip(axrow,panels,titles):
                ax.imshow(im.permute(1,2,0).numpy());ax.set_title(title,fontsize=9);ax.axis("off")
        fig.tight_layout();fig.savefig(out/"background_examples.png",dpi=140);plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2))

if __name__=="__main__": main()
