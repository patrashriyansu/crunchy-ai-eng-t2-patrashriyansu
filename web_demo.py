import numpy as np
from web_common import ROOT, serve

m = np.load(ROOT / "demo_model.npz")
names = m["names"].tolist()
mean = np.array([.485,.456,.406],dtype=np.float32)[:,None,None]
std = np.array([.229,.224,.225],dtype=np.float32)[:,None,None]

def conv(x, w, b):
    c,h,ww = x.shape
    pad = np.pad(x,((0,0),(1,1),(1,1)))
    windows = np.lib.stride_tricks.sliding_window_view(pad,(3,3),axis=(1,2))
    matrix = windows.transpose(1,2,0,3,4).reshape(h*ww,c*9)
    return (matrix @ w.reshape(len(b),-1).T + b).reshape(h,ww,-1).transpose(2,0,1)

def logits(index):
    x = (m["images"][index].astype(np.float32)/255-mean)/std
    for i in (0,3,6):
        x = np.maximum(conv(x,m[f"features.{i}.weight"],m[f"features.{i}.bias"]),0)
        if i != 6:
            c,h,w = x.shape
            x = x.reshape(c,h//2,2,w//2,2).max(axis=(2,4))
    return m["head.weight"] @ x.mean(axis=(1,2)) + m["head.bias"]

def predict(data):
    i = int(data["sample"])
    if not 0 <= i < len(m["images"]): raise ValueError("Invalid sample")
    y = logits(i)
    p = np.exp(y-y.max()); p /= p.sum()
    top = np.argsort(-p)[:3]
    return {"prediction":names[int(top[0])],"true_label":names[int(m["labels"][i])],
            "top_three":[{"label":names[int(j)],"probability":round(float(p[j]),4)} for j in top]}

if __name__ == "__main__":
    assets = {f"Sample image {i}":f"samples/{i}.png" for i in range(len(m["images"]))}
    assets.update({"Grad-CAM analysis":"results/gradcam.png","Adversarial comparison":"results/adversarial.png",
                   "Controlled border examples":"results/background_examples.png",
                   "Spurious marker examples":"results/spurious_marker_examples.png",
                   "Measured results":"results/metrics.json"})
    serve("EuroSAT image classifier","Select a sample image to run the trained scratch CNN. Images below correspond to the numbered samples.",
          [{"name":"sample","label":"Sample image number","options":[str(i) for i in range(len(m["images"]))]}],predict,assets)
