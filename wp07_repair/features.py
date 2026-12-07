"""Build measured quality + frozen Mantis inputs from the same WP01 pass/inspection release."""
import json,re,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.io import loadmat
from transformers import AutoTokenizer
from wp01.acquire import sha,wave_hash,write_json
from wp02.data import Release,CLOCK
from wp04.run import RAW
from wp04.encoders import snapshot,load_encoder,force_chunks,force_tokens,image_transform
from wp05.quality import force_quality,image_quality
from wp06.multimodal_features import canonical,OUT as MM
from .warning import OUT

def text_quality(phrase,axes,token_count):
    # Validate the actual binned Qwen report grammar, not the older decimal-RMS fixture grammar.
    # IT-006: a maintenance-log report keeps the force sentence first and appends " Maintenance log: ..."; the
    # force-field checks apply to that first sentence (the token-budget check still sees the whole report).
    pat=r"(F[xyz]) (?:below 0\.001|from [0-9.e+-]+ to below [0-9.e+-]+) N"
    prefix="Measured trailing-window force RMS: "
    phrase=phrase.split(" Maintenance log: ",1)[0]
    fields=phrase.removeprefix(prefix).removesuffix(".").split(", ")
    matches=[re.fullmatch(pat,x) for x in fields]
    valid=[m[1] for m in matches if m]
    expected=[k for k,on in zip(("Fx","Fy","Fz"),axes) if on]
    bad=int(not (phrase.startswith(prefix) and phrase.endswith(".")) or any(m is None for m in matches))
    return [float((bad+sum(valid.count(k)!=1 for k in expected))/(len(expected)+1)),max(0,token_count-256)/token_count,sum(k not in valid for k in expected)/len(expected),0.,0.]

def main():
    torch.set_num_threads(2)
    begin=time.monotonic()
    root=OUT/"features";root.mkdir(exist_ok=True,parents=True)
    rel=Release();old=json.loads((MM/"features/manifest.json").read_bytes())
    encoder=load_encoder("force")
    tok=AutoTokenizer.from_pretrained(str(snapshot("text")),local_files_only=True)
    phrases={p for tools in old["tools"].values() for rec in tools.values() for p in rec["reports"].values()}
    lengths={p:len(tok(p,truncation=False)["input_ids"]) for p in phrases}
    files={}
    for ds in CLOCK:
        base=RAW/("raw/nonastreda" if ds=="nonastreda" else "extracted/matwi")
        native=rel.read(ds+"/native-source-index.json")
        if ds=="nonastreda":
            native={r["rid"]:r for r in native}
            mat={Path(str(r[0])).stem:r[3] for r in loadmat(base/"forces_xyz_raw.mat",variable_names=["baseDatastore"],simplify_cells=True)["baseDatastore"]}
            crops={}
        else:
            crops={f"Set{int(r[''].split()[-1]):02}":tuple(map(int,r["crop"].split(","))) for r in rel.read("matwi/set-metadata.json")}
        for u,events in canonical(ds).items():
            ids=[];images=[];qi=[];qf=[];qt=[];tokens=[];masks=[]
            for e in events:
                key=e["source_id"]
                if not key:continue
                if e["kind"]=="inspection":
                    p=base/key
                    assert sha(p)==e["source_hash"]
                    with Image.open(p) as im:
                        _,visible=image_transform(im,crops.get(u))
                        qi.append(image_quality(im,crops.get(u,visible)))
                    images.append(e["event_id"]);continue
                info=native[key]
                if ds=="nonastreda":
                    x=mat[key].T
                    assert wave_hash(x)==e["source_hash"]
                    fs=1000.;end=info["stop_sample"];x=x[max(info["start_sample"],end-8192):end];t=np.arange(len(x))/fs
                else:
                    p=base/key
                    assert sha(p)==info["file_sha256"] and info["hash"]==e["source_hash"]
                    df=pd.read_csv(p,header=None,usecols=[2,3,4,5])
                    stamps=df[5].to_numpy(dtype="datetime64[ns]").astype("int64")
                    lo=stamps.searchsorted(info["end_ns"]-8192000000)
                    fs=1e9/info["median_step_ns"];x=df.iloc[lo:,:3].to_numpy(dtype=float);t=(stamps[lo:]-stamps[lo])*1e-9
                v,n=force_tokens(encoder,force_chunks(x,t,fs,len(t)))
                ids.append(e["event_id"]);tokens.append(v.numpy());masks.append(n.numpy()>0)
                quality=force_quality(x,t,fs)
                if ds=="nonastreda":quality[4]=np.nan  # no measured timestamps
                qf.append(quality)
                phrase=old["tools"][ds][u]["reports"].get(e["event_id"])
                axes=np.isfinite(x).sum(0)>=32
                qt.append(text_quality(phrase,axes,lengths[phrase]) if phrase else np.full(5,np.nan))
            dest=root/f"{ds}-{u}.npz"
            np.savez_compressed(dest,ids=ids,images=images,qi=qi,qf=qf,qt=qt,tokens=tokens,masks=masks)
            files[dest.name]=sha(dest);print(ds,u,flush=True)
    write_json(root/"manifest.json",dict(files=files,release=rel.root.name,extractor=sha(Path(__file__)),wall_s=time.monotonic()-begin,upstream=sha(MM/"features/manifest.json")))

if __name__=="__main__": main()
