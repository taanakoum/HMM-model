"""Read the reviewed release and cache label-free observations for the development enclave."""
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import loadmat

from wp01.acquire import sha, verify, wave_hash, write_json
from .features import physical_features


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/wp02"
CFG=json.loads((ROOT/"configs/wp02.json").read_bytes())
CLOCK={"nonastreda":"non-gap-v1","matwi":"matwi-inclusive-ns-v1"}


class Release:
    def __init__(self):
        self.root=ROOT/"artifacts/wp01/releases"/CFG["wp01_release"]
        if json.loads((ROOT/"artifacts/wp01/CURRENT.json").read_bytes())["release"]!=self.root.name:
            raise ValueError("Unreviewed WP01 release is active")
        verify(self.root/"release.json",CFG["wp01_manifest_sha256"])
        self.files=json.loads((self.root/"release.json").read_bytes())["files"]

    def read(self,name):
        path=self.root/name
        verify(path,self.files[name])
        return json.loads(path.read_bytes())["content"]


@dataclass(frozen=True)
class Series:
    ids: np.ndarray
    operation: np.ndarray
    tau: np.ndarray
    absolute: np.ndarray
    joint: np.ndarray
    image: np.ndarray
    force_hash: np.ndarray
    image_hash: np.ndarray
    image_new_operation: np.ndarray
    context: np.ndarray


def roi_summary(path, crop):
    with Image.open(path) as im:
        im=im.convert("L")
        if crop is None:
            crop=(0,round(.3*im.height),im.width,round(.85*im.height))
        if not (0<=crop[0]<crop[2]<=im.width and 0<=crop[1]<crop[3]<=im.height):
            raise ValueError(f"ROI is outside {path}")
        grid=np.asarray(im.crop(crop).resize((64,64),Image.Resampling.BOX),dtype=float)/255
    return np.r_[grid.reshape(4,16,4,16).mean(axis=(1,3)).ravel(),grid.std(),
                 np.abs(np.diff(grid,axis=1)).mean(),np.abs(np.diff(grid,axis=0)).mean()]


def contexts(record):
    physical=[np.nan if record[k] is None else record[k] for k in
              ("cutting_speed_m_min","feed_per_tooth_mm","axial_depth_mm")]
    material=(record["material"] or "").replace(" ","").upper()
    return np.array([*physical,float(material=="CK45"),float(material=="RVS304"),float(not material)])


def cache_dataset(release,ds,raw,limit_at):
    folds=release.read(f"{ds}/folds.json")[0]
    scope=folds["train"]
    cache_id=hashlib.sha256(("wp02-label-free-"+CFG["wp01_release"]+sha(Path(__file__))
                            +sha(Path(__file__).with_name("features.py"))).encode()).hexdigest()
    directory=OUT/"cache"/cache_id/ds
    directory.mkdir(parents=True,exist_ok=True)
    marker=directory/"manifest.json"
    fields=Series.__dataclass_fields__
    if marker.exists():
        m=json.loads(marker.read_bytes())
        if m["observed_tools"]!=scope or m["fit_scope"] or m["query_scope"] or m["support_scope"]:
            raise ValueError("Incompatible feature-cache scope")
        for tool in scope:
            verify(directory/f"{tool}.npz",m["sha256"][tool])
        return directory,folds
    native=release.read(f"{ds}/native-source-index.json")
    meta=release.read(f"{ds}/physical-context.json")
    events=release.read(f"{ds}/{CLOCK[ds]}/inputs.json")
    mat={}
    crops={}
    if ds=="nonastreda":
        native={r["rid"]:r for r in native}
        rows=loadmat(raw/"raw/nonastreda/forces_xyz_raw.mat",variable_names=["baseDatastore"],simplify_cells=True)["baseDatastore"]
        mat={Path(str(r[0])).stem:r[3] for r in rows}
    else:
        for r in release.read("matwi/set-metadata.json"):
            crops[f"Set{int(r[''].split()[-1]):02}"]=tuple(map(int,r["crop"].split(",")))
    fingerprints={}
    for tool in scope:
        acc={k:[] for k in fields if k!="context"}
        last_image=np.full(19,np.nan)
        image_hash=""
        image_op=-1
        for event in events:
            if event["tool"]!=tool:
                continue
            if time.monotonic()>limit_at:
                raise TimeoutError("WP02 CPU budget exhausted")
            key=event["source_id"]
            if event["kind"]=="inspection":
                path=(raw/("raw/nonastreda" if ds=="nonastreda" else "extracted/matwi")/key)
                verify(path,event["source_hash"])
                last_image=roi_summary(path,crops.get(tool))
                image_hash=event["source_hash"]
                image_op=event["operation"]
                continue
            absolute=np.full((3,8),np.nan)
            joint=np.full(12,np.nan)
            if key:
                info=native[key]
                if ds=="nonastreda":
                    x=mat[key].T
                    if wave_hash(x)!=event["source_hash"]:
                        raise ValueError("Force identity drift")
                    fs=1000.
                    end=info["stop_sample"]
                    x=x[max(info["start_sample"],end-8192):end]
                    t=np.arange(len(x))/fs
                else:
                    path=raw/"extracted/matwi"/key
                    verify(path,info["file_sha256"])
                    if info["hash"]!=event["source_hash"]:
                        raise ValueError("Force event identity differs")
                    frame=pd.read_csv(path,header=None,usecols=[2,3,4,5])
                    stamps=frame[5].to_numpy(dtype="datetime64[ns]").astype("int64")
                    fs=info["samples"]*1e9/(info["end_ns"]-info["start_ns"])
                    lo=stamps.searchsorted(info["end_ns"]-8192000000)
                    x=frame.iloc[lo:,:3].to_numpy(dtype=float)
                    t=(stamps[lo:]-stamps[lo])*1e-9
                absolute,joint=physical_features(x,t,fs)
            row=dict(ids=event["event_id"],operation=event["operation"],tau=event["tau_s"],absolute=absolute,
                     joint=joint,image=last_image,force_hash=event["source_hash"] or "",image_hash=image_hash,
                     image_new_operation=image_op)
            for k,v in row.items():
                acc[k].append(v)
        path=directory/f"{tool}.npz"
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,context=contexts(meta[tool]),**{k:np.asarray(v) for k,v in acc.items()})
        os.replace(tmp,path)
        fingerprints[tool]=sha(path)
    write_json(marker,dict(cache_id=cache_id,observed_tools=scope,fit_scope=[],support_scope=[],query_scope=[],
                           release=CFG["wp01_release"],sha256=fingerprints))
    return directory,folds


def load_series(directory,units):
    result={}
    for u in units:
        with np.load(directory/f"{u}.npz",allow_pickle=False) as f:
            result[u]=Series(**{k:f[k] for k in Series.__dataclass_fields__})
    return result
