"""CPU native-format integration fixture with deterministic local stand-in encoders."""

import copy
import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat, savemat

from wp01.acquire import read_non, rows, sensor_info, sha, write_json
from wp01.lifecycle import matwi, nonastreda
from wp05.batch import pack, SHAPES
from wp05.pilot import payload, source_reference, suites
from wp05.replay import Event, Reading, Report, View, replay
from .model import Integrated, objective, quantiles
from .run import OUT, bundle


def table(path, records):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def native(root):
    folder = root / "raw/nonastreda"
    (folder / "tool").mkdir(parents=True)
    labels, entries, metadata, objects, signals = [], [], [], {}, {}
    for unit in range(1, 7):
        for op in range(1, 5):
            rid = f"T{unit}R1B{op}"
            value = 10 * unit + op
            label = "dulled" if op == 4 else "used"
            labels.append(dict(id=rid, image_label=label))
            entries.append((rid, label, 0, np.full((3, 100 + value), value)))
            image = folder / f"tool/{rid}.jpg"
            Image.new("RGB", (8, 8), (value, 0, 0)).save(image)
            signals["tool/" + image.name] = image
            key = f"Set{unit}/sensordata/s{op}.csv"
            path = root / key
            path.parent.mkdir(exist_ok=True, parents=True)
            stamp = f"2022-01-01 00:00:{op:02}"
            path.write_text(
                "".join(
                    f"0,0,{value},{value + 1},{value + 2},{stamp}.{i:03}\n"
                    for i in (0, 10, 20)
                )
            )
            objects[key] = sensor_info(path.read_bytes())
            signals[key] = np.loadtxt(path, delimiter=",", usecols=(2, 3, 4))
            photo = f"Set{unit}/images/i{op}.png"
            target = root / photo
            target.parent.mkdir(exist_ok=True, parents=True)
            Image.new("RGB", (8, 8), (value, value, 1)).save(target)
            objects[photo] = dict(file_sha256=sha(target))
            signals[photo] = target
            metadata.append(
                dict(
                    Set=unit,
                    SensorFile=key,
                    ImageFile=photo,
                    ImageDateTime=stamp + ".030",
                )
            )
    data = np.empty((len(entries), 4), object)
    for i, row in enumerate(entries):
        data[i] = row
    mat = folder / "forces_xyz_raw.mat"
    savemat(mat, {"baseDatastore": data})
    for name in ("labels.csv", "labels_reg.csv"):
        table(folder / name, labels)
    inv = {
        p.relative_to(folder).as_posix(): dict(sha256=sha(p))
        for p in folder.rglob("*")
        if p.is_file()
    }
    non = nonastreda(read_non(root, dict(files=inv)), "non-gap-v1")[0]
    for rid, _, _, x in loadmat(mat, simplify_cells=True)["baseDatastore"]:
        signals[rid] = x.T
    table(root / "metadata.csv", metadata)
    return non + matwi(rows(root / "metadata.csv"), objects)[0], signals


def converted(root):
    units, signals = native(root)
    trajectories, tails = {}, {}
    for canonical, targets, tail in units:
        tool = tail["tool"]
        events = []
        for e, target in zip(canonical, targets, strict=True):
            if e.tau_s >= tail["endpoint_s"]:
                break
            raw, report = [], None
            if e.source_id:
                src = signals[e.source_id]
                kind = "I" if e.kind == "inspection" else "F"
                if kind == "I":
                    with Image.open(src) as im:
                        value = np.asarray(im).mean() / 255
                else:
                    value = np.asarray(src).mean() / 100

                def encode(k, key, val):
                    cache = root / (key.replace("/", "_") + "-" + k + ".npy")
                    np.save(cache, np.full(SHAPES[k], val, np.float32))
                    extra = (
                        dict(
                            axes=np.ones(3, bool),
                            absolute=np.full((3, 8), val),
                            joint=np.full(12, val),
                        )
                        if k == "F"
                        else {}
                    )
                    return Reading(
                        k,
                        key,
                        e.tau_s,
                        payload(
                            k, np.load(cache), np.ones(SHAPES[k][:-1], bool), **extra
                        ),
                    )

                r = encode(kind, e.source_id, value)
                raw.append(r)
                if kind == "F":
                    text = root / (r.key.replace("/", "_") + ".txt")
                    text.write_text("high" if value >= 0.35 else "low")
                    t = encode(
                        "T", r.key + "/report", float(text.read_text() == "high")
                    )
                    report = Report(t.key, (r.key,), {(r.key,): t})
            events.append(
                Event(
                    e.event_id,
                    e.operation,
                    e.tau_s,
                    tuple(raw),
                    report,
                    target.rul_valid,
                )
            )
        trajectories[tool], tails[tool] = events, tail
    return trajectories, tails


def run():
    torch.set_num_threads(2)
    torch.manual_seed(606)
    report = {}
    with tempfile.TemporaryDirectory() as directory:
        data, tails = converted(Path(directory))
        for ds in ("nonastreda", "matwi"):
            units = sorted(k for k in tails if tails[k]["dataset"] == ds)
            train, val, test = units[:3], units[3:5], units[5:]
            ends = {u: tails[u]["endpoint_s"] for u in units}
            model = Integrated(
                np.mean([ends[u] for u in train]),
                source_reference({u: data[u] for u in train}),
            )
            opt = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=0.0003
            )
            scores, checkpoints = [], []
            for _ in range(2):
                model.train()
                enc, y, mask, gap = bundle(
                    model, data, ends, train, [(View("feed"),)] * len(train)
                )
                loss, _ = objective(model.predict(enc), y, mask, gap, "joint")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
                model.eval()
                with torch.no_grad():
                    enc, y, mask, gap = bundle(
                        model, data, ends, val, [(View("feed"),)] * len(val)
                    )
                    scores.append(
                        float((model.predict(enc)["mean"] - y).abs()[mask].mean())
                    )
                checkpoints.append(copy.deepcopy(model.state_dict()))
            model.load_state_dict(checkpoints[np.argmin(scores)])
            cases = {}
            views = list(suites()) + [
                ("physical/empty", View("physical", "permanent", "")),
                (
                    "physical/block",
                    View("physical", "fixed_block", onset=2, length=1, hidden="FIT"),
                ),
            ]
            for name, v in views:
                u = test[0]
                packets = replay(data[u], v)[0]
                with torch.no_grad():
                    out = model.forward_sequence(pack([packets], model.fallback))
                state = model.start_tool(u)
                covered, widths = [], []
                for j, p in enumerate(packets):
                    state, pred = model.step(state, u, p)
                    for key in ("gamma", "mean", "passage_mean"):
                        torch.testing.assert_close(
                            pred[key], out[key][0, j], atol=0.001, rtol=1e-5
                        )
                    if p.query:
                        lo, _, hi = pred["quantiles"].tolist()
                        covered.append(lo <= ends[u] - p.time <= hi)
                        widths.append(hi - lo)
                if name.endswith("/block"):
                    assert any(p.op == 2 and not p.readings for p in packets)
                    assert any(p.op > 2 and p.readings for p in packets)
                cases[name] = dict(
                    n_queries=len(covered),
                    coverage90=float(np.mean(covered)),
                    width90_s=float(np.mean(widths)),
                )
                assert model.close_tool(state)[1] == 0
            report[ds] = dict(
                fit=train,
                selection=val,
                query=test,
                support=[],
                target_kind=tails[test[0]]["target_kind"],
                validation_mae_s=scores,
                selected_epoch=1 + int(np.argmin(scores)),
                cases=cases,
            )
    write_json(OUT / "native-e2e.json", report)


if __name__ == "__main__":
    run()
