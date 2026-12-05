"""Bounded, label-free, source-only CPU acceptance of the three selected encoders."""

import gc
import itertools
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.io import loadmat

from wp01.acquire import sha, verify, wave_hash, write_json
from wp02.data import Release, CLOCK
from . import cache
from .encoders import (
    CFG,
    ROOT,
    force_chunks,
    force_tokens,
    force_report,
    image_tokens,
    image_transform,
    load_encoder,
    text_tokens,
)

OUT = ROOT / "artifacts/wp04"
RAW = Path("D:/Project14/data")


def fixtures():
    release = Release()
    if release.root.name != CFG["release"]:
        raise ValueError("Source release differs from WP04 protocol")
    for ds in CLOCK:
        tool = CFG["fixtures"][ds]
        fold = release.read(ds + "/folds.json")[0]
        if tool not in fold["train"] or tool in fold["test"]:
            raise ValueError("Acceptance specimen outside development fold")
        events = [
            e
            for e in release.read(f"{ds}/{CLOCK[ds]}/inputs.json")
            if e["tool"] == tool
        ]
        force = next(e for e in events if e["kind"] == "pass_end" and e["source_id"])
        photo = next(e for e in events if e["kind"] == "inspection")
        key = force["source_id"]
        native = release.read(ds + "/native-source-index.json")
        if ds == "nonastreda":
            directory = RAW / "raw/nonastreda"
            info = next(v for v in native if v["rid"] == key)
            rows = loadmat(
                directory / "forces_xyz_raw.mat",
                variable_names=["baseDatastore"],
                simplify_cells=True,
            )["baseDatastore"]
            original = next(r[3].T for r in rows if Path(str(r[0])).stem == key)
            if wave_hash(original) != force["source_hash"]:
                raise ValueError("Nonastreda source mismatch")
            x = original[info["start_sample"] : info["stop_sample"]].copy()
            del original, rows
            fs = 1000.0
            t = np.arange(len(x)) / fs
            roi = None
        else:
            directory = RAW / "extracted/matwi"
            info = native[key]
            verify(directory / key, info["file_sha256"])
            if info["hash"] != force["source_hash"]:
                raise ValueError("MATWI source mismatch")
            f = pd.read_csv(directory / key, header=None, usecols=[2, 3, 4, 5])
            stamps = f[5].to_numpy(dtype="datetime64[ns]").astype("int64")
            x = f.iloc[:, :3].to_numpy(dtype=float)
            t = (stamps - stamps[0]) * 1e-9
            fs = 1e9 / info["median_step_ns"]
            meta = next(
                v
                for v in release.read("matwi/set-metadata.json")
                if int(v[""].split()[-1]) == int(tool[3:])
            )
            roi = tuple(map(int, meta["crop"].split(",")))
        path = directory / photo["source_id"]
        verify(path, photo["source_hash"])
        with Image.open(path) as im:
            pixels, visible = image_transform(im, roi)
            size = im.size
        yield (
            ds,
            dict(
                force=force,
                photo=photo,
                x=x,
                t=t,
                fs=fs,
                pixels=pixels,
                size=size,
                visible=visible,
                roi=roi,
            ),
        )


def identity(kind, event, mask, dependencies, runtime, recipe, extra):
    return dict(
        dataset=event["dataset"],
        tool=event["tool"],
        event_id=event["event_id"],
        clock=event["clock_version"],
        label_version="first_recorded_image_label_dulled_v1"
        if event["dataset"] == "nonastreda"
        else "end_of_recorded_cutting_v1",
        target_kind="time_to_observed_dulling"
        if event["dataset"] == "nonastreda"
        else "remaining_recorded_operation",
        source_hash=event["source_hash"],
        capture=[event["tau_s"], event["capture_ns"]],
        availability=[
            event["tau_s"],
            event["availability_ns"],
            event["availability_basis"],
        ],
        encoder_revision=CFG[kind]["revision"],
        preprocessing=recipe,
        modality=kind,
        requested_mask=mask,
        dependencies=dependencies,
        policy="as-acquired" if all(mask) else "axis-outage",
        split=CFG["release"] + "/outer0/source",
        fit_scope=[],
        support_scope=[],
        query_scope=[],
        dtype="float32",
        implementation=sha(Path(__file__).with_name("encoders.py")),
        runtime=runtime,
        details=extra,
    )


def main():
    start, cpu = time.monotonic(), time.process_time()
    torch.set_num_threads(CFG["threads"])
    data = dict(fixtures())
    records = []
    checks = {}
    runtime = {
        k: version(k)
        for k in (
            "torch",
            "transformers",
            "mantis-tsfm",
            "safetensors",
            "tokenizers",
            "pillow",
            "numpy",
        )
    }
    recipe = {
        p: sha(ROOT / p)
        for p in ("configs/wp04.json", "FEATURE_SCHEMA.json", "configs/quality.yaml")
    }

    def save(kind, event, mask, deps, extra, val, valid):
        m = identity(kind, event, mask, deps, runtime, recipe, extra)
        values = val.numpy()
        valid = valid.numpy()
        path = cache.store(OUT / "cache", m, values, valid)
        other, known = cache.load(OUT / "cache", m)
        np.testing.assert_array_equal(other, values)
        np.testing.assert_array_equal(known, valid)
        records.append(
            dict(metadata=m, path=path.relative_to(ROOT).as_posix(), sha256=sha(path))
        )

    force = load_encoder("force")
    force.train()
    assert not any(m.training for m in force.modules())
    for ds, s in data.items():
        x, t, fs = s["x"], s["t"], s["fs"]

        def chunks(v, axes=(True, True, True)):
            return force_chunks(v, t, fs, len(t), axes)

        full = chunks(x)
        reference, count = force_tokens(force, full)
        torch.testing.assert_close(
            force_tokens(force, full)[0], reference, atol=0, rtol=0
        )
        assert (count > 0).all()
        sensitivity = force_tokens(force, chunks(x * 1.5 + 2.0))[0]
        checks[ds] = dict(
            fs=fs,
            full_chunk_counts=count.tolist(),
            affine_rms_change=float((sensitivity - reference).square().mean().sqrt()),
        )
        s["reports"] = []
        for subset in itertools.product((False, True), repeat=3):
            changed = x.copy()
            changed[:, ~np.asarray(subset)] = np.nan
            part = chunks(changed, subset)
            val, n = force_tokens(force, part)
            expected = count * torch.tensor(subset)[:, None]
            torch.testing.assert_close(n, expected)
            torch.testing.assert_close(
                val[n > 0], reference[n > 0], rtol=2e-5, atol=2e-5
            )
            axes = list(subset)
            detail = dict(
                fs=fs,
                stop=len(t),
                window_s=8.192,
                axes=part.axes.tolist(),
                bins=part.bins.tolist(),
                intervals_s=part.intervals.tolist(),
            )
            event = s["force"]
            save("force", event, axes, [event["source_id"]], detail, val, n > 0)
            if sum(axes) in (1, 3) and (axes[0] or all(axes)):
                s["reports"].append((axes, force_report(part)))
    del force
    gc.collect()
    vision = load_encoder("image")
    vision.train()
    assert not any(m.training for m in vision.modules())
    for ds, s in data.items():
        inp = s["pixels"][None]
        value = image_tokens(vision, inp)
        torch.testing.assert_close(value, image_tokens(vision, inp), atol=0, rtol=0)
        assert value.shape == (1, 9, 384)
        extra = dict(
            source_size=list(s["size"]),
            roi=list(s["roi"]) if s["roi"] else None,
            visible_box=list(s["visible"]),
        )
        checks[ds]["image"] = extra
        save(
            "image",
            s["photo"],
            [True],
            [s["photo"]["source_id"]],
            extra,
            value[0],
            torch.ones(9, dtype=torch.bool),
        )
    del vision
    gc.collect()
    text, tokenizer = load_encoder("text")
    text.train()
    assert not any(m.training for m in text.modules())
    for ds, s in data.items():
        reports = [r for _, r in s["reports"]] + [""]
        vals, length = text_tokens(text, tokenizer, reports)
        right, _ = text_tokens(text, tokenizer, reports, "right")
        solo = torch.cat([text_tokens(text, tokenizer, [r])[0] for r in reports])
        torch.testing.assert_close(vals, solo, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(vals, right, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(
            vals, text_tokens(text, tokenizer, reports)[0], atol=0, rtol=0
        )
        assert length[-1] == 0 and length.max() <= 256 and (length[:-1] > 0).all()
        assert vals[-1].count_nonzero() == 0
        cosine = float(
            torch.nn.functional.cosine_similarity(
                vals[1, 0],
                text_tokens(
                    text,
                    tokenizer,
                    [
                        reports[1].replace(
                            "Measured force RMS over complete observed chunks",
                            "Root mean square force in observed chunks",
                        )
                    ],
                )[0][0, 0],
                dim=0,
            )
        )
        checks[ds].update(
            report_lengths=length.tolist(),
            report_paraphrase_cosine=cosine,
            padding_max_abs=float((vals - right).abs().max()),
        )
        for i, (axes, r) in enumerate(s["reports"]):
            event = s["force"]
            save(
                "text",
                event,
                axes,
                [event["source_id"]],
                dict(
                    report=r,
                    padding="left",
                    token_count=int(length[i]),
                    truncated=False,
                ),
                vals[i],
                torch.ones(1, dtype=torch.bool),
            )
    wall = time.monotonic() - start
    if wall > CFG["wall_budget_s"]:
        raise TimeoutError("WP04 acceptance budget exceeded")
    write_json(
        OUT / "acceptance.json",
        dict(
            config_sha256=recipe["configs/wp04.json"],
            records=records,
            checks=checks,
            runtime=runtime,
            fit_scope=[],
            support_scope=[],
            query_scope=[],
            wall_s=wall,
            cpu_s=time.process_time() - cpu,
            gpu_s=0,
        ),
    )
    print("Verified", len(records), "cache records;", round(wall, 2), "seconds")


if __name__ == "__main__":
    main()
