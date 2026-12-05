"""Immutable, label-independent outer and inner physical-unit folds."""

import hashlib


def partitions(tools, count, salt):
    tools = list(tools)
    if len(tools) != len(set(tools)) or count < 2 or count > len(tools):
        raise ValueError("Need sufficient unique physical groups")
    order = sorted(tools, key=lambda t: hashlib.sha256(f"{salt}|{t}".encode()).digest())
    return [sorted(order[i::count]) for i in range(count)]


def splits(dataset, tools):
    folds = []
    for k, held in enumerate(partitions(tools, 5, f"0|{dataset}|outer")):
        sources = sorted(set(tools) - set(held))
        rotations = []
        for val in partitions(sources, 4, f"0|{dataset}|inner|{k}"):
            rotations.append(
                dict(train=sorted(set(sources) - set(val)), validation=val)
            )
        folds.append(dict(fold=k, train=sources, test=held, inner=rotations))
    return folds
