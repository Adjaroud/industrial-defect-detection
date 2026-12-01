"""Deterministic stratified holdout with indivisible groups."""

from collections import defaultdict
from random import Random

import numpy as np


def stratified_split(labels, group_ids=None, *, seed=42, validation_fraction=0.2):
    """Return sorted train and validation IDs from an ID-to-binary-label mapping."""
    if not 0 < validation_fraction < 1 or len(labels) < 2:
        raise ValueError('The split requires at least two images and a fraction in (0, 1)')
    if group_ids is not None and set(group_ids) != set(labels):
        raise ValueError('Group IDs must cover the same images as the labels')
    if any(label not in (0, 1) for label in labels.values()):
        raise ValueError('Stratification requires binary labels')

    by_group = defaultdict(list)
    for image_id in sorted(labels):
        by_group[image_id if group_ids is None else group_ids[image_id]].append(image_id)
    if len(by_group) < 2:
        raise ValueError('A single group cannot be split between train and validation')

    total = len(labels)
    positive = sum(labels.values())
    val_total = max(1, min(total - 1, round(total * validation_fraction)))
    val_positive = round(val_total * positive / total)
    target = (val_positive, val_total - val_positive)

    singles = ([], [])  # Positive IDs, then negative IDs.
    multi = []
    for members in by_group.values():
        if len(members) == 1:
            singles[1 - labels[members[0]]].append(members[0])
        else:
            count = sum(labels[image_id] for image_id in members)
            multi.append((members, count, len(members) - count))

    rng = Random(seed)
    rng.shuffle(multi)
    selected = [group for group in multi if rng.random() < validation_fraction]
    remaining = (target[0] - sum(g[1] for g in selected), target[1] - sum(g[2] for g in selected))
    if not all(0 <= count <= len(pool) for count, pool in zip(remaining, singles)):
        selected, remaining = _best_group_counts(multi, singles, target, total)

    validation = {image_id for group, _, _ in selected for image_id in group}
    for pool, count in zip(singles, remaining):
        validation.update(rng.sample(pool, count))
    return sorted(set(labels) - validation), sorted(validation)


def _best_group_counts(groups, singles, target, total):
    # Cell (p, n) records the last group added when that pair of counts became reachable.
    parents = np.full((1 + sum(g[1] for g in groups), 1 + sum(g[2] for g in groups)), -1, dtype=np.int32)
    parents[0, 0] = -2
    for index, (_, positive, negative) in enumerate(groups):
        previous = parents[:parents.shape[0] - positive, :parents.shape[1] - negative]
        destination = parents[positive:, negative:]
        destination[(previous != -1) & (destination == -1)] = index

    best = None
    for positive, negative in zip(*np.nonzero(parents != -1)):
        add_p = min(len(singles[0]), max(0, target[0] - positive))
        add_n = min(len(singles[1]), max(0, target[1] - negative))
        options = [(add_p, add_n)]
        if positive + negative + add_p + add_n == 0:
            options = [(1, 0), (0, 1)]
        elif positive + negative + add_p + add_n == total:
            options = [(add_p - 1, add_n), (add_p, add_n - 1)]
        for add_p, add_n in options:
            if not (0 <= add_p <= len(singles[0]) and 0 <= add_n <= len(singles[1])):
                continue
            p_error, n_error = positive + add_p - target[0], negative + add_n - target[1]
            score = (abs(p_error) + abs(n_error), abs(p_error + n_error), abs(p_error))
            if best is None or score < best[0]:
                best = (score, positive, negative, (add_p, add_n))

    _, positive, negative, remaining = best
    selected = []
    while positive or negative:
        group = groups[parents[positive, negative]]
        selected.append(group)
        positive -= group[1]
        negative -= group[2]
    return selected, remaining


def connected_groups(rows, explicit_groups=None):
    """Combine audited exact duplicates and supplied groups by shared membership."""
    explicit_groups = {} if explicit_groups is None else explicit_groups
    by_hash, by_supplied_id = defaultdict(list), defaultdict(list)
    for row in rows:
        image_id = row['image_id']
        by_hash[row['image_sha256']].append(image_id)
        if image_id in explicit_groups:
            by_supplied_id[explicit_groups[image_id]].append(image_id)

    neighbors = {row['image_id']: [] for row in rows}
    for members in [*by_hash.values(), *by_supplied_id.values()]:
        for member in members[1:]:
            neighbors[member].append(members[0])
            neighbors[members[0]].append(member)

    group_ids = {}
    for image_id in sorted(neighbors):
        if image_id in group_ids:
            continue
        pending = [image_id]
        while pending:
            member = pending.pop()
            if member not in group_ids:
                group_ids[member] = image_id
                pending.extend(neighbors[member])
    return group_ids
