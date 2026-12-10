from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from kreda.rl.collection import validate_corpus
from kreda.rl.features import EvidenceEncoder
from kreda.rl.io import (
    digest,
    file_hash,
    publication,
    verify_publication,
    write_json,
)
from kreda.scorer.model import GRUSessionScorer

REWARD_ACCURACY_POLICY = "half-credit-for-exact-score-ties-v1"


def _seed(seed, threads=2):
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)


def _score(model, sequences):
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    return model(pad_sequence(sequences, batch_first=True), lengths)


def _metrics(model, rows, kind):
    if not rows:
        return {"count": 0}
    predictions, targets = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 128):
            batch = rows[start : start + 128]
            if kind == "reward":
                pred = _score(model, [r[0] for r in batch]) - _score(model, [r[1] for r in batch])
                target = torch.tensor([r[2] for r in batch], dtype=torch.float32)
            else:
                pred = _score(model, [r[0] for r in batch])
                target = torch.tensor([r[1] for r in batch], dtype=torch.float32)
            predictions.append(pred)
            targets.append(target)
    predictions, targets = torch.cat(predictions), torch.cat(targets)
    if kind == "reward":
        credit = torch.where(
            predictions == 0,
            0.5,
            ((predictions > 0) == (targets > 0.5)).float(),
        )
        return {
            "count": len(rows),
            "loss": float(F.binary_cross_entropy_with_logits(predictions, targets)),
            "accuracy": float(credit.mean()),
            "score_ties": int((predictions == 0).sum()),
        }
    return {"count": len(rows), "loss": float(F.mse_loss(predictions, targets))}


def _fit(
    model,
    train,
    validation,
    *,
    kind,
    epochs,
    seed,
    learning_rate=0.001,
    batch_size=32,
    patience=15,
    weight_decay=1e-5,
    progress=False,
    label_smoothing=0.,
):
    if not 0 <= label_smoothing < 1:
        raise ValueError("require 0 <= label smoothing < 1")
    if not train or not validation:
        raise ValueError(
            "nonempty training and validation splits required; collect more distinct prefix groups"
        )
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if batch_size < 1 or patience < 1:
        raise ValueError("batch_size and patience must be positive")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    best, state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator).tolist()
        for start in range(0, len(order), batch_size):
            batch = [train[i] for i in order[start : start + batch_size]]
            if kind == "reward":
                pred = _score(model, [r[0] for r in batch]) - _score(model, [r[1] for r in batch])
                target = torch.tensor([r[2] for r in batch], dtype=torch.float32)
                target = (1-label_smoothing)*target+label_smoothing/2
                loss = F.binary_cross_entropy_with_logits(pred, target)
            else:
                pred = _score(model, [r[0] for r in batch])
                target = torch.tensor([r[1] for r in batch], dtype=torch.float32)
                loss = F.mse_loss(pred, target)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        model.eval()
        metric = _metrics(model, validation, kind)
        history.append({"epoch": epoch, "validation_loss": metric["loss"]})
        if progress:
            print(f"epoch={epoch}/{epochs} validation_loss={metric['loss']:.6f}", flush=True)
        if metric["loss"] < best - 1e-5:
            best, best_epoch, stale = metric["loss"], epoch, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return best_epoch, history


def _publish(output, model, encoder, metadata, metrics):
    with publication(output) as path:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": model.input_dim,
                "hidden_dim": model.hidden_dim,
            },
            path / "model.pt",
        )
        write_json(path / "encoder.json", encoder.to_dict())
        write_json(path / "metadata.json", {"version": "grade-model-v1", **metadata})
        write_json(path / "metrics.json", metrics)


class FrozenEvidenceModel:
    def __init__(self, model, encoder, metadata, artifact_hash):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.encoder = encoder
        self.metadata = metadata
        self.artifact_hash = artifact_hash
        self.kind = metadata["kind"]

    @classmethod
    def load(cls, path, *, reward_path=None):
        path = Path(path)
        verify_publication(path)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("version") != "grade-model-v1":
            raise ValueError("unsupported KREDA artifact")
        encoder = EvidenceEncoder.from_dict(
            json.loads((path / "encoder.json").read_text(encoding="utf-8"))
        )
        checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
        model = GRUSessionScorer(checkpoint["input_dim"], checkpoint["hidden_dim"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        if encoder.dimension != checkpoint["input_dim"]:
            raise ValueError("encoder/checkpoint mismatch")
        if reward_path is not None:
            reward = cls.load(reward_path)
            if metadata.get("reward_sha256") != reward.artifact_hash:
                raise ValueError("potential was trained for a different reward model")
        return cls(model, encoder, metadata, file_hash(path / "files.json"))

    def score(self, steps, root, context):
        features = torch.from_numpy(self.encoder.encode(steps, root, context))
        with torch.inference_mode():
            return float(_score(self.model, [features]).item())


def _corpus_metadata(traces):
    first = traces[0]
    return {
        "dataset_id": first.dataset_id,
        "context": first.context,
        "horizon": first.horizon,
        "max_candidates": first.max_candidates,
        "allow_stop": first.allow_stop,
        "corpus_sha256": digest([t.model_dump(mode="json") for t in traces]),
        "training_lineages": sorted({t.lineage_id for t in traces if t.split == "train"}),
    }


def fit_reward(
    traces,
    pairs,
    labels,
    output,
    *,
    epochs=100,
    hidden_dim=32,
    seed=0,
    feature_mode="full",
    learning_rate=0.001,
    weight_decay=1e-5,
    batch_size=32,
    patience=15,
    evaluate_test=True,
    progress=False,
    threads=2,
    label_smoothing=0.,
    corpus_validator=validate_corpus,
):
    corpus_validator(traces, pairs)
    if any(t.split == "evaluation" for t in traces):
        raise ValueError("evaluation traces cannot enter reward training")
    label_map = {r["pair_id"]: r["target"] for r in labels}
    if len(label_map) != len(labels) or set(label_map) - {p["pair_id"] for p in pairs}:
        raise ValueError("duplicate or unknown label ids")
    if not label_map or any(y not in (0.0, 1.0) for y in label_map.values()):
        raise ValueError("binary accepted preferences required")
    index = {t.trace_id: t for t in traces}
    accepted = [p for p in pairs if p["pair_id"] in label_map]
    training_ids = {p[k] for p in accepted if p["split"] == "train" for k in ("a", "b")}
    encoder = EvidenceEncoder.fit([index[k] for k in sorted(training_ids)], mode=feature_mode)
    splits = ("train", "validation", "test") if evaluate_test else ("train", "validation")
    used_ids = {p[k] for p in accepted if p["split"] in splits for k in ("a", "b")}
    encoded = {
        k: torch.from_numpy(encoder.encode(index[k].steps, index[k].root, index[k].context))
        for k in sorted(used_ids)
    }
    rows = {
        split: [
            (encoded[p["a"]], encoded[p["b"]], label_map[p["pair_id"]])
            for p in accepted
            if p["split"] == split
        ]
        for split in splits
    }
    if evaluate_test and not rows["test"]:
        raise ValueError("accepted held-out test pairs required")
    _seed(seed, threads)
    model = GRUSessionScorer(encoder.dimension, hidden_dim)
    best_epoch, history = _fit(
        model,
        rows["train"],
        rows["validation"],
        kind="reward",
        label_smoothing=label_smoothing,
        epochs=epochs,
        seed=seed,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        batch_size=batch_size,
        patience=patience,
        progress=progress,
    )
    metadata = {
        **_corpus_metadata(traces),
        "kind": "reward",
        "label_smoothing":label_smoothing,
        "seed": seed,
        "selected_epoch": best_epoch,
        "feature_mode": feature_mode,
        "hidden_dim": hidden_dim,
        "requested_epochs": epochs,
        "test_evaluated": evaluate_test,
        "accuracy_policy": REWARD_ACCURACY_POLICY,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "patience": patience,
        },
        "pairs_sha256": digest(pairs),
        "labels_sha256": digest(labels),
        "accepted_pair_counts": {k: len(v) for k, v in rows.items()},
    }
    _publish(
        output,
        model,
        encoder,
        metadata,
        {"history": history, "splits": {k: _metrics(model, v, "reward") for k, v in rows.items()}},
    )


def _potential_metrics(model, rows):
    
    constant = float(np.mean([target for _, target in rows["train"]]))

    def summarize(group):
        result = _metrics(model, group, "potential")
        if group:
            baseline = float(np.mean([(target - constant) ** 2 for _, target in group]))
            result["constant_mse"] = baseline
            result["mse_over_constant"] = result["loss"] / baseline if baseline > 1e-12 else None
        return result

    return {
        "constant_baseline": {
            "target": constant,
            "fit_split": "train",
            "weighting": "one observation per nonterminal prefix",
        },
        "splits": {split: summarize(group) for split, group in rows.items()},
        "by_prefix_length": {
            split: {
                str(length - 1): summarize([r for r in group if len(r[0]) == length])
                for length in sorted({len(sequence) for sequence, _ in group})
            }
            for split, group in rows.items()
        },
    }


def fit_potential(
    traces,
    reward_path,
    output,
    *,
    epochs=100,
    seed=0,
    evaluate_test=True,
    threads=2,
    progress=False,
    corpus_validator=validate_corpus,
):
    corpus_validator(traces, [])
    if any(t.split == "evaluation" for t in traces):
        raise ValueError("evaluation traces cannot enter potential training")
    _seed(seed, threads)
    reward = FrozenEvidenceModel.load(reward_path)
    if reward.kind != "reward":
        raise ValueError("expected trajectory reward model")
    meta = _corpus_metadata(traces)
    for key in ("dataset_id", "context", "horizon", "max_candidates", "allow_stop"):
        if meta[key] != reward.metadata[key]:
            raise ValueError(f"potential corpus does not match reward: {key}")
    encoder = reward.encoder
    splits = ("train", "validation", "test") if evaluate_test else ("train", "validation")
    rows = {split: [] for split in splits}
    for trace in traces:
        if trace.split not in rows:
            continue
        sequence = torch.from_numpy(encoder.encode(trace.steps, trace.root, trace.context))
        target = reward.score(trace.steps, trace.root, trace.context)
        
        rows[trace.split].extend((sequence[:length], target) for length in range(1, len(sequence)))
    _seed(seed, threads)
    model = GRUSessionScorer(encoder.dimension, reward.model.hidden_dim)
    best_epoch, history = _fit(
        model,
        rows["train"],
        rows["validation"],
        kind="potential",
        epochs=epochs,
        seed=seed,
        progress=progress,
    )
    _publish(
        output,
        model,
        encoder,
        {
            **meta,
            "kind": "potential",
            "seed": seed,
            "selected_epoch": best_epoch,
            "reward_sha256": reward.artifact_hash,
            "requested_epochs": epochs,
            "test_evaluated": evaluate_test,
            "threads": threads,
            "terminal_potential": 0.0,
            "target": "frozen reward of complete trajectory",
        },
        {
            "history": history,
            **_potential_metrics(model, rows),
        },
    )
