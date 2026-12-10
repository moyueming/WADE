


def method_name(metadata):
    if metadata is None:
        return "Random"
    kind = metadata.get("kind")
    if kind == "grade-control-policy-v1":
        raise ValueError("retired baseline is not part of the current comparison")
    if kind == "grade-policy-v1":
        return "WADE" if metadata["reward"]["mode"] == "potential" else "WADE (without potential)"
    if kind == "dora-a3c-v1":
        return "DORA"
    if kind == "atena-native-basic-v1":
        return "ATENA"
    if metadata.get("reward", {}).get("mode") in {"task", "validity"}:
        return "PPO"
    raise ValueError("unknown method metadata; refuse to guess a publication label")
