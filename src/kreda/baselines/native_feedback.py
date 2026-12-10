from pathlib import Path
import numpy as np

COLS = ("u", "g", "r", "i", "z", "petroRad_r", "redshift")
OPS = ("facet", "neighbor", "superset", "distribution", "back", "filter", "group")


def predict(parameters, sequence):
    w, b = parameters["gru.weight_ih_l0"], parameters["gru.bias_ih_l0"]
    v, c = parameters["gru.weight_hh_l0"], parameters["gru.bias_hh_l0"]
    inputs = sequence @ w.T + b
    h = np.zeros(v.shape[1], dtype=np.float32)
    for x in inputs:
        ir, iz, inn = np.split(x, 3)
        hr, hz, hn = np.split(v @ h + c, 3)
        r = 1 / (1 + np.exp(-np.clip(ir + hr, -60, 60)))
        z = 1 / (1 + np.exp(-np.clip(iz + hz, -60, 60)))
        n = np.tanh(inn + r * hn)
        h = (1 - z) * n + z * h
    return float((parameters["output.weight"] @ h + parameters["output.bias"])[0])


def features(step):
    native = "filtered_population" in step
    if native:
        op = ("back", "filter", "group")[int(step["raw_action"][0])]
        populations = [step["filtered_population"]]
        state = step["query_state"]
        filters = [f["field"] for f in state["filtering"]]
        groups = state["grouping"]
        n_groups = step["grouped_rows"] or 0
        column = None
    else:
        op = step["action"]["operator"]
        column = step["action"]["column"]
        populations = step["results"]
        filters = []
        groups = []
        n_groups = 0
    sizes = np.array([p["row_count"] for p in populations], dtype=float)
    x = [
        step["step_index"] / 20,
        *(float(op == o) for o in OPS),
        np.log1p(n_groups),
        len(populations),
        np.log1p(sizes.sum()),
        np.log1p(sizes.max(initial=0)),
        float(step.get("outcome") == "valid"),
    ]
    for col in COLS:
        hist = np.zeros(10)
        count = missing = 0
        for p in populations:
            st = p["statistics"][col]
            bins = st["bin_counts"]
            hist[: len(bins)] += bins
            count += st["valid_count"]
            missing += st["missing_count"]
        x.extend(
            [
                float(col == column),
                filters.count(col),
                float(col in groups),
                missing / max(1, missing + count),
                *(hist / max(1, count)),
            ]
        )
    return np.array(x, dtype=np.float32)


class Feedback:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as f:
            self.models = [
                {k[2:]: f[k] for k in f if k.startswith(prefix)} for prefix in ("r_", "p_")
            ]
            self.mean, self.scale = f["mean"], f["scale"]
        self.reset()

    def reset(self):
        self.rows = [np.zeros_like(self.mean)]
        self.previous = self.score(1)

    def score(self, index):
        return predict(self.models[index], (np.stack(self.rows) - self.mean) / self.scale)

    def advance(self, step, done):
        return self.advance_row(features(step), done)

    def advance_row(self, row, done):
        self.rows.append(row)
        current = self.score(0 if done else 1)
        value = current - self.previous
        self.previous = current
        if done:
            self.reset()
        return value
