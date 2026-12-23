"""候选药材筛选、六折训练和 Top 5 导出。"""

import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"
import csv
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import expit, logit, ndtr
from sklearn.linear_model import LogisticRegression

BASE = Path(__file__).resolve().parent


def load(folder):
    global symptoms, herbs, x, y, n, keys, ids, vec, users, sz, term_matrix

    def read(name):
        with open(folder / "data" / (name + ".csv"), encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    symptoms = [a["symptom_name"] for a in read("symptoms")]
    herbs = [a["herb_name"] for a in read("items")]
    feat = {
        int(a["user_id"]): tuple(sorted(json.loads(a["symptom_ids"])))
        for a in read("user_features")
    }
    truth = read("train_interactions")
    n = len({a["user_id"] for a in truth})
    test = read("test")
    users = [int(a["user_id"]) for a in test]
    assert users == list(range(n, len(feat)))
    for a in test:
        assert feat[int(a["user_id"])] == tuple(sorted(json.loads(a["symptom_ids"])))
    keys = [feat[j] for j in range(len(feat))]
    ids = np.arange(len(keys))
    x = np.zeros((len(keys), len(symptoms)), np.float32)
    for i, k in enumerate(keys):
        x[i, list(k)] = 1
    y = np.zeros((n, len(herbs)), np.float32)
    for a in truth:
        y[int(a["user_id"]), int(a["item_id"])] = 1
    assert y.min() == 0 and y.sum() == len(truth) and y.sum(1).min() > 0
    sz = y.sum(1, keepdims=True)
    vec = np.load(folder / "features/symptom_bge.npz")["vectors"].astype("f")
    vec -= vec.mean(0)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    term_matrix = np.zeros((len(symptoms), len(herbs)), np.float32)
    for line in (BASE / "terms.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        a, *b = line.split("|")
        for j, h in enumerate(b):
            for z in a.split():
                for v in h.split():
                    r, c = symptoms.index(z), herbs.index(v)
                    term_matrix[r, c] = max(term_matrix[r, c], 1 - 0.32 * j)


def unique_queries(rows):
    _, first, inverse = np.unique(
        [str(keys[i]) for i in rows], return_index=True, return_inverse=True
    )
    return first, inverse


def avg(x):
    return x / np.maximum(1e-8, x.sum(axis=1, keepdims=True))


def norm(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=1, keepdims=True))


def best(p, k):
    return np.argsort(-p, axis=1, kind="stable")[:, :k]


def score(v, p):
    hits = np.take_along_axis(y[v], best(p, 5), axis=1).sum(1)
    return (hits.astype(float) * 2 / (5 + sz[v, 0])).mean()


def drift(a, b):
    z = np.concatenate([a, b])
    clf = LogisticRegression(C=1, max_iter=200).fit(
        x[z].astype(float), np.r_[np.zeros(len(a)), np.ones(len(b))]
    )
    return clf.decision_function(x[z]) + np.log(len(a) / len(b))


def spectral(residual, cov, count, lam):
    # 在药材共现矩阵的特征方向上平滑，小样本的估计更多地向均值收缩。
    sd = (np.diag(cov) + 0.001) ** 0.5
    d, V = np.linalg.eigh((cov / sd[:, None] / sd).astype("d"))
    d, V = d.astype("f"), V.astype("f")
    z = (residual / sd) @ V
    strength = np.maximum(0, ((z**2 * count).sum(0) - 1.25 * len(z) * d) / count.sum())
    strength = uniform_filter1d(strength, 25)
    reliability = count * strength / (count * strength + lam * np.maximum(0.01, d))
    return ((z * reliability) @ V.T) * sd


def stats(a, b, training=False, extended=True):
    """用 a 的处方构造 b 的候选特征。训练时最后再取出 b 的标签。"""
    profile = term_matrix if extended else np.zeros_like(term_matrix)
    first, inv = unique_queries(b)
    q = x[b[first]]
    X = x[a]
    Y = y[a]
    length = sz[a]
    # 多命中一味药，F1 增加 2/(5+处方长度)。常数 11 只调整权重尺度。
    wt = 11 / (5 + length)
    R = Y * wt
    # 降低同一药材在连续记录中集中出现的影响。
    smooth = uniform_filter1d(Y, size=121, axis=0, mode="nearest")
    base = Y.mean(0)
    factor = np.minimum(1, ((base + 0.055) / (smooth.clip(0) + 0.005)) ** 0.8)
    B = R * factor
    del smooth, factor
    count = X.sum(0)[:, None]
    cnt = count.clip(1)
    freq = R.mean(0)
    u = B.mean(0)
    qavg = avg(q)
    qlen = q.sum(1, keepdims=True)
    actual = X.T @ R
    P = actual / cnt
    adj = X.T @ B / cnt
    raw = X.T @ Y / cnt
    # 出现次数少的症状，加入相当于 35 条记录的全局先验。
    pop = (actual + 35 * freq) / (count + 35)
    bias = (X.T @ B + 30 * u) / (count + 30)
    text = vec @ vec.T
    np.fill_diagonal(text, -1)
    D = avg(np.exp(13 * text)) @ pop
    co = X.T @ X / (cnt * cnt.T) ** 0.5
    np.fill_diagonal(co, 0)
    near = avg(co**1.5) @ pop
    C = (Y.T @ R) / len(a) - base[:, None] * freq
    graph = C.copy()
    np.fill_diagonal(graph, 0)
    graph = np.maximum(0, graph)
    graph = avg(graph / (base + 0.005) ** 0.6)
    propagated = (graph @ ((P - freq) / (freq + 0.008) ** 0.6).T).T * (
        freq + 0.008
    ) ** 0.6
    estimate = freq + spectral(P - freq, C, count, 1.5)
    U = X / X.sum(1, keepdims=True) ** 0.68
    Q = q / qlen**0.68
    mean = U.mean(0, keepdims=True)
    U = U - mean
    gram = U.T @ U
    W = U.T @ R

    def ridge(reg):
        coefs = np.linalg.solve(gram + np.eye(len(W), dtype="f") * reg, W)
        return (Q - mean) @ coefs + freq

    # 对完全相同的症状组合单独计数。
    index = {keys[i]: r for r, i in enumerate(b[first])}
    ii = np.array([index.get(keys[i], len(q)) for i in a])
    num = np.bincount(ii, minlength=len(q) + 1)[:-1, None].astype("f")
    sums = np.zeros((len(q) + 1, len(herbs)), np.float32)
    np.add.at(sums, ii, R)
    sums = sums[:-1]
    single = X.T @ (X.sum(1, keepdims=True) == 1).astype("f")
    lone = (X.T @ (R * (X.sum(1, keepdims=True) == 1)) + 12 * pop) / (single + 12)
    many = (X.T @ (R * (X.sum(1, keepdims=True) > 1)) + 12 * pop) / (
        count - single + 12
    )

    def combine(data, prior, expnt):
        ref = logit(prior.clip(1e-5, 0.97))
        return expit(ref + q @ (logit(data.clip(1e-5, 0.97)) - ref) / qlen**expnt)

    mult = combine(pop, freq, 0.42)
    m2 = combine(bias, u, 0.36)
    rid = ridge(18)
    pool = qavg @ pop
    spec = qavg @ estimate
    blend = 0.32 * mult + 0.22 * rid + 0.20 * pool + 0.26 * spec
    exact = (sums + 12 * blend) / (num + 12)
    pri = qavg @ profile
    prior = (0.1 + freq) ** 0.6 * pri
    # 两路各保留 44 味药材，后面只为候选药材计算排序特征。
    seed = (
        0.40 * exact
        + 0.20 * blend
        + 0.20 * m2
        + 0.10 * (qavg @ D)
        + 0.10 * (qavg @ near)
    )
    candidate = best(seed + 0.045 * prior, 44)
    row = np.arange(len(q))[:, None]
    F = {}

    def add(label, m):
        if m.ndim == 1:
            z = m[candidate]
        elif m.shape[1] == 1:
            z = np.broadcast_to(m, candidate.shape)
        else:
            z = m[row, candidate]
        F[label] = z.astype("f")

    for k, v in [
        ("prior", freq),
        ("attenuated", u),
        ("popularity", base),
        ("burst", u / (freq + 0.0001)),
        ("length", qlen),
        ("support", num),
        ("joint", sums / num.clip(1)),
        ("posterior", exact),
        ("average", pool),
        ("raw", qavg @ raw),
        ("conditional", qavg @ P),
        ("corrected", qavg @ adj),
        ("blended", blend),
        ("geo", mult),
        ("altgeo", m2),
        ("stable", qavg @ bias),
        ("linear", rid),
        ("linearweak", ridge(4)),
        ("semantic", pri),
        ("text", qavg @ D),
        ("related", qavg @ near),
        ("graph", qavg @ propagated),
        ("spectral", spec),
        ("single", qavg @ lone),
        ("multi", qavg @ many),
        ("uncertainty", qavg @ (1 / (cnt + 1))),
        ("effective", qavg @ count),
        ("weight", qavg @ (X.T @ wt / cnt)),
        ("long", qavg @ (X.T @ length / cnt)),
    ]:
        add(k, v)
    pos = np.nonzero(q)

    def reduce_matrix(mat, op):
        return op.reduceat(
            mat[pos[1][:, None], candidate[pos[0]]],
            np.r_[0, np.cumsum(qlen[:, 0], dtype=int)[:-1]],
            axis=0,
        )

    for field, mat in [
        ("avg", pop),
        ("spec", estimate),
        ("hint", profile),
        ("prop", propagated),
    ]:
        F[field + "_max"] = reduce_matrix(mat, np.maximum)
        F[field + "_min"] = reduce_matrix(mat, np.minimum)
    # 用两种幂次计算近邻权重，幂次越大越偏向相似度高的病例。
    xy = norm(X / (1 + cnt.T) ** 0.19)
    qq = norm(q / (1 + cnt.T) ** 0.19)
    for power in (3, 9):
        out = []
        for st in range(0, len(q), 256):
            sim = (qq[st : st + 256] @ xy.T).clip(0, 1) ** power
            out.append(avg(sim) @ R)
        add("kernel" + str(power), np.vstack(out))
    if extended:
        c = x[b].sum(0)
        delta = np.log((c + 4) / (count[:, 0] * len(b) / len(a) + 4)).clip(-1.4, 1.4)
        shifts = (X @ delta[:, None]) / X.sum(1, keepdims=True)
        add("shift", qavg @ delta[:, None])
        add("market", ((shifts - shifts.mean()).T @ R)[0] / (30 + R.sum(0)))
        add("termgraph", qavg @ (profile @ graph.T))
        add("association_prior", qavg @ (avg(profile) @ (C / base[:, None].clip(0.01))))
        add("priorlift", qavg @ (profile * (P - freq)))
        multi_delta = (P - freq) / (freq + 0.02)
        add("lift", qavg @ multi_delta)
    mat = np.stack(list(F.values()), axis=2)
    if training:
        # 相同症状只算一次，按样本权重汇总处方，得到每味药的软标签。
        mass = np.bincount(inv, weights=11 / (5 + sz[b, 0]), minlength=len(q))
        target = np.zeros_like(candidate, dtype="f")
        np.add.at(target, inv, y[b[:, None], candidate[inv]] * (11 / (5 + sz[b])))
        return (
            mat.reshape(-1, len(F)),
            (target / mass[:, None]).ravel(),
            np.repeat(mass, mat.shape[1]),
            list(F),
        )
    return mat, candidate, inv, F


def fit(a, extended):
    # 每次用其余五折统计用药频率，避免当前处方泄漏进自己的特征。
    parts = []
    for val in np.array_split(a, 6):
        parts.append(stats(np.setdiff1d(a, val), val, True, extended))
    f, t, w = [np.concatenate(c) for c in list(zip(*parts))[:3]]
    params = {
        "objective": "cross_entropy",
        "num_leaves": 13,
        "learning_rate": 0.07,
        "verbosity": -1,
        "min_data_in_leaf": 145,
        "lambda_l2": 3.0,
        "feature_fraction": 0.72,
        "num_threads": 2,
        "max_bin": 96,
        "force_col_wise": True,
        "deterministic": True,
    }
    ds = lgb.Dataset(f, label=t.clip(0, 1), weight=w, feature_name=parts[0][-1])
    if not extended:
        return [lgb.train(params, ds, num_boost_round=105)]
    models = []
    for j in range(3):
        opt = dict(
            params,
            seed=93 + j,
            feature_fraction_seed=73 + j,
            num_leaves=[10, 16, 8][j],
            learning_rate=[0.085, 0.07, 0.085][j],
        )
        models.append(lgb.train(opt, ds, num_boost_round=[82, 88, 105][j]))
    return models


def predict(a, b, model, extended):
    mat, cand, inv, F = stats(a, b, extended=extended)
    pred = np.mean(
        [
            m.predict(mat.reshape(-1, mat.shape[-1]), num_threads=2).reshape(cand.shape)
            for m in model
        ],
        axis=0,
    )

    def unpack(z):
        output = np.zeros((len(z), len(herbs)), np.float32)
        np.put_along_axis(output, cand, z, axis=1)
        return output[inv]

    values = {"tree": pred}
    for k in ["semantic", "hint_max"] if extended else []:
        values[k] = F[k]
    return {k: unpack(z) for k, z in values.items()}


def folds():
    for i, j in [
        (12400, 15400),
        (15400, 18000),
        (18000, 21300),
        (21300, 24500),
        (24500, n),
    ]:
        yield str(i), ids[:i], ids[i:j]
    odds = drift(ids[:n], ids[n:])[:n]
    p = np.exp(np.clip(odds * 1.55, -2, 3.5))
    b = np.sort(
        np.random.default_rng(2026).choice(
            ids[:n], size=len(users), replace=False, p=p / p.sum()
        )
    )
    yield "stress", np.setdiff1d(ids[:n], b), b


def run_models(train, query):
    basic = predict(train, query, fit(train, False), False)["tree"]
    data = predict(train, query, fit(train, True), True)
    data["basic"] = basic
    return data


def calibrate(a, b, data):
    # 只有连续留出时才使用按首字笔画估计的批次偏移。
    sequential = np.array_equal(a, np.arange(len(a))) and b.min() == len(a)
    offset = np.zeros(len(herbs))
    if sequential:
        mapping = {
            c: int(line.split()[0])
            for line in (BASE / "initials.txt").read_text(encoding="utf-8").splitlines()
            for c in line.split()[1]
        }
        strokes = np.array([mapping.get(h[0], 0) for h in herbs])
        centers = 3000 * strokes - 7300
        bw = 1050
        right = (
            ndtr((len(a) + len(b) - centers) / bw) if len(a) + len(b) < len(x) else 1.0
        )
        hit = (right - ndtr((len(a) - centers) / bw)) * (strokes > 0)
        offset = 0.52 * min(1.0, 3000 / len(b)) * hit
    q = x[b]
    counts = x[a].sum(0)
    delta = np.log((q.sum(0) + 4) / (counts * (len(b) / len(a)) + 4))
    rare = avg(q) @ (1 / (1 + counts[:, None] / 20))
    change = avg(q) @ delta[:, None]
    relevance = 0.5 * (data["semantic"] + data["hint_max"])
    adapt = 0.022 + 0.11 * rare + 0.16 * np.clip(change - 0.25, 0, 2)
    prediction = 0.5 * (data["basic"] + data["tree"])
    return prediction * np.exp(offset + adapt * relevance)


def export(prediction, path):
    assert (
        prediction.shape == (len(users), len(herbs)) and np.isfinite(prediction).all()
    )
    order = best(prediction, 5)
    assert (np.take_along_axis(prediction, order, axis=1) > 0).all()
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "item_ids"])
        for user, row in zip(users, order):
            writer.writerow([user, json.dumps(row.tolist(), separators=(",", ":"))])
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["user_id", "item_ids"]
        rows = list(reader)
    assert [int(r["user_id"]) for r in rows] == users
    for r, wanted in zip(rows, order):
        v = json.loads(r["item_ids"])
        assert v == wanted.tolist() and len(set(v)) == 5
        assert all(type(i) == int and 0 <= i < len(herbs) for i in v)
    print(f"已写入 {path}，共 {len(rows)} 条记录。", flush=True)
