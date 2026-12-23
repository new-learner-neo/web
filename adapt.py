"""根据待预测批次的症状频率，调整药材得分。"""

import fit as f
import numpy as np
from scipy.ndimage import uniform_filter1d

BASE = f.BASE


def axes():
    xx = []
    yy = []
    for line in (BASE / "axes.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        _, primary, other, *herbs = line.split("|")
        v = np.zeros(len(f.symptoms), "f")
        u = np.zeros(len(f.herbs), "f")
        for terms, value in [(other, 0.46), (primary, 1.0)]:
            for t in terms.split():
                v[f.symptoms.index(t)] = value
        for group, value in zip(herbs, [1.0, 0.61, 0.30]):
            for t in group.split():
                u[f.herbs.index(t)] = value
        xx.append(v)
        yy.append(u)
    return np.array(xx).T, np.array(yy)


def features(a, b, data):
    idx, inv = f.unique_queries(b)
    q = f.x[b[idx]]
    X = f.x[a]
    R = f.x[b]
    y = f.y[a]
    w = 11 / (5 + f.sz[a])
    old = f.calibrate(a, b, data)[idx].astype("f")
    y0 = y * w
    cnt = X.sum(0)
    T, H = axes()
    # 用整条记录、单个症状和症状对估计分布变化。
    d = f.drift(a, b)[len(a) :][idx]
    ratio = len(b) / len(a)
    marginal = np.log((R.sum(0) + 3) / (cnt * ratio + 3))
    co_src = X.T @ X
    co_dst = R.T @ R
    P = np.log((co_dst + 2) / (co_src * ratio + 2))
    np.fill_diagonal(P, 0.0)
    lens = q.sum(1)
    pair = ((q @ P) * q).sum(1) / np.maximum(1, lens * (lens - 1))
    delta = f.avg(q) @ marginal
    local = np.where(
        lens > 1, 0.44 * d + 0.19 * delta + 0.37 * pair, 0.6 * d + 0.4 * delta
    )
    # 词表没有覆盖的症状组合不做语义调整。
    gate = np.clip(1 - 0.775 * np.exp(-local), 0.025, 0.93)
    gate *= np.minimum(1, (q @ T).max(1) * 1.45)

    def posterior(A):
        match = A @ T
        score = match / A.sum(1, keepdims=True) ** 0.42
        response = np.expm1(4.15 * score)
        return f.avg(response)

    membership = posterior(X)
    post = posterior(q)
    # 对局部高频药材降权，再估计每一组相关症状的用药分布。
    intensity = uniform_filter1d(y, 131, axis=0, mode="nearest")
    reliability = np.minimum(
        1, ((y.mean(0) + 0.055) / (0.004 + intensity.clip(0))) ** 0.85
    )
    clean = y0 * reliability
    m = clean.mean(0)
    mu = membership.sum(0)[:, None]
    topic = (membership.T @ clean + 18 * m) / (mu + 18)
    # 去掉共现矩阵对角线，避免药材给自身加分。
    unit = f.avg(y)
    G = unit.T @ y
    np.fill_diagonal(G, 0)
    G = f.avg(G)
    cond = f.avg(H) @ G
    anchored = (cond + 0.002) / (m + 0.012)
    wide = (H**1.4).sum(0)
    salience = 0.32 + 0.68 * (wide / (wide + 2)) ** 0.65
    semantic = H * (0.214 + 0.095 * salience) + 0.13 * m**0.7 + 0.020 * np.log1p(wide)
    projected = post @ (topic * (0.74 + 0.36 * anchored.clip(0, 2.5)))
    lexical = post @ semantic
    source_weights = np.exp(np.clip(f.avg(X) @ marginal, -0.8, 1.4))
    relevance = (source_weights * y0.T).sum(1) / (
        (y0.sum(0) + 5) * source_weights.mean()
    )
    tilt = relevance.clip(0.7, 1.5) ** 1.35
    empirical = (X.T @ clean + 24 * m) / (cnt[:, None] + 24)
    matched = f.avg(q) @ empirical
    # 比较词表中两组药名的共现倾向，扣除处方长度和药材自身的影响。
    lines = [
        t
        for t in (BASE / "register.txt").read_text(encoding="utf-8").splitlines()
        if t and not t.startswith("#")
    ]
    v = np.zeros(len(f.herbs), "f")
    for line, sgn in zip(lines, [1, -1]):
        for word in sorted(set(line.split())):
            v[f.herbs.index(word)] += sgn
    length = f.sz[a, 0]
    rate = (y @ v).sum() / length.sum()
    rs = (y @ v - rate * length) / np.sqrt(length)
    numer = (y.T @ rs) - (v - rate) * (y.T @ (1 / np.sqrt(length)))
    style = numer / (22 + y.sum(0))
    diff = R.sum(0) - cnt * ratio
    discrepancy = np.sum(
        (diff**2 - R.sum(0) - ratio**2 * cnt) / (R.sum(0) + cnt * ratio + 8)
    ) / len(b)
    strength = np.clip(discrepancy / 0.089, 0.0, 1.0)
    return {
        "style": style,
        "shift": strength,
        "inv": inv,
        "old": old,
        "topic": projected,
        "semantic": lexical,
        "gate": gate[:, None].astype("f"),
        "emp": matched,
        "tilt": tilt,
        "local": local,
    }


def kernel_shift(X, R, Y):
    K = f.avg(X) ** 0.66
    T = f.avg(R) ** 0.66
    mc = K.mean(0)
    bias = T.mean(0) - mc
    K -= mc
    prior = Y.mean(0)
    residual = Y - prior
    matrix = K.T @ K / len(X)
    target = bias @ np.linalg.solve(
        matrix + np.eye(len(mc)) * 0.012, K.T @ residual / len(X)
    )
    coeff = np.log((R.sum(0) + 6) / (X.sum(0) * len(R) / len(X) + 6))
    pair = ((R.T @ R) + 3) / ((X.T @ X) * len(R) / len(X) + 3)
    np.fill_diagonal(pair, 1)
    adj = np.log(pair)
    h = X.sum(1)
    p = ((X @ adj) * X).sum(1) / np.maximum(h * (h - 1), 1)
    logodds = f.avg(X) @ coeff + p * 0.65
    w = np.exp(logodds.clip(-0.85, 0.85))
    L = Y.T @ (w - w.mean()) / (len(Y) * w.mean())
    return np.stack([target, L]) / (prior + 0.028)


def mix(z, amp, sem, spread):
    corr = z["corr"]
    direction = 1 / (1 + np.exp(-12 * (corr - 0.23)))
    gate = z["gate"]
    s = z["shift"]
    style = np.exp(np.clip(0.85 * z["style"], -0.55, 0.55)) * z["tilt"] ** 0.65
    graph = 0.45 * z["topic"] + 0.55 * z["emp"]
    base = z["old"]
    confidence = np.clip((z["local"][:, None] - 0.35) / 1.15, 0, 1)
    uplift = np.clip(direction * s * confidence, 0, 1)
    # 整批数据和当前症状都发生明显变化时，才额外提高语义权重。
    w = np.minimum(sem + 0.30 * uplift, 0.94)
    target = (1 - w) * style * (graph * 0.64 + base * 0.36) + w * z["semantic"]
    alpha = np.minimum(
        0.95,
        gate * (amp + 0.37 * uplift) * (0.16 + 0.84 * direction) * (0.62 + 0.38 * s),
    )
    p = (
        base
        + alpha * (target - base)
        + base * spread * gate * direction * (style - 1) * (1 - alpha)
    )
    shift = 0.8 * z["d"][0] + 0.50 * z["d"][1]
    return p * np.exp(
        shift.clip(-0.32, 0.33) * (1 - 0.8 * gate) * (0.9 - 0.4 * direction)
    )


def source_split():
    # 混合留出按部分药材标签筛选，有选择偏差，仅用于敏感性分析。
    anchors = "党参 红参 西洋参 黄芪 鸡血藤 银柴胡 板蓝根 人工牛黄 泽兰 莲子 合欢皮 法半夏 何首乌 淫羊藿 三七 珍珠母 金银花 沙参 茺蔚子 白扁豆 枸杞子 薏苡仁 红花 蒲公英 火麻仁 益母草 太子参 菊花 川贝母 桑叶 女贞子 鹿角胶 夏枯草 鸡内金 丹参 山楂 天花粉 葛根 肉桂 薄荷 藿香"
    proxy = f.y[:, [f.herbs.index(s) for s in sorted(set(anchors.split()))]].sum(1)
    rng = np.random.default_rng(3712)
    wt = np.minimum(1, 6 / f.sz[:, 0]) * (proxy > 0)
    wt[23600:] = 0
    hold = rng.choice(
        f.n, size=2350, replace=False, p=wt.astype("d") / wt.sum(dtype="d")
    )
    b = np.sort(np.r_[hold, np.arange(23600, f.n)])
    return np.setdiff1d(f.ids[: f.n], b), b


def compute(a, b, data):
    z = features(a, b, data)
    m = f.y[a].sum(0) > 250
    z["corr"] = np.corrcoef(z["style"][m], np.log(z["tilt"][m]))[0, 1]
    z["d"] = kernel_shift(f.x[a], f.x[b], f.y[a])
    return z
