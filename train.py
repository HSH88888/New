#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""의도 분류기 학습 스크립트.

특징: 음절 2~4gram + 자모 3~6gram + 단어/단어bigram → FNV-1a 해시(signed hashing)
모델: softmax 선형 분류기 (미니배치 SGD + L2), int8 양자화 → model.bin (<=1MB)

사용:
  python3 train.py                       # data/train.tsv, data/test.tsv로 학습
  python3 train.py --buckets 65536 --epochs 40
  python3 train.py --data data/train.tsv --eval data/test.tsv
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import MAGIC, hash_features  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["CALL", "OPEN_APP", "MEMO", "TODO_ADD", "TODO_CMD", "SEARCH"]
CANON = [
    ("엄마한테 전화", "CALL"), ("119", "CALL"), ("카카오톡", "OPEN_APP"),
    ("유튜브 열어줘", "OPEN_APP"), ("카톡 켜", "OPEN_APP"), ("메모해 줘", "MEMO"),
    ("이건 메모야", "MEMO"), ("방금 말한 거 적어둬", "MEMO"),
    ("내일 3시 매주 목요일 회의", "TODO_ADD"), ("우산 챙기기", "TODO_ADD"),
    ("1번 지워줘", "TODO_CMD"), ("끝", "TODO_CMD"), ("다 지워", "TODO_CMD"),
    ("유튜브에서 고양이 찾아줘", "SEARCH"), ("네이버 검색", "SEARCH"),
]


def load_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            text, label = line.rsplit("\t", 1)
            if label not in LABELS:
                raise ValueError("알 수 없는 라벨: %s" % label)
            rows.append((text, LABELS.index(label)))
    return rows


def encode(rows, buckets):
    """샘플별 {bucket: 부호 합} 집계."""
    out = []
    for text, _ in rows:
        agg = {}
        for b, sg in hash_features(text, buckets):
            agg[b] = agg.get(b, 0) + sg
        out.append(agg)
    return out


def make_batch(encoded, idxs):
    m = len(idxs)
    width = max(1, max(len(encoded[i]) for i in idxs))
    idx = np.zeros((m, width), np.int64)
    sgn = np.zeros((m, width), np.float32)
    for r, i in enumerate(idxs):
        for c, (b, s) in enumerate(encoded[i].items()):
            idx[r, c] = b
            sgn[r, c] = s
    return idx, sgn


def train_model(rows, buckets, epochs, lr, l2, seed=7, batch=256, verbose=True):
    rng = np.random.default_rng(seed)
    C = len(LABELS)
    W = np.zeros((C, buckets), np.float32)
    enc = encode(rows, buckets)
    y = np.array([l for _, l in rows], np.int64)
    n = len(rows)
    order = np.arange(n)
    cls = np.arange(C)
    for ep in range(epochs):
        rng.shuffle(order)
        cur_lr = lr * (0.5 ** (ep / max(1.0, epochs / 6.0)))
        total = 0.0
        for st in range(0, n, batch):
            idxs = order[st:st + batch]
            idx, sgn = make_batch(enc, idxs)
            scores = (W[:, idx] * sgn).sum(axis=2).T
            scores -= scores.max(axis=1, keepdims=True)
            p = np.exp(scores)
            p /= p.sum(axis=1, keepdims=True)
            yy = y[idxs]
            total += float(-np.log(np.maximum(p[np.arange(len(idxs)), yy], 1e-9)).mean())
            g = p.copy()
            g[np.arange(len(idxs)), yy] -= 1.0
            flat = (cls[None, :, None] * buckets + idx[:, None, :]).ravel()
            wts = (g[:, :, None] * sgn[:, None, :]).ravel()
            dW = np.bincount(flat, weights=wts, minlength=C * buckets).reshape(C, buckets)
            W -= cur_lr * (dW.astype(np.float32) / len(idxs) + l2 * W)
        if verbose and (ep + 1) % 10 == 0:
            print("  epoch %2d/%d  loss %.4f" % (ep + 1, epochs, total / max(1, n // batch)))
    return W


def quantize(W):
    scale = float(np.max(np.abs(W))) / 127.0
    q = np.clip(np.rint(W / scale), -127, 127).astype(np.int8)
    return q, scale


def q_scores(q, scale, text, buckets):
    acc = np.zeros(q.shape[0], np.float64)
    for b, sg in hash_features(text, buckets):
        acc += sg * q[:, b]
    return scale * acc


def evaluate(get_scores, rows):
    C = len(LABELS)
    conf = np.zeros((C, C), np.int64)
    for text, y in rows:
        conf[y, int(np.argmax(get_scores(text)))] += 1
    acc = float(np.trace(conf) / max(1, conf.sum()))
    per = []
    for c in range(C):
        tp = conf[c, c]
        prec = tp / max(1, conf[:, c].sum())
        rec = tp / max(1, conf[c, :].sum())
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        per.append({"label": LABELS[c], "precision": float(prec), "recall": float(rec),
                    "f1": float(f1), "support": int(conf[c, :].sum())})
    return acc, per, conf


def fit_temp(q, scale, rows, buckets):
    s = np.array([q_scores(q, scale, t, buckets) for t, _ in rows])
    y = np.array([l for _, l in rows])
    best, best_nll = 4.0, 1e18
    for t in [0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16]:
        z = s * t
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        nll = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-9)).mean())
        if nll < best_nll:
            best, best_nll = t, nll
    return best


def save_model(path, q, scale, temp, buckets):
    labels = ("\n".join(LABELS)).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(MAGIC)
        fp.write(struct.pack("<ii", buckets, len(LABELS)))
        fp.write(struct.pack("<ff", float(scale), float(temp)))
        fp.write(struct.pack("<i", len(labels)))
        fp.write(labels)
        fp.write(q.tobytes(order="C"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "train.tsv"))
    ap.add_argument("--eval", default=os.path.join(HERE, "data", "test.tsv"))
    ap.add_argument("--buckets", type=int, default=65536)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.6)
    ap.add_argument("--l2", type=float, default=3e-4)
    ap.add_argument("--out", default=os.path.join(HERE, "model.bin"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    train_rows = load_tsv(args.data)
    test_rows = load_tsv(args.eval)
    print("학습 %d문장 / 평가 %d문장 / 버킷 %d" % (len(train_rows), len(test_rows), args.buckets))

    t0 = time.time()
    W = train_model(train_rows, args.buckets, args.epochs, args.lr, args.l2, args.seed)
    t_train = time.time() - t0
    q, scale = quantize(W)

    # 확신도 캘리브레이션(온도)은 학습셋 10%로 적합
    rng = np.random.default_rng(11)
    dev = [train_rows[i] for i in
           rng.choice(len(train_rows), max(50, len(train_rows) // 10), replace=False)]
    temp = fit_temp(q, scale, dev, args.buckets)
    save_model(args.out, q, scale, temp, args.buckets)

    def sc(text):
        return q_scores(q, scale, text, args.buckets)

    acc, per, conf = evaluate(sc, test_rows)
    acc_f, _, _ = evaluate(
        lambda t: sum((sg * W[:, b] for b, sg in hash_features(t, args.buckets)),
                      np.zeros(len(LABELS), np.float32)) * scale, test_rows)
    canon_hit = sum(1 for t, l in CANON if LABELS[int(np.argmax(sc(t)))] == l)
    size = os.path.getsize(args.out)

    from predict import IntentClassifier
    clf = IntentClassifier(args.out, adapt_path=None, load_adapt=False)
    times = []
    for text, _ in test_rows[:800]:
        s = time.perf_counter()
        clf.predict(text)
        times.append((time.perf_counter() - s) * 1000)
    times.sort()

    print("\n[결과]")
    print("학습 %.1fs | float acc %.4f | int8 acc %.4f | 대표예시 %d/%d" %
          (t_train, acc_f, acc, canon_hit, len(CANON)))
    print("model.bin %d bytes (%.1f KB) | buckets=%d | temp=%.1f | scale=%.5f" %
          (size, size / 1024, args.buckets, temp, scale))
    print("추론(순수 파이썬): 평균 %.3f ms | p95 %.3f ms | 최대 %.3f ms" %
          (sum(times) / len(times), times[int(len(times) * 0.95)], max(times)))
    print("\n%-10s %8s %8s %8s %6s" % ("class", "prec", "recall", "f1", "n"))
    for row in per:
        print("%-10s %8.4f %8.4f %8.4f %6d" % (row["label"], row["precision"],
                                                row["recall"], row["f1"], row["support"]))
    print("\n혼동행렬(행=정답, 열=예측):", LABELS)
    print(conf)

    metrics = {
        "buckets": args.buckets, "epochs": args.epochs, "model_bytes": size,
        "acc_int8": acc, "acc_float": acc_f, "canon": "%d/%d" % (canon_hit, len(CANON)),
        "train_seconds": round(t_train, 2), "temp": temp, "scale": scale,
        "per_class": per, "confusion": conf.tolist(), "labels": LABELS,
        "latency_ms_mean": sum(times) / len(times),
        "latency_ms_p95": times[int(len(times) * 0.95)],
        "train_lines": len(train_rows), "test_lines": len(test_rows),
    }
    with open(os.path.join(HERE, "metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)
    print("\n저장:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
