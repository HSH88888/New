#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""온디바이스 자기 개선(online self-improvement) 검증.

1) 기본 모델의 홀드아웃 정확도와, 사용자 특유 말투 14문장의 오분류를 확인
2) 문장마다 새 분류기로 learn()을 1~3회 호출해 정확히 맞히는지 측정
3) 한 세션에서 14건을 순서대로 교정 → user_adapt.bin 저장 → 새 프로세스에서 복원
4) 적응 후에도 홀드아웃 정확도가 유지되는지 확인

실행: python3 tools/self_improve_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from predict import IntentClassifier  # noqa: E402


def read_tsv(name):
    rows = []
    with open(os.path.join(HERE, "data", name), encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if line:
                text, label = line.rsplit("\t", 1)
                rows.append((text, label))
    return rows


def accuracy(clf, rows):
    hit = sum(1 for t, l in rows if clf.predict(t)[0] == l)
    return hit, len(rows)


def main():
    model = os.path.join(HERE, "model.bin")
    test = read_tsv("test.tsv")
    probes = read_tsv("personal.tsv")

    base = IntentClassifier(model, adapt_path=None, load_adapt=False)
    hit, total = accuracy(base, test)
    print("== 1. 기본 모델 ==")
    print("홀드아웃 정확도: %d/%d = %.2f%%" % (hit, total, hit * 100.0 / total))
    print("사용자 말투 14문장:")
    wrong = 0
    for text, label in probes:
        pred, conf, _ = base.predict(text)
        bad = pred != label
        wrong += bad
        print("  %-26s 정답 %-9s → 예측 %-9s (%.1f%%) %s"
              % (text, label, pred, conf * 100, "✗" if bad else "○"))
    print("  → 기본 모델이 틀린 문장: %d/%d\n" % (wrong, len(probes)))

    print("== 2. 문장별 독립 학습 (learn 1~3회) ==")
    calls_total = 0
    for text, label in probes:
        clf = IntentClassifier(model, adapt_path=None, load_adapt=False)
        before, bconf, _ = clf.predict(text)
        calls = 0
        while calls < 3 and clf.predict(text)[0] != label:
            clf.learn(text, label)
            calls += 1
        after, aconf, _ = clf.predict(text)
        calls_total += calls
        print("  %-26s %-9s→%-9s  learn %d회  →  %-9s (%.1f%%)"
              % (text, before, label, calls, after, aconf * 100))
    print("  → 총 learn 호출 %d회 (평균 %.1f회/문장)\n" % (calls_total, calls_total / len(probes)))

    print("== 3. 한 세션 누적 학습 + 저장/복원 ==")
    sess = IntentClassifier(model, adapt_path=None, load_adapt=False)
    for text, label in probes:
        sess.learn(text, label)
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    path = os.path.join(HERE, "build", "user_adapt.bin")
    sess.save_adapt(path)
    ok_sess = sum(1 for t, l in probes if sess.predict(t)[0] == l)
    size = os.path.getsize(path)
    print("  누적 학습 후 정답: %d/%d, 적응 특징 %d개, user_adapt.bin %d바이트 (%.1fKB)"
          % (ok_sess, len(probes), sess.adapt_size(), size, size / 1024))

    restored = IntentClassifier(model, adapt_path=path)      # 새 인스턴스가 파일에서 복원
    ok_res = sum(1 for t, l in probes if restored.predict(t)[0] == l)
    print("  user_adapt.bin 재로딩 후 정답: %d/%d" % (ok_res, len(probes)))

    hit2, total2 = accuracy(restored, test)
    print("  적응 후 홀드아웃 정확도: %d/%d = %.2f%% (기본 대비 %+.2f%%p)\n"
          % (hit2, total2, hit2 * 100.0 / total2,
             hit2 * 100.0 / total2 - hit * 100.0 / total))

    print("== 4. 적응이 다른 문장으로 일반화되는지 ==")
    variants = [
        ("엄니한테 폰 좀 똑딱여", "CALL"),
        ("엄마 핸드폰 좀 돌려줘", "CALL"),
        ("지도 어플 좀 올려봐", "OPEN_APP"),
        ("아까 그거 갈겨", "MEMO"),
        ("퇴근길에 편의점 좀", "TODO_ADD"),
        ("리스트 몽땅 쓸어", "TODO_CMD"),
        ("맛집 좀 훑어", "SEARCH"),
    ]
    for text, label in variants:
        before = base.predict(text)
        after = restored.predict(text)
        mark = "✓" if after[0] == label else "·"
        print("  %-24s 정답 %-9s 기본 %-9s → 적응 후 %-9s %s"
              % (text, label, before[0], after[0], mark))
    return 0


if __name__ == "__main__":
    sys.exit(main())
