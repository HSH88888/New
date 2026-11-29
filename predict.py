#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""한국어 의도 분류기 - 순수 파이썬 추론 + 온디바이스 1스텝 자기 학습.

외부 라이브러리 0개(표준 라이브러리만). model.bin(<=1MB)을 읽어 의도를 분류하고,
learn()으로 사용자 말투에 맞춘 보정 가중치(user_adapt.bin)를 즉시 누적한다.

model.bin 형식(리틀엔디언):
  "IKM1" | i32 buckets | i32 classes | f32 scale | f32 temp | i32 labelLen |
  labelLen바이트(라벨을 '\n'로 연결) | int8 weights[classes*buckets] (class-major)

사용:
  python3 predict.py "엄마한테 전화해줘"
  python3 predict.py --learn "폰 좀 때려줘 엄마한테" CALL
  python3 predict.py            (대화형)
"""
import array
import math
import os
import struct
import sys
import unicodedata

MAGIC = b"IKM1"
ADAPT_MAGIC = b"IKA1"
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.bin")
DEFAULT_ADAPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_adapt.bin")

STEP = 6    # learn() 한 번에 특징 가중치에 더하는 int8 델타 크기

_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


# ---------------------------------------------------------------- 특징 추출
def normalize(text):
    """소문자화 + 한글 음절/영숫자/공백만 남기고 공백 정리 (Kotlin/Rust와 동일 규칙)."""
    text = unicodedata.normalize("NFC", text).lower()
    out = []
    for ch in text:
        if "a" <= ch <= "z" or "0" <= ch <= "9" or "\uac00" <= ch <= "\ud7a3" or ch.isspace():
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def jamo_string(compact):
    """한글 음절을 초성/중성/종성 자모로 풀어 쓴 문자열(종성 없음은 '·')."""
    out = []
    for ch in compact:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out.append(_CHO[code // 588])
            out.append(_JUNG[(code % 588) // 28])
            j = code % 28
            out.append(_JONG[j - 1] if j else "·")
        else:
            out.append(ch)
    return "".join(out)


def featurize(text):
    """음절 n-gram(2~4) + 자모 n-gram(3~6) + 단어 unigram + 단어 bigram."""
    s = normalize(text)
    compact = s.replace(" ", "")
    feats = []
    L = len(compact)
    for n in (2, 3, 4):
        for i in range(L - n + 1):
            feats.append("c%d:%s" % (n, compact[i:i + n]))
    toks = s.split()
    for i, tok in enumerate(toks):
        feats.append("w:" + tok)
        if i + 1 < len(toks):
            feats.append("b:" + tok + "_" + toks[i + 1])
    jam = jamo_string(compact)
    for n in (3, 4, 5, 6):
        for i in range(len(jam) - n + 1):
            feats.append("j%d:%s" % (n, jam[i:i + n]))
    return feats


def fnv1a(s):
    """UTF-8 바이트 기준 FNV-1a 32bit (Kotlin/Rust와 동일)."""
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def hash_features(text, buckets):
    """(버킷, 부호) 목록. signed hashing trick."""
    out = []
    for f in featurize(text):
        h = fnv1a(f)
        out.append((h % buckets, 1 if ((h >> 16) & 1) == 0 else -1))
    return out


# ---------------------------------------------------------------- 분류기
class IntentClassifier:
    def __init__(self, model_path=DEFAULT_MODEL, adapt_path=None, load_adapt=True):
        with open(model_path, "rb") as fp:
            data = fp.read()
        if data[:4] != MAGIC:
            raise ValueError("model.bin 형식이 아닙니다")
        off = 4
        self.buckets, self.classes = struct.unpack_from("<ii", data, off)
        off += 8
        self.scale, self.temp = struct.unpack_from("<ff", data, off)
        off += 8
        label_len = struct.unpack_from("<i", data, off)[0]
        off += 4
        self.labels = data[off:off + label_len].decode("utf-8").split("\n")
        off += label_len
        if len(self.labels) != self.classes:
            raise ValueError("라벨 수가 클래스 수와 다릅니다")
        need = self.classes * self.buckets
        raw = data[off:off + need]
        if len(raw) != need:
            raise ValueError("가중치 크기가 잘렸습니다")
        self.w = array.array("b")
        self.w.frombytes(raw)          # int8 signed
        self.delta = {}                # bucket -> list[int] (클래스별 int8 델타)
        self.adapt_path = adapt_path
        if load_adapt and adapt_path and os.path.exists(adapt_path):
            self.load_adapt(adapt_path)

    # -- 내부 ------------------------------------------------------------
    def _scores(self, text):
        acc = [0] * self.classes
        B = self.buckets
        w = self.w
        delta = self.delta
        for b, sg in hash_features(text, B):
            d = delta.get(b)
            if d is None:
                for c in range(self.classes):
                    acc[c] += sg * w[c * B + b]
            else:
                for c in range(self.classes):
                    acc[c] += sg * (w[c * B + b] + d[c])
        return [self.scale * v for v in acc]

    def _probs(self, scores):
        z = [s * self.temp for s in scores]
        m = max(z)
        ex = [math.exp(v - m) for v in z]
        total = sum(ex)
        return [v / total for v in ex]

    def _argmax(self, scores):
        best = 0
        for c in range(1, len(scores)):
            if scores[c] > scores[best]:
                best = c
        return best

    # -- 공개 API --------------------------------------------------------
    def predict(self, text):
        """(라벨, 확신도, {라벨: 확률}) 반환."""
        scores = self._scores(text)
        probs = self._probs(scores)
        k = self._argmax(scores)
        return self.labels[k], probs[k], dict(zip(self.labels, probs))

    def learn(self, text, label, step=STEP):
        """정정 피드백 1스텝(적응형 퍼셉트론 델타). 가중치가 바뀌면 True."""
        if label not in self.labels:
            raise ValueError("알 수 없는 의도: %s" % label)
        y = self.labels.index(label)
        pred = self._argmax(self._scores(text))
        if pred == y:
            return False
        agg = {}
        for b, sg in hash_features(text, self.buckets):
            agg[b] = agg.get(b, 0) + sg
        for b, sg in agg.items():
            d = self.delta.get(b)
            if d is None:
                d = [0] * self.classes
                self.delta[b] = d
            d[y] = _clamp8(d[y] + step * sg)
            d[pred] = _clamp8(d[pred] - step * sg)
        return True

    def adapt_size(self):
        return len(self.delta)

    def reset_adapt(self):
        self.delta = {}

    def save_adapt(self, path=None):
        path = path or self.adapt_path or DEFAULT_ADAPT
        out = bytearray(ADAPT_MAGIC)
        out += struct.pack("<iii", self.buckets, self.classes, len(self.delta))
        for b in sorted(self.delta):
            out += struct.pack("<i", b)
            out += bytes(_to_u8(v) for v in self.delta[b])
        with open(path, "wb") as fp:
            fp.write(out)
        self.adapt_path = path
        return path

    def load_adapt(self, path=None):
        path = path or self.adapt_path or DEFAULT_ADAPT
        with open(path, "rb") as fp:
            data = fp.read()
        if data[:4] != ADAPT_MAGIC:
            raise ValueError("user_adapt.bin 형식이 아닙니다")
        B, C, n = struct.unpack_from("<iii", data, 4)
        if B != self.buckets or C != self.classes:
            raise ValueError("모델과 적응 파일의 구조가 다릅니다")
        off = 16
        delta = {}
        for _ in range(n):
            b = struct.unpack_from("<i", data, off)[0]
            off += 4
            row = data[off:off + C]
            off += C
            delta[b] = [v - 256 if v > 127 else v for v in row]
        self.delta = delta
        self.adapt_path = path
        return len(delta)


def _clamp8(v):
    return -127 if v < -127 else (127 if v > 127 else v)


def _to_u8(v):
    return v & 0xFF


# ---------------------------------------------------------------- CLI
def _fmt(text, clf):
    label, conf, probs = clf.predict(text)
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
    return "%-10s %-9s %5.1f%%  |  %s" % (
        text, label, conf * 100,
        "  ".join("%s %.1f%%" % (k, v * 100) for k, v in top))


def main(argv):
    model = DEFAULT_MODEL
    adapt = DEFAULT_ADAPT
    args = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--model":
            model = argv[i + 1]; i += 2
        elif a == "--adapt":
            adapt = argv[i + 1]; i += 2
        elif a == "--no-adapt":
            adapt = None; i += 1
        elif a == "--reset":
            if adapt and os.path.exists(adapt):
                os.remove(adapt)
            print("적응 가중치를 초기화했습니다.")
            return 0
        else:
            args.append(a); i += 1

    clf = IntentClassifier(model, adapt)
    if not args:
        print("의도 분류기 (빈 줄=종료). 예: 엄마한테 전화해줘")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                break
            print("  " + _fmt(text, clf))
        return 0

    if args[0] in ("--learn", "-l") and len(args) >= 3:
        text = " ".join(args[1:-1])
        label = args[-1]
        before = clf.predict(text)
        clf.learn(text, label)
        for _ in range(2):                      # 최대 3회까지 스스로 보정
            if clf.predict(text)[0] == label:
                break
            clf.learn(text, label)
        after = clf.predict(text)
        print("학습 전: %-9s %.1f%%" % (before[0], before[1] * 100))
        print("학습 후: %-9s %.1f%%" % (after[0], after[1] * 100))
        if clf.adapt_path:
            clf.save_adapt()
            print("저장: %s (%d개 특징, %d바이트)" %
                  (clf.adapt_path, clf.adapt_size(), os.path.getsize(clf.adapt_path)))
        return 0

    for text in args:
        print(_fmt(text, clf))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
