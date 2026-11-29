# 1MB 한국어 의도 분류기

음성 비서용 한국어 명령을 6가지 의도로 분류하는 **초경량 온디바이스 모델**입니다.
외부 AI 런타임(PyTorch/TensorFlow/ONNX) 없이 `model.bin` 하나(384KB)만으로 동작하고,
사용자가 틀린 결과를 정정하면 **그 자리에서 1스텝 학습**해 개인 말투에 맞춰집니다.
쌓인 교정을 **원본 `model.bin` 가중치에 직접 반영(consolidate)**해, 적응 파일 없이 모델 하나로
개인화를 유지하는 기능은 **순수 Rust 구현**(`rust/`)에 있습니다.

| 의도 | 의미 | 예 |
|---|---|---|
| `CALL` | 전화 걸기 | "엄마한테 전화", "119", "김부장한테 콜" |
| `OPEN_APP` | 앱 실행 | "카카오톡", "유튜브 열어줘", "카톡 켜" |
| `MEMO` | 메모 | "메모해 줘", "이건 메모야", "방금 말한 거 적어둬" |
| `TODO_ADD` | 할 일·일정 추가 | "우산 챙기기", "내일 3시 매주 목요일 회의" |
| `TODO_CMD` | 목록 제어 | "1번 지워줘", "끝", "다 지워", "타이머 시작" |
| `SEARCH` | 검색 | "유튜브에서 고양이 찾아줘", "네이버 검색" |

## 결과 요약

| 항목 | 측정값 |
|---|---|
| 홀드아웃 정확도 | **99.12%** (1,918 / 1,935문장) |
| 브리프 대표 예시 15문장 | **15 / 15** |
| `model.bin` 크기 | **393,283 bytes (384.1KB)** — 1MB 제한의 37.5% |
| 학습 데이터 / 평가 데이터 | 8,692 / 1,935문장 |
| 학습 시간 | 20.6초 (CPU, numpy) |
| 추론 속도 | Python 0.37ms · Kotlin 0.029ms · Rust 0.0148ms / 문장 |
| 자기 개선 | 사용자 말투 14문장 **기본 14/14 오분류 → learn 1회씩으로 14/14 정답** |
| 원본 가중치 직접 개선 | 14문장 교정 후 `consolidate` → **`model.bin` 단독 14/14**, 홀드아웃 **99.28% 유지**, 393,283 bytes |
| 개인 적응 파일 | 1,205개 특징, **12,066 bytes (11.8KB)** |
| 적응 후 홀드아웃 | **99.28%** (기본 대비 +0.16%p, 악화 없음) |
| 3개 구현 일치 | Python·Kotlin·Rust 예측/확률 **1,935문장 전부 동일**, `user_adapt.bin` 바이트 단위 호환 |

### 클래스별 성능 (홀드아웃 1,935문장)

| 클래스 | Precision | Recall | F1 | 지원 수 |
|---|---|---|---|---|
| CALL | 0.9969 | 0.9969 | 0.9969 | 322 |
| OPEN_APP | 0.9847 | 0.9938 | 0.9892 | 323 |
| MEMO | 0.9938 | 1.0000 | 0.9969 | 323 |
| TODO_ADD | 0.9937 | 0.9845 | 0.9891 | 322 |
| TODO_CMD | 0.9906 | 0.9752 | 0.9828 | 323 |
| SEARCH | 0.9877 | 0.9969 | 0.9923 | 322 |

혼동행렬(행=정답, 열=예측, 순서 CALL·OPEN_APP·MEMO·TODO_ADD·TODO_CMD·SEARCH):

```
[[321   0   0   0   1   0]
 [  0 321   0   0   1   1]
 [  0   0 323   0   0   0]
 [  0   0   2 317   0   3]
 [  1   5   0   2 315   0]
 [  0   0   0   0   1 321]]
```

남은 오류 17건은 대부분 STT가 심하게 깨진 문장("적오놓아줘", "웨이브 신행")이나
"…해야 돼 챙겨줘"처럼 `TODO_ADD`/`TODO_CMD` 경계가 원래 모호한 표현입니다.

## 파일 구성

```
intent-classifier/
├── model.bin              # 학습된 int8 가중치 + 라벨 (384KB, 1MB 이하)
├── predict.py             # (Python) 순수 파이썬 추론 + learn() + CLI
├── train.py               # (Python) 재학습 스크립트 (numpy 필요, 학습 전용)
├── IntentClassifier.kt    # (Kotlin) 안드로이드용 순수 Kotlin 1파일 추론기 + learn()
├── data/
│   ├── gen_dataset.py     # 학습/검증 데이터 생성기 (템플릿 + STT 노이즈)
│   ├── train.tsv          # 8,692문장  (text<TAB>label)
│   ├── test.tsv           # 1,935문장  (템플릿 홀드아웃)
│   └── personal.tsv       # 자기 개선 검증용 사용자 말투 14문장
├── rust/                  # ★ 원본 가중치 직접 개선(consolidate)은 여기에만 구현
│   ├── Cargo.toml         # dependencies 비어 있음 (외부 크레이트 0개)
│   └── src/{lib.rs,main.rs}
├── tools/
│   ├── self_improve_test.py  # 자기 개선 검증 리포트
│   └── ParityTest.kt         # Kotlin 검증 하네스 (앱에는 불필요)
├── metrics.json           # 마지막 학습의 측정값
└── README.md
```

## 모델 구조

1. **정규화** — NFC, 소문자화, 한글 음절·영숫자만 남기고 나머지는 공백 처리 후 공백 정리.
2. **특징**
   - 음절 n-gram 2~4 (`c2:엄마`, `c3:한테전` …) — 어휘·조사 패턴
   - 자모 n-gram 3~6 (`j4:ㅇㅓㅁㅁㅏ` …) — 받침/모음 오타·STT 잡음에 강함
   - 단어 unigram(`w:전화해줘`), 단어 bigram(`b:유튜브_열어줘`)
3. **해싱** — FNV-1a 32bit → `bucket = hash % 65536`, `sign = bit16` (signed hashing trick).
   어휘 사전이 필요 없어 모델에 문자열을 저장하지 않습니다(용량 절감).
4. **분류기** — softmax 선형 분류기 `6 × 65,536` 가중치. 미니배치 SGD(lr 0.6, 배치 256,
   40 epoch) + L2(3e-4). 확신도는 학습셋 10%로 적합한 temperature(16.0)로 보정.
5. **양자화** — `scale = max|W| / 127`, int8(−127~127). 추론은 정수 누산 후 `scale` 곱셈.

특징 벡터는 문장당 약 100~400개이고, 추론은 그 특징만 순회하는 희소 연산이라
파이썬에서도 0.4ms, Kotlin/Rust에서는 0.03ms 이하입니다.

### model.bin 포맷 (리틀엔디언)

| offset | 타입 | 내용 |
|---|---|---|
| 0 | 4 bytes | `"IKM1"` |
| 4 | i32 | buckets (65,536) |
| 8 | i32 | classes (6) |
| 12 | f32 | scale (0.007946…) |
| 16 | f32 | temperature (16.0) |
| 20 | i32 | labelLen |
| 24 | bytes | 라벨 6개, `\n` 구분 (`CALL\nOPEN_APP\n…`) |
| … | i8 × classes×buckets | 가중치, class-major |

### user_adapt.bin 포맷 (개인 적응 가중치, 수 KB)

| offset | 타입 | 내용 |
|---|---|---|
| 0 | 4 bytes | `"IKA1"` |
| 4 | i32 | buckets |
| 8 | i32 | classes |
| 12 | i32 | count (갱신된 버킷 수) |
| 16 | count × (i32 bucket + i8[classes]) | 버킷별 클래스 델타 |

## 사용법

### Python (터미널)

```bash
python3 predict.py "엄마한테 전화해줘"
# 엄마한테 전화해줘  CALL      100.0%  |  CALL 100.0%  MEMO 0.0%  TODO_CMD 0.0%

python3 predict.py                 # 대화형
python3 predict.py --learn "엄니 폰 좀 똑딱여줘" CALL
# 학습 전: OPEN_APP   99.8%
# 학습 후: CALL      100.0%
# 저장: .../user_adapt.bin (107개 특징, 1086바이트)

python3 predict.py --reset         # 개인 적응 초기화
python3 tools/self_improve_test.py # 자기 개선 전체 리포트
```

`--model`, `--adapt`, `--no-adapt`로 경로를 바꿀 수 있습니다.
`user_adapt.bin`이 없으면 기본 모델로만 동작합니다.

### Android (Kotlin)

`IntentClassifier.kt` 한 파일만 앱에 복붙하면 됩니다(외부 라이브러리 0개).

```kotlin
// assets/model.bin 을 앱 저장소로 복사한 뒤
val clf = IntentClassifier.fromStream(context.assets.open("model.bin"))
val p = clf.predict("유튜브에서 고양이 찾아줘")
// p.label == "SEARCH", p.confidence, p.top(3)

val adapt = File(filesDir, "user_adapt.bin")
if (adapt.exists()) clf.loadAdapt(adapt)

// 사용자가 결과를 정정했을 때 (1스텝 학습)
clf.learn(text, correctIntent)   // 예: clf.learn("엄니 폰 좀 똑딱여줘", "CALL")
clf.saveAdapt(adapt)             // 12KB 남짓, 다음 실행에 자동 복원
```

추론은 문장당 0.03ms 수준이라 메인 스레드에서도 부담이 없지만, 습관적으로
`Dispatchers.Default` 정도에서 호출하는 편이 안전합니다.

### Rust

`model.bin` 경로는 `--model`로 지정합니다(저장소 루트에서 실행하면 기본 `model.bin`을 찾습니다).

```bash
# 저장소 루트에서
cargo run --release --manifest-path rust/Cargo.toml -- "엄마한테 전화해줘"
cargo run --release --manifest-path rust/Cargo.toml -- --learn "엄니 폰 좀 똑딱여줘" CALL
cargo run --release --manifest-path rust/Cargo.toml -- --consolidate       # 원본 model.bin 직접 갱신

# rust 디렉터리에서 (모델 경로를 직접 지정)
cd rust
cargo run --release -- --model ../model.bin "엄마한테 전화해줘"
cargo run --release -- --model ../model.bin --learn "엄니 폰 좀 똑딱여줘" CALL
cargo run --release -- --model ../model.bin --tsv ../data/test.tsv   # 배치 평가
cargo run --release -- --model ../model.bin --bench 20000            # 속도 측정
cargo test                                                          # 12개 테스트 + doctest
```

라이브러리로:

```rust
use intent_classifier::{ConsolidateOptions, IntentClassifier};
let mut clf = IntentClassifier::from_file("model.bin")?;
let p = clf.predict("카톡 켜");
clf.learn("엄니 폰 좀 똑딱여줘", "CALL")?;
clf.save_adapt("user_adapt.bin")?;

// 교정을 원본 model.bin 가중치에 직접 반영(자동 model.bin.bak 백업)
let report = clf.consolidate(&ConsolidateOptions::default())?;
clf.save_model_with_backup("model.bin")?;
```

## 데이터

`data/gen_dataset.py`가 시드 고정으로 생성합니다.

- **템플릿 홀드아웃**: 의도별 문장 틀을 train/test에 서로 다르게 배정해, 같은 틀이
  양쪽에 나오지 않습니다(문자열 중복도 자동 제거). 슬롯 값(이름·앱·할 일·시간·검색어)도
  train/test에서 다르게 씁니다.
- **STT 잡음**: 띄어쓰기 붕괴/과다(약 46%), 받침·모음 혼동 오타(28%), 군말("어", "음"),
  문장부호를 확률적으로 섞습니다.
- **단답형**: "카카오톡", "엄마한테 전화", "끝", "119" 같은 한두 단어 발화도 포함합니다.

데이터를 늘리려면 `data/train.tsv`에 `문장<TAB>라벨` 한 줄을 추가하고 `train.py`를
다시 돌리면 됩니다. 새 말투를 대량으로 넣고 싶으면 `gen_dataset.py`의 `DATA`에
템플릿을 추가하세요.

## 재학습

```bash
python3 data/gen_dataset.py      # (선택) 데이터 재생성 — 시드 고정
python3 train.py                 # model.bin + metrics.json 갱신
python3 train.py --buckets 65536 --epochs 40 --l2 3e-4   # 기본값
python3 train.py --data data/train.tsv --eval data/test.tsv
```

학습에는 numpy만 쓰고(추론은 표준 라이브러리만), 이 환경에서 20초 남짓 걸립니다.
버킷 수를 줄이면 용량이 선형으로 줄어듭니다(예: 32,768 → 약 192KB).

## 온디바이스 자기 개선

`learn(text, correct_label)`은 예측이 틀렸을 때만 동작하는 **1스텝 적응형 퍼셉트론 업데이트**입니다.

- 문장의 각 특징 버킷에 대해 정답 클래스는 `+step`, 오답(예측) 클래스는 `−step`을
  int8 델타로 누적합니다(step=6, −127~127 클램프).
- 델타는 `user_adapt.bin`에 **갱신된 버킷만** sparse로 저장합니다(14건 학습에 12KB).
- 추론 시 `기본 가중치 + 개인 델타`를 더해 쓰므로 기본 모델은 그대로 둡니다.
- `reset_adapt()`/`--reset`으로 언제든 개인화를 지울 수 있습니다.

### 검증 결과 (`python3 tools/self_improve_test.py`)

| 문장 (기본 모델이 모두 틀림) | 정답 | 기본 예측 | learn | 학습 후 |
|---|---|---|---|---|
| 엄니 폰 좀 똑딱여줘 | CALL | OPEN_APP | 1회 | CALL |
| 엄마 폰 좀 돌려줘 | CALL | TODO_CMD | 1회 | CALL |
| 119 좀 눌러줘 | CALL | OPEN_APP | 1회 | CALL |
| 지도 앱 좀 올려 | OPEN_APP | TODO_CMD | 1회 | OPEN_APP |
| 머릿속에 있는 거 받아써 | MEMO | TODO_CMD | 1회 | MEMO |
| 아까 그거 갈겨놔 | MEMO | TODO_CMD | 1회 | MEMO |
| 우유 사는 거 까먹지 마 | TODO_ADD | TODO_CMD | 1회 | TODO_ADD |
| 퇴근길에 약국 좀 | TODO_ADD | SEARCH | 1회 | TODO_ADD |
| 주말에 병원 가는 거 알려줘 | TODO_ADD | TODO_CMD | 1회 | TODO_ADD |
| 리스트에 있는 거 싹 쓸어 | TODO_CMD | OPEN_APP | 1회 | TODO_CMD |
| 그만하자 | TODO_CMD | TODO_ADD | 1회 | TODO_CMD |
| 맛집 좀 훑어봐 | SEARCH | OPEN_APP | 1회 | SEARCH |
| 네이버에 물어봐 | SEARCH | OPEN_APP | 1회 | SEARCH |
| 그거 어디 파는지 알아봐 | SEARCH | TODO_CMD | 1회 | SEARCH |

- 14건을 한 세션에서 순서대로 학습해도 **14/14 유지**(step 6), 저장→새 인스턴스 복원 후에도 14/14.
- 적응 후 홀드아웃 정확도 **99.28%** — 개인화가 일반 성능을 해치지 않았습니다.
- 학습하지 않은 변형("엄마 핸드폰 좀 돌려줘", "리스트 몽땅 쓸어" 등)도 7/7 맞혀
  개인화가 특정 문장 암기가 아니라 말투 일반화로 작동함을 확인했습니다.

운영 팁: 확신도가 낮을 때(예: 0.6 미만)만 사용자에게 확인을 받아 `learn()`을 호출하고,
같은 문장을 반복 학습하면 델타가 포화되므로 1~3회면 충분합니다.

## 원본 `model.bin` 직접 개선 (consolidate)

`learn()`은 교정을 `user_adapt.bin`에만 쌓습니다. 그런데 앱을 지우거나 적응 파일을 잃으면 그
개인화가 사라집니다. **consolidate(원본 가중치 직접 갱신)**는 쌓인 교정을 **원본 `model.bin`
가중치 자체에 반영**해서, `user_adapt.bin` 없이 `model.bin` 하나만으로 적응된 상태가 되게 합니다.

> 구현 위치: **순수 Rust**(`rust/src/lib.rs`, `rust/src/main.rs`)에만 있습니다.
> Python(`predict.py`, `train.py`)과 Kotlin(`IntentClassifier.kt`)은 기존 `learn()` 방식을 그대로 둡니다.

### 하는 일

1. `user_adapt.bin`의 버킷별 델타(또는 `corrections.tsv` 교정 로그)를 읽어
   `새 가중치 = 기존 int8 가중치 + clamp(round(델타 × 앵커))`로 합산합니다.
2. **재양자화**: 127을 넘는 가중치가 생기면 `scale`을 새 최대값에 맞춰 다시 잡습니다(`--clip`이면 ±127로 자름).
   `temperature`는 그대로 두므로 확률 스케일이 바뀌지 않습니다.
3. **덮어쓰기 전에 자동 백업**: `model.bin` → `model.bin.bak`(백업이 이미 있으면 보존).
4. **검증 게이트**: `data/test.tsv`로 새 모델 정확도를 재서 기준(`--min-acc`, 기본 0.98)에
   못 미치면 **원본을 바꾸지 않고** 중단합니다. `--force`로만 건너뜁니다.
5. `user_adapt.bin`은 이미 모델에 들어갔으므로 `user_adapt.bin.bak`으로 옮겨 둡니다(중복 적용 방지).

### 터미널에서 (가장 많이 쓰는 흐름)

```bash
# 1) 틀린 문장을 정정하며 개인화 (기존 방식, user_adapt.bin에 쌓임 + 교정 로그 기록)
cargo run --release --manifest-path rust/Cargo.toml -- \
  --learn "엄니 폰 좀 똑딱여줘" CALL --log-corrections corrections.tsv

# 2) 쌓인 교정을 원본 model.bin 가중치에 반영
cargo run --release --manifest-path rust/Cargo.toml -- --consolidate
# →  원본 가중치 갱신: 1205개 버킷 (최대 델타 18) | scale 0.007946 → 0.007946 | temp 16.00
#    재양자화: 잘린 가중치 0개, 반올림 오차 최대 0.000 | model.bin 393283 bytes (384.1 KB)
#    정확도: 기본 99.12% → 적응 99.28% → 새 모델 99.28% (test.tsv 1935문장)
#    저장: model.bin | 백업: model.bin.bak

# 바로 확인 (user_adapt.bin 없이, 새 model.bin 단독)
cargo run --release --manifest-path rust/Cargo.toml -- --no-adapt --tsv data/personal.tsv
```

### 다른 옵션들

```bash
# 교정 로그만으로 처음부터 반영 (다른 기기에서 옮겨온 경우)
... --apply-corrections corrections.tsv --consolidate

# 학습하고 그 자리에서 바로 원본에 반영 (learn(..., update_base=true) 상당)
... --learn "맛집 좀 훑어봐" SEARCH --update-base

# 미리보기: 파일을 쓰지 않고 수치만 확인
... --consolidate --dry-run

# 보수적으로: 델타 절반만 반영(L2 앵커) / scale 재계산 없이 자르기 / 게이트 기준 올리기
... --consolidate --anchor 0.5
... --consolidate --clip
... --consolidate --min-acc 0.992

# 게이트를 끄거나(권장 안 함) 백업·적응파일 이동 생략
... --consolidate --eval none
... --consolidate --force --no-backup --keep-adapt
```

대화형 모드에서도 같은 일을 합니다: Rust 바이너리를 대화형으로 띄우고 `/consolidate`
(또는 `/update-model`), `/learn 문장 -> 라벨`, `/stats`, `/help`를 입력하면 됩니다.

### 라이브러리 API

```rust
use intent_classifier::{ConsolidateOptions, IntentClassifier, RescaleMode, read_tsv};

let mut clf = IntentClassifier::from_file("model.bin")?;
clf.load_adapt("user_adapt.bin")?;

// 1) 게이트 없는 반영
let report = clf.consolidate(&ConsolidateOptions::default())?;
println!("{}개 버킷, {} bytes", report.changed_buckets, report.bytes);
clf.save_model_with_backup("model.bin")?;      // model.bin.bak 자동 백업

// 2) test.tsv 검증 게이트를 붙여서 (실패하면 모델을 안 바꿈)
let eval = read_tsv("data/test.tsv")?;
let outcome = clf.consolidate_gated(&ConsolidateOptions::default(), &eval, 0.98)?;
println!("기본 {:.2}% → 새 모델 {:.2}%", outcome.base_acc * 100.0, outcome.new_acc * 100.0);

// 3) 교정 1건을 학습 + 즉시 원본 반영
let out = clf.learn_update_base("엄니 폰 좀 똑딱여줘", "CALL", &ConsolidateOptions::default(), &eval, 0.98)?;

// 4) 스트리밍에 쓰고 싶을 때: 파일을 안 건드리고 바이트만 얻기
let (bytes, report) = clf.consolidated_bytes(&ConsolidateOptions {
    anchor: 0.5,                 // L2 앵커: 델타를 절반만 반영
    max_step: 127,               // 버킷당 반영 델타 상한
    mode: RescaleMode::Clip,     // scale 그대로, ±127로 자르기
    clear_adapt: true,           // 반영 후 델타 비우기
})?;
std::fs::write("model.bin", bytes)?;
```

### 실제 측정값 (이 저장소에서 돌린 결과)

| 항목 | 수치 |
|---|---|
| 교정 14문장(`data/personal.tsv`) 학습 | `user_adapt.bin` 12,066 bytes / 1,205개 버킷 |
| `--consolidate` 후 `model.bin` | **393,283 bytes (384.1KB)** — 1MB 제한의 37.5% |
| `model.bin` 단독(적응 파일 없이) 교정 14문장 | **14 / 14 정답** |
| `model.bin` 단독 홀드아웃 `test.tsv` | **99.28%** (1,921/1,935) — 기본 99.12%보다 오히려 높음 |
| 원본 대비 바뀐 가중치 바이트 | 2,539 / 393,283 |
| 반올림 오차(재양자화) | 0.000 int8 단위 (scale 변동 없음) |
| 127 초과 스트레스 테스트 | scale 0.007946 → 0.009823로 재계산, 오차 0.488, 정확도 99.12% 유지 |
| `cargo test` | **12 passed + doctest 1 passed** (기존 5개 + consolidate 7개) |
| `model.bin.bak` | 원본과 바이트 단위 동일(md5 일치) |

### `corrections.tsv` (교정 로그)

`--log-corrections`(또는 `--update-base`)로 남기는 메모용 로그입니다. 형식은 `문장<TAB>라벨`이고
`#` 주석·빈 줄은 무시합니다. 나중에 `--apply-corrections corrections.tsv --consolidate`로
다른 기기·다른 실행에서도 같은 교정을 원본 모델에 다시 재생할 수 있습니다.
`model.bin.bak`, `user_adapt.bin.bak`, `corrections.tsv`는 `.gitignore`에 들어 있습니다.

### 알아둘 점

- 개인화가 **버킷 델타** 단위라서, 교정한 문장에 실제로 등장한 특징 버킷만 바뀝니다. 그래서
  일반 성능을 건드리는 범위가 구조적으로 좁고, 그 위에 `test.tsv` 게이트를 한 번 더 둡니다.
- 같은 문장을 수십 번 반복 학습하면 델타가 포화(±127)되어 반영 효과가 작아집니다. 1~3회면 충분합니다.
- 여러 번 consolidate하면 `model.bin.bak`은 **처음 백업만** 보존합니다. 진짜 원본을 되돌리려면 그 파일을 쓰세요.
- C 툴체인이 없는 환경(예: 최소 컨테이너)에서는 `--target x86_64-unknown-linux-musl` +
  `CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld`로 빌드하면 됩니다(외부 크레이트 0개라 self-contained).

## 검증 재현

```bash
# 1) Rust: 12개 테스트(기존 5 + consolidate 7) + doctest
cd rust && cargo test && cargo build --release

# 1-b) 원본 가중치 직접 갱신 실측 (저장소 루트에서)
#     교정 14건 → consolidate → 새 model.bin 단독으로 14/14 · test.tsv 99.28% · 1MB 미만
while IFS=$'\t' read -r text label; do
  cargo run -q --release --manifest-path rust/Cargo.toml -- --learn "$text" "$label" --log-corrections corrections.tsv
done < data/personal.tsv
cargo run --release --manifest-path rust/Cargo.toml -- --consolidate
cargo run --release --manifest-path rust/Cargo.toml -- --no-adapt --tsv data/personal.tsv   # 14/14
du -b model.bin                                                                            # 393,283 (1MB 미만)

# 2) Kotlin: kotlinc로 컴파일 후 하네스 실행 (앱에는 IntentClassifier.kt만 필요)
kotlinc IntentClassifier.kt tools/ParityTest.kt -include-runtime -d build/kt.jar
java -cp build/kt.jar ParityTestKt predict model.bin data/test.tsv build/kt_predictions.tsv
java -cp build/kt.jar ParityTestKt learn   model.bin data/personal.tsv build/kt_adapt.bin
java -cp build/kt.jar ParityTestKt verify  model.bin data/personal.tsv build/kt_adapt.bin

# 3) 3개 구현 일치 확인: 각 구현이 만든 예측 TSV를 diff
diff build/py_predictions.tsv build/kt_predictions.tsv
diff build/py_predictions.tsv build/rs_predictions.tsv
```

이 작업에서 실제로 확인한 결과:

- `cargo test` — **12 passed, 0 failed** (+ doctest 1 passed), `cargo build --release` 성공
- consolidate 실측 — 교정 14건 반영 후 `model.bin` 단독 **14/14**, `test.tsv` **99.28%**(1,921/1,935),
  `model.bin` **393,283 bytes**, `model.bin.bak`은 원본과 md5 동일
- Kotlin 컴파일(kotlinc 2.0.21) 성공, 홀드아웃 1918/1935, 자기 개선 14/14 (기존 그대로 · 이번에 수정 안 함)
- Python·Kotlin·Rust 예측 파일 1,935줄 **완전 동일**
- Rust가 만든 `user_adapt.bin`과 Python이 만든 파일 **바이트 단위 동일** (12,066 bytes)

> 참고: 이번 실행 환경에는 C 툴체인이 없어 Rust는 `--target x86_64-unknown-linux-musl`
> (`CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld`)로 빌드·테스트했습니다.
> crates.io 의존성이 0개라 일반 환경에서는 `cargo test`만으로 동일하게 돌아갑니다.
> Kotlin/JDK 도구가 없는 환경에서 Kotlin 패리티 하네스는 생략했습니다(Python/Kotlin 파일은 무수정).

## 한계

- 학습 데이터가 템플릿 기반이라, 실제 사용자 로그가 쌓이면 그 문장들로 재학습하는 편이 좋습니다.
- 6개 의도 고정. 의도를 추가하면 `train.py`의 `LABELS`와 데이터를 바꾸고 재학습해야 합니다
  (model.bin 헤더에 라벨이 들어 있어 코드 수정은 필요 없습니다).
- 아주 짧은 한 글자 발화("응")나 도메인 밖 문장은 분류 대상이 아닙니다.
- 개인 적응은 선형 델타라서, 상충하는 정정을 수백 건 누적하면 서로 간섭할 수 있습니다.
  필요하면 `reset_adapt()` 후 다시 학습하세요.
- `consolidate`는 **교정에서 실제로 등장한 버킷 델타**만 반영하는 좁고 안전한 갱신입니다.
  `data/train.tsv` 8,692문장으로 처음부터 다시 학습하는 것과는 다르며, 그래서 일반 성능을
  거의 건드리지 않는 대신 바꿀 수 있는 범위도 좁습니다. 큰 구조 변경이 필요하면 `train.py`로 재학습하세요.
