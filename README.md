# 1MB 한국어 의도 분류기

음성 비서용 한국어 명령을 6가지 의도로 분류하는 **초경량 온디바이스 모델**입니다.
외부 AI 런타임(PyTorch/TensorFlow/ONNX) 없이 `model.bin` 하나(384KB)만으로 동작하고,
사용자가 틀린 결과를 정정하면 **그 자리에서 1스텝 학습**해 개인 말투에 맞춰집니다.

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
├── predict.py             # 순수 파이썬 추론 + learn() + CLI (표준 라이브러리만)
├── train.py               # 재학습 스크립트 (numpy 필요, 학습 전용)
├── IntentClassifier.kt    # 안드로이드용 순수 Kotlin 1파일 추론기 + learn()
├── data/
│   ├── gen_dataset.py     # 학습/검증 데이터 생성기 (템플릿 + STT 노이즈)
│   ├── train.tsv          # 8,692문장  (text<TAB>label)
│   ├── test.tsv           # 1,935문장  (템플릿 홀드아웃)
│   └── personal.tsv       # 자기 개선 검증용 사용자 말투 14문장
├── rust/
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

```bash
cd rust
cargo run --release -- "엄마한테 전화해줘"
cargo run --release -- --learn "엄니 폰 좀 똑딱여줘" CALL
cargo run --release -- --tsv ../data/test.tsv        # 배치 평가
cargo run --release -- --bench 20000                 # 속도 측정
cargo test                                           # 5개 테스트 + doctest
```

라이브러리로:

```rust
use intent_classifier::IntentClassifier;
let mut clf = IntentClassifier::from_file("model.bin")?;
let p = clf.predict("카톡 켜");
clf.learn("엄니 폰 좀 똑딱여줘", "CALL")?;
clf.save_adapt("user_adapt.bin")?;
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

## 검증 재현

```bash
# 1) Rust: 5개 테스트 + doctest
cd rust && cargo test && cargo build --release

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

- `cargo test` — 5 passed, 0 failed (+ doctest 1 passed), `cargo build --release` 성공
- Kotlin 컴파일(kotlinc 2.0.21) 성공, 홀드아웃 1918/1935, 자기 개선 14/14
- Python·Kotlin·Rust 예측 파일 1,935줄 **완전 동일**
- Rust가 만든 `user_adapt.bin`과 Python이 만든 파일 **바이트 단위 동일** (12,066 bytes)

## 한계

- 학습 데이터가 템플릿 기반이라, 실제 사용자 로그가 쌓이면 그 문장들로 재학습하는 편이 좋습니다.
- 6개 의도 고정. 의도를 추가하면 `train.py`의 `LABELS`와 데이터를 바꾸고 재학습해야 합니다
  (model.bin 헤더에 라벨이 들어 있어 코드 수정은 필요 없습니다).
- 아주 짧은 한 글자 발화("응")나 도메인 밖 문장은 분류 대상이 아닙니다.
- 개인 적응은 선형 델타라서, 상충하는 정정을 수백 건 누적하면 서로 간섭할 수 있습니다.
  필요하면 `reset_adapt()` 후 다시 학습하세요.
