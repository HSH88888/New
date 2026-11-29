//! 1MB 한국어 의도 분류기 — 순수 Rust, 외부 크레이트 0개.
//!
//! `model.bin`(<=1MB)만 읽어 추론하고, [`IntentClassifier::learn`]으로 사용자 말투
//! 보정 가중치(`user_adapt.bin`)를 1스텝씩 누적한다.
//!
//! 나아가 [`IntentClassifier::consolidate`]는 그 보정치를 **원본 `model.bin` 가중치 자체에
//! 반영(full-weight update)**해, `user_adapt.bin` 없이도 새 `model.bin` 하나로 적응된
//! 상태가 되도록 한다. 덮어쓰기 전에 `model.bin.bak` 백업을 남기고, 재양자화 후
//! `test.tsv` 검증 게이트로 정확도 하락을 막는다.
//!
//! model.bin (리틀엔디언):
//!   "IKM1" | i32 buckets | i32 classes | f32 scale | f32 temp | i32 labelLen |
//!   labelLen바이트('\n'로 연결된 라벨) | int8 weights[classes*buckets] (class-major)
//!
//! user_adapt.bin:
//!   "IKA1" | i32 buckets | i32 classes | i32 count | count*(i32 bucket + int8[classes])
//!
//! 사용 예:
//! ```no_run
//! use intent_classifier::{ConsolidateOptions, IntentClassifier};
//! let mut clf = IntentClassifier::from_file("model.bin").unwrap();
//! let p = clf.predict("엄마한테 전화해줘");
//! assert_eq!(p.label, "CALL");
//! clf.learn("엄니 폰 좀 똑딱여줘", "CALL").unwrap();
//! clf.save_adapt("user_adapt.bin").unwrap();
//!
//! // 보정치를 원본 가중치에 직접 반영하고 새 model.bin으로 저장(자동 백업)
//! let report = clf.consolidate(&ConsolidateOptions::default()).unwrap();
//! clf.save_model_with_backup("model.bin").unwrap();
//! println!("{}개 버킷 갱신", report.changed_buckets);
//! ```

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"IKM1";
pub const ADAPT_MAGIC: &[u8; 4] = b"IKA1";
/// learn() 한 번에 특징 가중치에 더하는 int8 델타 크기.
pub const STEP: i32 = 6;

const CHO: &str = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ";
const JUNG: &str = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ";
const JONG: &str = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ";

/// 추론 결과.
#[derive(Debug, Clone)]
pub struct Prediction {
    pub label: String,
    pub confidence: f32,
    pub probs: Vec<f32>,
}

/// 재양자화 방식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RescaleMode {
    /// 최대 절댓값에 맞춰 scale까지 다시 계산(기본). 127을 넘는 가중치가 생기면 전체를 비례 축소.
    Scale,
    /// scale은 그대로 두고 ±127로 자른다(변경 버킷만 손대므로 기존 가중치가 1비트도 안 바뀜).
    Clip,
}

/// 원본 가중치 직접 갱신(`consolidate`) 옵션.
#[derive(Debug, Clone, Copy)]
pub struct ConsolidateOptions {
    /// L2 앵커: 누적 델타를 원본에 반영하는 비율(0.0~1.0). 1.0이면 전부 반영,
    /// 0.5면 절반만 반영해 과적합·망각을 더 보수적으로 막는다.
    pub anchor: f32,
    /// 버킷당 반영 델타 상한(int8 단위). 기본 127.
    pub max_step: i32,
    /// 재양자화 방식.
    pub mode: RescaleMode,
    /// 반영 후 메모리의 델타를 비울지 여부(기본 true — 두 번 반영 방지).
    pub clear_adapt: bool,
}

impl Default for ConsolidateOptions {
    fn default() -> Self {
        Self { anchor: 1.0, max_step: 127, mode: RescaleMode::Scale, clear_adapt: true }
    }
}

/// `consolidate` 실행 결과(수치 보고용).
#[derive(Debug, Clone)]
pub struct ConsolidateReport {
    /// 원본 가중치가 바뀐 버킷 수.
    pub changed_buckets: usize,
    /// 반영된 델타의 최대 절댓값.
    pub max_delta: i32,
    /// ±127로 잘린 가중치 수.
    pub clipped: usize,
    /// 반영 전 scale.
    pub old_scale: f32,
    /// 재양자화 후 scale.
    pub new_scale: f32,
    /// 새 model.bin 크기(바이트).
    pub bytes: usize,
    /// 반영 후 temperature(가중치가 실제 값으로 바뀌므로 보통 그대로).
    pub temp: f32,
    /// 재양자화 반올림 오차의 최대값(int8 단위, 1.0 = 가중치 한 칸).
    pub max_round_err: f32,
}

/// `consolidate` + 검증 게이트 결과.
#[derive(Debug, Clone)]
pub struct ConsolidateOutcome {
    pub report: ConsolidateReport,
    /// 반영 전(순수 기본 모델) 평가 정확도.
    pub base_acc: f64,
    /// 반영 전(델타 적용 상태) 평가 정확도.
    pub adapted_acc: f64,
    /// 반영 후 새 모델 단독 평가 정확도.
    pub new_acc: f64,
}

/// `learn(..., update_base=true)` 결과.
#[derive(Debug, Clone)]
pub struct LearnOutcome {
    /// 이번 학습으로 델타가 바뀌었는지.
    pub learned: bool,
    /// 원본 가중치 반영까지 했으면 그 결과.
    pub consolidated: Option<ConsolidateOutcome>,
}

/// 한국어 의도 분류기.
#[derive(Clone)]
pub struct IntentClassifier {
    buckets: usize,
    classes: usize,
    scale: f32,
    temp: f32,
    labels: Vec<String>,
    weights: Vec<i8>,
    delta: HashMap<usize, Vec<i32>>,
}

impl IntentClassifier {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 4 || &data[0..4] != MAGIC {
            return Err("model.bin 형식이 아닙니다".to_string());
        }
        let mut off = 4usize;
        let buckets = read_i32(data, &mut off)? as usize;
        let classes = read_i32(data, &mut off)? as usize;
        let scale = read_f32(data, &mut off)?;
        let temp = read_f32(data, &mut off)?;
        let label_len = read_i32(data, &mut off)? as usize;
        if buckets == 0 || classes == 0 {
            return Err("model.bin 헤더가 올바르지 않습니다".to_string());
        }
        let labels = String::from_utf8(read_slice(data, &mut off, label_len)?.to_vec())
            .map_err(|_| "라벨 인코딩 오류".to_string())?
            .split('\n')
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        if labels.len() != classes {
            return Err("라벨 수가 클래스 수와 다릅니다".to_string());
        }
        let need = classes * buckets;
        let weights = read_slice(data, &mut off, need)?
            .iter()
            .map(|b| *b as i8)
            .collect::<Vec<i8>>();
        Ok(Self { buckets, classes, scale, temp, labels, weights, delta: HashMap::new() })
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("model.bin 읽기 실패: {e}"))?;
        Self::from_bytes(&data)
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// 버킷 수.
    pub fn buckets(&self) -> usize {
        self.buckets
    }

    /// 클래스 수.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// 현재 양자화 scale.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// 현재 temperature.
    pub fn temp(&self) -> f32 {
        self.temp
    }

    /// int8 가중치(클래스 메이저) 참조.
    pub fn weights(&self) -> &[i8] {
        &self.weights
    }

    pub fn predict(&self, text: &str) -> Prediction {
        let s = self.scores(text);
        let probs = self.probs(&s);
        let mut k = 0usize;
        for c in 1..self.classes {
            if probs[c] > probs[k] {
                k = c;
            }
        }
        Prediction { label: self.labels[k].clone(), confidence: probs[k], probs }
    }

    /// 정정 피드백 1스텝(적응형 퍼셉트론 델타). 이미 맞히면 false.
    pub fn learn(&mut self, text: &str, label: &str) -> Result<bool, String> {
        self.learn_with_step(text, label, STEP)
    }

    pub fn learn_with_step(&mut self, text: &str, label: &str, step: i32) -> Result<bool, String> {
        let y = self
            .labels
            .iter()
            .position(|l| l == label)
            .ok_or_else(|| format!("알 수 없는 의도: {label}"))?;
        let pred = argmax(&self.scores(text));
        if pred == y {
            return Ok(false);
        }
        let mut agg: HashMap<usize, i32> = HashMap::new();
        for f in featurize(text) {
            let h = fnv1a(&f);
            *agg.entry(bucket(h, self.buckets)).or_insert(0) += sign(h);
        }
        for (b, sg) in agg {
            let row = self.delta.entry(b).or_insert_with(|| vec![0i32; self.classes]);
            row[y] = clamp8(row[y] + step * sg);
            row[pred] = clamp8(row[pred] - step * sg);
        }
        Ok(true)
    }

    pub fn adapt_len(&self) -> usize {
        self.delta.len()
    }

    pub fn reset_adapt(&mut self) {
        self.delta.clear();
    }

    pub fn save_adapt<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let mut out = Vec::with_capacity(16 + self.delta.len() * (4 + self.classes));
        out.extend_from_slice(ADAPT_MAGIC);
        out.extend_from_slice(&(self.buckets as i32).to_le_bytes());
        out.extend_from_slice(&(self.classes as i32).to_le_bytes());
        out.extend_from_slice(&(self.delta.len() as i32).to_le_bytes());
        let mut keys: Vec<&usize> = self.delta.keys().collect();
        keys.sort();
        for b in keys {
            out.extend_from_slice(&(*b as i32).to_le_bytes());
            for v in &self.delta[b] {
                out.push((*v as i8) as u8);
            }
        }
        fs::write(path, out).map_err(|e| format!("user_adapt.bin 저장 실패: {e}"))
    }

    pub fn load_adapt<P: AsRef<Path>>(&mut self, path: P) -> Result<usize, String> {
        let data = fs::read(path).map_err(|e| format!("user_adapt.bin 읽기 실패: {e}"))?;
        if data.len() < 4 || &data[0..4] != ADAPT_MAGIC {
            return Err("user_adapt.bin 형식이 아닙니다".to_string());
        }
        let mut off = 4usize;
        let b = read_i32(&data, &mut off)? as usize;
        let c = read_i32(&data, &mut off)? as usize;
        let n = read_i32(&data, &mut off)? as usize;
        if b != self.buckets || c != self.classes {
            return Err("모델과 적응 파일의 구조가 다릅니다".to_string());
        }
        let mut map = HashMap::with_capacity(n * 2);
        for _ in 0..n {
            let key = read_i32(&data, &mut off)? as usize;
            let row = read_slice(&data, &mut off, c)?
                .iter()
                .map(|v| *v as i8 as i32)
                .collect::<Vec<i32>>();
            map.insert(key, row);
        }
        self.delta = map;
        Ok(n)
    }

    // ------------------------------------------------------------ 원본 가중치 직접 갱신
    /// 현재 가중치·scale·temp·라벨을 `model.bin` 바이트로 직렬화한다.
    pub fn to_model_bytes(&self) -> Vec<u8> {
        let label_bytes = self.labels.join("\n").into_bytes();
        let mut out = Vec::with_capacity(24 + label_bytes.len() + self.weights.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.buckets as i32).to_le_bytes());
        out.extend_from_slice(&(self.classes as i32).to_le_bytes());
        out.extend_from_slice(&self.scale.to_le_bytes());
        out.extend_from_slice(&self.temp.to_le_bytes());
        out.extend_from_slice(&(label_bytes.len() as i32).to_le_bytes());
        out.extend_from_slice(&label_bytes);
        out.extend(self.weights.iter().map(|v| *v as u8));
        out
    }

    /// 현재 가중치를 `model.bin`으로 저장한다(백업 없음). 저장한 파일 크기를 돌려준다.
    pub fn save_model<P: AsRef<Path>>(&self, path: P) -> Result<usize, String> {
        let bytes = self.to_model_bytes();
        fs::write(&path, &bytes).map_err(|e| format!("model.bin 저장 실패: {e}"))?;
        Ok(bytes.len())
    }

    /// 원본 `model.bin`을 덮어쓰기 전에 `model.bin.bak`으로 백업한 뒤 저장한다.
    /// (백업 파일이 이미 있으면 덮어쓰지 않고 그대로 둔다 — "가장 깨끗한 원본" 보존)
    pub fn save_model_with_backup<P: AsRef<Path>>(&self, path: P) -> Result<usize, String> {
        let path = path.as_ref();
        if path.exists() {
            let backup = backup_path(path);
            if !backup.exists() {
                fs::copy(path, &backup).map_err(|e| {
                    format!("model.bin.bak 백업 실패: {e}")
                })?;
            }
        }
        self.save_model(path)
    }

    /// 지금까지의 `user_adapt.bin` 델타를 원본 가중치에 반영(베이크)한 `model.bin` 바이트를
    /// 만든다. 모델 상태는 바꾸지 않으므로 미리보기·검증에 안전하게 쓸 수 있다.
    ///
    /// - 각 버킷의 새 가중치 = `기존 int8 가중치 + clamp(round(델타 × anchor))`
    ///   → 원본 값과 같은 int8 단위로 합산되므로 적응된 점수가 그대로 보존된다.
    /// - 재양자화: 127을 넘는 가중치가 생기면(`Scale`) scale을 새 최댓값에 맞춰 다시 잡고,
    ///   반올림 오차를 보고한다. `Clip`이면 scale을 두고 ±127로 자른다.
    /// - `temperature`는 그대로 둔다(가중치가 실제 값으로 바뀌고 scale이 따라가므로 확률 스케일 불변).
    pub fn consolidated_bytes(
        &self,
        opts: &ConsolidateOptions,
    ) -> Result<(Vec<u8>, ConsolidateReport), String> {
        if !(0.0..=1.0).contains(&opts.anchor) {
            return Err("--anchor는 0.0~1.0 사이여야 합니다".to_string());
        }
        let c_n = self.classes;
        let b_n = self.buckets;
        let mut touched: Vec<(usize, Vec<i32>)> = Vec::with_capacity(self.delta.len());
        let mut max_delta = 0i32;
        for (&b, d) in self.delta.iter() {
            if b >= b_n {
                return Err(format!("델타 버킷 {b}이 모델 범위를 벗어났습니다"));
            }
            let mut row = Vec::with_capacity(c_n);
            let mut any = false;
            for c in 0..c_n {
                let dv = ((d[c] as f32) * opts.anchor).round() as i32;
                let dv = dv.clamp(-opts.max_step, opts.max_step);
                if dv != 0 {
                    any = true;
                    max_delta = max_delta.max(dv.abs());
                }
                row.push(self.weights[c * b_n + b] as i32 + dv);
            }
            if any {
                touched.push((b, row));
            }
        }

        // 기존 최대 절댓값(변경되지 않는 버킷까지 포함)을 먼저 구한다.
        let mut max_abs = 0i32;
        for &w in &self.weights {
            max_abs = max_abs.max((w as i32).abs());
        }
        for (_, row) in &touched {
            for v in row {
                max_abs = max_abs.max(v.abs());
            }
        }

        let old_scale = self.scale;
        let new_scale = if opts.mode == RescaleMode::Clip {
            old_scale
        } else if max_abs == 0 {
            old_scale
        } else {
            old_scale * (max_abs as f32) / 127.0
        };
        // int8 값 → 새 int8 값 변환 배율
        let factor = if opts.mode == RescaleMode::Clip {
            1.0f32
        } else if max_abs == 0 {
            1.0
        } else {
            127.0 / (max_abs as f32)
        };

        let mut weights = Vec::with_capacity(self.weights.len());
        let mut new_rows: HashMap<usize, &Vec<i32>> = HashMap::with_capacity(touched.len());
        for (b, row) in &touched {
            new_rows.insert(*b, row);
        }
        let mut clipped = 0usize;
        let mut max_round_err = 0f32;
        for c in 0..c_n {
            for b in 0..b_n {
                let q = match new_rows.get(&b) {
                    None => {
                        let v = self.weights[c * b_n + b] as f32;
                        let q = (v * factor).round();
                        if q.abs() > 127.0 {
                            clipped += 1;
                        }
                        q.clamp(-127.0, 127.0) as i8
                    }
                    Some(row) => {
                        let v = row[c] as f32;
                        let q = (v * factor).round();
                        if q.abs() > 127.0 {
                            clipped += 1;
                        }
                        let q = q.clamp(-127.0, 127.0);
                        // 새 int8을 다시 옛 int8 단위로 환산한 반올림 오차
                        let back = q * (new_scale / old_scale);
                        max_round_err = max_round_err.max((back - v).abs());
                        q as i8
                    }
                };
                weights.push(q);
            }
        }

        let baked = IntentClassifier {
            buckets: b_n,
            classes: c_n,
            scale: new_scale,
            temp: self.temp,
            labels: self.labels.clone(),
            weights,
            delta: HashMap::new(),
        };
        let bytes = baked.to_model_bytes();
        let report = ConsolidateReport {
            changed_buckets: touched.len(),
            max_delta,
            clipped,
            old_scale,
            new_scale,
            bytes: bytes.len(),
            temp: baked.temp,
            max_round_err,
        };
        Ok((bytes, report))
    }

    /// `user_adapt.bin` 델타를 원본 가중치 자체에 반영한다(모델 상태를 새 가중치로 교체).
    /// 디스크에는 쓰지 않는다 — 저장은 [`IntentClassifier::save_model_with_backup`]으로 한다.
    pub fn consolidate(
        &mut self,
        opts: &ConsolidateOptions,
    ) -> Result<ConsolidateReport, String> {
        let (bytes, report) = self.consolidated_bytes(opts)?;
        let baked = IntentClassifier::from_bytes(&bytes)?;
        let keep = if opts.clear_adapt { HashMap::new() } else { self.delta.clone() };
        self.scale = baked.scale;
        self.temp = baked.temp;
        self.weights = baked.weights;
        self.delta = keep;
        Ok(report)
    }

    /// 검증 게이트가 붙은 `consolidate`.
    /// `eval`로 새 모델 정확도를 재고, `min_acc`에 못 미치면 **모델을 바꾸지 않고** 오류를 돌려준다
    /// (치명적 망각 방지). 성공하면 `self`가 새 가중치가 된다.
    pub fn consolidate_gated(
        &mut self,
        opts: &ConsolidateOptions,
        eval: &[(String, String)],
        min_acc: f64,
    ) -> Result<ConsolidateOutcome, String> {
        let base_acc = {
            let mut clean = self.clone();
            clean.reset_adapt();
            clean.accuracy(eval)
        };
        let adapted_acc = self.accuracy(eval);
        let (bytes, report) = self.consolidated_bytes(opts)?;
        let baked = IntentClassifier::from_bytes(&bytes)?;
        let new_acc = baked.accuracy(eval);
        if new_acc + 1e-9 < min_acc {
            return Err(format!(
                "검증 게이트 실패: 새 모델 정확도 {:.2}% < 기준 {:.2}% (기본 {:.2}%, 적응 {:.2}%) — 원본을 바꾸지 않았습니다. --force로 강제할 수 있습니다.",
                new_acc * 100.0,
                min_acc * 100.0,
                base_acc * 100.0,
                adapted_acc * 100.0
            ));
        }
        self.scale = baked.scale;
        self.temp = baked.temp;
        self.weights = baked.weights;
        if opts.clear_adapt {
            self.delta.clear();
        }
        Ok(ConsolidateOutcome { report, base_acc, adapted_acc, new_acc })
    }

    /// 교정 1건을 학습하고 곷바로 원본 가중치에 반영한다 (`learn(..., update_base=true)` 상당).
    /// `eval`이 비어 있으면 검증 게이트 없이 반영한다.
    pub fn learn_update_base(
        &mut self,
        text: &str,
        label: &str,
        opts: &ConsolidateOptions,
        eval: &[(String, String)],
        min_acc: f64,
    ) -> Result<LearnOutcome, String> {
        let learned = self.learn(text, label)?;
        // 1스텝으로 안 맞히는 문장은 최대 3회까지 보정한다.
        let mut learned = learned;
        let mut calls = 1;
        while calls < 3 && self.predict(text).label != label {
            learned |= self.learn(text, label)?;
            calls += 1;
        }
        if self.delta.is_empty() {
            return Ok(LearnOutcome { learned, consolidated: None });
        }
        let consolidated = if eval.is_empty() {
            let (bytes, report) = self.consolidated_bytes(opts)?;
            let baked = IntentClassifier::from_bytes(&bytes)?;
            self.scale = baked.scale;
            self.temp = baked.temp;
            self.weights = baked.weights;
            if opts.clear_adapt {
                self.delta.clear();
            }
            Some(ConsolidateOutcome {
                report,
                base_acc: f64::NAN,
                adapted_acc: f64::NAN,
                new_acc: f64::NAN,
            })
        } else {
            Some(self.consolidate_gated(opts, eval, min_acc)?)
        };
        Ok(LearnOutcome { learned, consolidated })
    }

    /// 평가셋 정확도(0.0~1.0).
    pub fn accuracy(&self, rows: &[(String, String)]) -> f64 {
        if rows.is_empty() {
            return f64::NAN;
        }
        let ok = rows.iter().filter(|(t, l)| &self.predict(t).label == l).count();
        ok as f64 / rows.len() as f64
    }

    // ------------------------------------------------------------ 내부
    fn scores(&self, text: &str) -> Vec<f32> {
        let mut acc = vec![0i32; self.classes];
        for f in featurize(text) {
            let h = fnv1a(&f);
            let b = bucket(h, self.buckets);
            let sg = sign(h);
            match self.delta.get(&b) {
                None => {
                    for c in 0..self.classes {
                        acc[c] += sg * self.weights[c * self.buckets + b] as i32;
                    }
                }
                Some(d) => {
                    for c in 0..self.classes {
                        acc[c] += sg * (self.weights[c * self.buckets + b] as i32 + d[c]);
                    }
                }
            }
        }
        acc.iter().map(|v| *v as f32 * self.scale).collect()
    }

    fn probs(&self, s: &[f32]) -> Vec<f32> {
        let m = s.iter().fold(f32::NEG_INFINITY, |a, b| a.max(b * self.temp));
        let e: Vec<f64> = s.iter().map(|v| ((v * self.temp - m) as f64).exp()).collect();
        let sum: f64 = e.iter().sum();
        e.iter().map(|v| (v / sum) as f32).collect()
    }
}

// ---------------------------------------------------------------- 특징 추출
/// 소문자화 + 한글 음절/영숫자만 남기고 공백 정리 (Python/Kotlin과 동일).
pub fn normalize(text: &str) -> String {
    let mut out = String::from(" ");
    let mut pending = false;
    for ch in text.to_lowercase().chars() {
        let keep = ch.is_ascii_lowercase()
            || ch.is_ascii_digit()
            || ('\u{AC00}'..='\u{D7A3}').contains(&ch);
        if keep {
            if pending {
                out.push(' ');
                pending = false;
            }
            out.push(ch);
        } else {
            pending = true;
        }
    }
    out.trim().to_string()
}

fn jamo_string(compact: &str) -> String {
    let mut out = String::with_capacity(compact.len() * 3);
    for ch in compact.chars() {
        let code = ch as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let c = code - 0xAC00;
            out.push(CHO.chars().nth((c / 588) as usize).unwrap());
            out.push(JUNG.chars().nth(((c % 588) / 28) as usize).unwrap());
            let j = (c % 28) as usize;
            out.push(if j == 0 { '·' } else { JONG.chars().nth(j - 1).unwrap() });
        } else {
            out.push(ch);
        }
    }
    out
}

/// 음절 n-gram(2~4) + 자모 n-gram(3~6) + 단어 unigram + 단어 bigram.
pub fn featurize(text: &str) -> Vec<String> {
    let s = normalize(text);
    let compact: String = s.chars().filter(|c| *c != ' ').collect();
    let cc: Vec<char> = compact.chars().collect();
    let mut feats = Vec::with_capacity(cc.len() * 7 + 8);
    for k in 2..=4usize {
        if cc.len() >= k {
            for i in 0..=cc.len() - k {
                let mut f = String::with_capacity(k + 3);
                f.push('c');
                f.push_str(&k.to_string());
                f.push(':');
                f.extend(&cc[i..i + k]);
                feats.push(f);
            }
        }
    }
    for tok in s.split(' ') {
        if tok.is_empty() {
            continue;
        }
        feats.push(format!("w:{tok}"));
    }
    let toks: Vec<&str> = s.split(' ').filter(|t| !t.is_empty()).collect();
    for i in 0..toks.len().saturating_sub(1) {
        feats.push(format!("b:{}_{}", toks[i], toks[i + 1]));
    }
    let jam: Vec<char> = jamo_string(&compact).chars().collect();
    for k in 3..=6usize {
        if jam.len() >= k {
            for i in 0..=jam.len() - k {
                let mut f = String::with_capacity(k + 3);
                f.push('j');
                f.push_str(&k.to_string());
                f.push(':');
                f.extend(&jam[i..i + k]);
                feats.push(f);
            }
        }
    }
    feats
}

/// UTF-8 바이트 기준 FNV-1a 32bit (Python/Kotlin과 동일).
pub fn fnv1a(s: &str) -> u32 {
    let mut h: u32 = 0x811C9DC5;
    for &b in s.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

fn bucket(h: u32, buckets: usize) -> usize {
    (h as usize) % buckets
}

fn sign(h: u32) -> i32 {
    if (h >> 16) & 1 == 0 { 1 } else { -1 }
}

fn argmax(s: &[f32]) -> usize {
    let mut k = 0usize;
    for i in 1..s.len() {
        if s[i] > s[k] {
            k = i;
        }
    }
    k
}

fn clamp8(v: i32) -> i32 {
    v.clamp(-127, 127)
}

// ---------------------------------------------------------------- 백업·교정 로그
/// `model.bin` → `model.bin.bak` 경로.
pub fn backup_path(model: &Path) -> std::path::PathBuf {
    let mut s = model.as_os_str().to_os_string();
    s.push(".bak");
    std::path::PathBuf::from(s)
}

/// 교정 로그(`corrections.tsv`)를 읽는다. 형식: `문장<TAB>라벨` (선택적으로 3번째 필드 무시).
/// `#`으로 시작하는 줄과 빈 줄은 건너본다.
pub fn read_corrections<P: AsRef<Path>>(path: P) -> Result<Vec<(String, String)>, String> {
    let body = fs::read_to_string(&path)
        .map_err(|e| format!("교정 로그 읽기 실패({}): {e}", path.as_ref().display()))?;
    let mut rows = Vec::new();
    for line in body.lines() {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let Some(i) = line.rfind('\t') else { continue };
        let text = line[..i].to_string();
        let label = line[i + 1..].split('\t').next().unwrap_or("").trim().to_string();
        if text.trim().is_empty() || label.is_empty() {
            continue;
        }
        rows.push((text, label));
    }
    Ok(rows)
}

/// 교정 1건을 교정 로그에 추가한다(없으면 만든다).
pub fn append_correction<P: AsRef<Path>>(path: P, text: &str, label: &str) -> Result<(), String> {
    let is_new = !path.as_ref().exists();
    let mut body = String::new();
    if is_new {
        body.push_str("# 의도 교정 로그 — 문장<TAB>정답의도 (`--apply-corrections`로 재생)\n");
    }
    let clean = text.replace(['\t', '\n', '\r'], " ");
    body.push_str(&format!("{clean}\t{label}\n"));
    let mut fp = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("교정 로그 열기 실패: {e}"))?;
    fp.write_all(body.as_bytes())
        .map_err(|e| format!("교정 로그 쓰기 실패: {e}"))
}

/// TSV(`문장<TAB>라벨`)를 읽는다. 평가셋·개인 말투 테스트 공용.
pub fn read_tsv<P: AsRef<Path>>(path: P) -> Result<Vec<(String, String)>, String> {
    let body = fs::read_to_string(&path)
        .map_err(|e| format!("TSV 읽기 실패({}): {e}", path.as_ref().display()))?;
    let mut rows = Vec::new();
    for line in body.lines() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let Some(i) = line.rfind('\t') else { continue };
        rows.push((line[..i].to_string(), line[i + 1..].trim().to_string()));
    }
    Ok(rows)
}

fn read_i32(data: &[u8], off: &mut usize) -> Result<i32, String> {
    let b = read_slice(data, off, 4)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f32(data: &[u8], off: &mut usize) -> Result<f32, String> {
    let b = read_slice(data, off, 4)?;
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_slice<'a>(data: &'a [u8], off: &mut usize, len: usize) -> Result<&'a [u8], String> {
    if *off + len > data.len() {
        return Err("파일이 잘렸습니다".to_string());
    }
    let s = &data[*off..*off + len];
    *off += len;
    Ok(s)
}

// ---------------------------------------------------------------- 테스트
#[cfg(test)]
mod tests {
    use super::*;

    fn model_path() -> String {
        format!("{}/../model.bin", env!("CARGO_MANIFEST_DIR"))
    }

    fn data_path(name: &str) -> String {
        format!("{}/../data/{}", env!("CARGO_MANIFEST_DIR"), name)
    }

    fn rows(name: &str) -> Vec<(String, String)> {
        fs::read_to_string(data_path(name))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let i = l.rfind('\t').unwrap();
                (l[..i].to_string(), l[i + 1..].to_string())
            })
            .collect()
    }

    #[test]
    fn accuracy_on_holdout() {
        let clf = IntentClassifier::from_file(model_path()).unwrap();
        let rows = rows("test.tsv");
        let ok = rows.iter().filter(|(t, l)| &clf.predict(t).label == l).count();
        let acc = ok as f64 / rows.len() as f64;
        println!("holdout accuracy = {acc:.4} ({ok}/{})", rows.len());
        assert!(acc > 0.98, "정확도가 너무 낮습니다: {acc}");
    }

    #[test]
    fn canonical_examples() {
        let clf = IntentClassifier::from_file(model_path()).unwrap();
        let cases = [
            ("엄마한테 전화", "CALL"),
            ("119", "CALL"),
            ("카카오톡", "OPEN_APP"),
            ("유튜브 열어줘", "OPEN_APP"),
            ("카톡 켜", "OPEN_APP"),
            ("메모해 줘", "MEMO"),
            ("이건 메모야", "MEMO"),
            ("방금 말한 거 적어둬", "MEMO"),
            ("내일 3시 매주 목요일 회의", "TODO_ADD"),
            ("우산 챙기기", "TODO_ADD"),
            ("1번 지워줘", "TODO_CMD"),
            ("끝", "TODO_CMD"),
            ("다 지워", "TODO_CMD"),
            ("유튜브에서 고양이 찾아줘", "SEARCH"),
            ("네이버 검색", "SEARCH"),
        ];
        for (text, label) in cases {
            assert_eq!(clf.predict(text).label, label, "{text}");
        }
    }

    #[test]
    fn learns_user_phrasing_in_one_step() {
        let probes = rows("personal.tsv");
        for (text, label) in probes {
            let mut clf = IntentClassifier::from_file(model_path()).unwrap();
            let before = clf.predict(&text);
            assert_ne!(before.label, label, "이미 맞히는 문장: {text}");
            assert!(clf.learn(&text, &label).unwrap(), "learn이 false: {text}");
            assert_eq!(clf.predict(&text).label, label, "학습 후에도 틀림: {text}");
        }
    }

    #[test]
    fn adapt_persists_on_disk() {
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        for (text, label) in rows("personal.tsv") {
            clf.learn(&text, &label).unwrap();
        }
        let all_ok = rows("personal.tsv")
            .iter()
            .all(|(t, l)| &clf.predict(t).label == l);
        assert!(all_ok, "누적 학습 후 일부 문장이 틀립니다");
        let path = std::env::temp_dir().join(format!("intent_adapt_{}.bin", std::process::id()));
        clf.save_adapt(&path).unwrap();
        assert!(fs::metadata(&path).unwrap().len() > 0);
        let mut restored = IntentClassifier::from_file(model_path()).unwrap();
        let n = restored.load_adapt(&path).unwrap();
        assert!(n > 0);
        for (text, label) in rows("personal.tsv") {
            assert_eq!(restored.predict(&text).label, label, "복원 후 틀림: {text}");
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn adapt_does_not_hurt_holdout() {
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        for (text, label) in rows("personal.tsv") {
            clf.learn(&text, &label).unwrap();
        }
        let rows = rows("test.tsv");
        let ok = rows.iter().filter(|(t, l)| &clf.predict(t).label == l).count();
        let acc = ok as f64 / rows.len() as f64;
        println!("accuracy after adaptation = {acc:.4}");
        assert!(acc > 0.98, "적응 후 정확도 하락: {acc}");
    }

    // -------------------------------------------------- 원본 가중치 직접 갱신
    fn tmp(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("intent_{}_{}", std::process::id(), name));
        let _ = fs::remove_file(&p);
        p
    }

    /// 14문장 교정 → consolidate → user_adapt.bin 없이 새 model.bin 단독으로 14/14 + 홀드아웃 유지.
    #[test]
    fn consolidate_bakes_corrections_into_model_bin() {
        let probes = rows("personal.tsv");
        let eval = rows("test.tsv");
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        let base_acc = clf.accuracy(&eval);
        for (text, label) in &probes {
            clf.learn(text, label).unwrap();
        }
        let adapted_acc = clf.accuracy(&eval);
        let opts = ConsolidateOptions::default();
        let outcome = clf.consolidate_gated(&opts, &eval, 0.98).unwrap();

        // 가중치가 실제로 바뀌었고, 새 모델은 델타 없이 동작한다
        assert!(outcome.report.changed_buckets > 0);
        assert_eq!(clf.adapt_len(), 0);

        // 디스크에 백업과 함께 저장 → 새 인스턴스가 그것만으로 14/14
        let model = tmp("model.bin");
        fs::copy(model_path(), &model).unwrap();
        let original_bytes = fs::read(&model).unwrap();
        let size = clf.save_model_with_backup(&model).unwrap();
        assert!(size < 1_048_576, "model.bin이 1MB를 넘었습니다: {size}");
        assert_eq!(fs::metadata(&model).unwrap().len() as usize, size);
        let backup = backup_path(&model);
        assert!(backup.exists(), "model.bin.bak 백업이 없습니다");
        assert_eq!(fs::read(&backup).unwrap(), original_bytes, "백업이 원본과 다릅니다");

        let fresh = IntentClassifier::from_file(&model).unwrap();
        assert_eq!(fresh.adapt_len(), 0);
        let ok = probes.iter().filter(|(t, l)| &fresh.predict(t).label == l).count();
        println!(
            "consolidated: {}/{} 정답, 홀드아웃 {:.2}% → {:.2}% (기본 {:.2}%), scale {:.6} → {:.6}, {} bytes",
            ok,
            probes.len(),
            adapted_acc * 100.0,
            outcome.new_acc * 100.0,
            base_acc * 100.0,
            outcome.report.old_scale,
            outcome.report.new_scale,
            size
        );
        assert_eq!(ok, probes.len(), "원본 모델 단독으로 교정 문장을 다 못 맞춥니다");
        let re_acc = fresh.accuracy(&eval);
        assert!(re_acc > 0.98, "새 model.bin 단독 홀드아웃 정확도 하락: {re_acc}");
        assert!(outcome.new_acc + 0.005 >= base_acc, "게이트 내 정확도 하락이 너무 큽니다");
        let _ = fs::remove_file(&model);
        let _ = fs::remove_file(&backup);
    }

    /// 검증 게이트: 기준에 못 미치면 원본을 바꾸지 않는다.
    #[test]
    fn consolidate_gate_blocks_and_keeps_model() {
        let probes = rows("personal.tsv");
        let eval = rows("test.tsv");
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        let before_weights = clf.weights.clone();
        let before_scale = clf.scale;
        for (text, label) in &probes {
            clf.learn(text, label).unwrap();
        }
        let err = clf.consolidate_gated(&ConsolidateOptions::default(), &eval, 1.01);
        assert!(err.is_err(), "불가능한 기준인데 통과했습니다");
        assert_eq!(clf.weights, before_weights, "게이트 실패인데 가중치가 바뀌었습니다");
        assert_eq!(clf.scale, before_scale);
        assert!(clf.adapt_len() > 0, "게이트 실패인데 델타가 사라졌습니다");
    }

    /// learn(..., update_base=true): 교정 1건이 바로 원본 가중치에 반영된다.
    #[test]
    fn learn_with_update_base_writes_weight_immediately() {
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        let original = clf.weights.clone();
        let out = clf
            .learn_update_base("엄니 폰 좀 똑딱여줘", "CALL", &ConsolidateOptions::default(), &[], 0.0)
            .unwrap();
        assert!(out.learned);
        assert!(out.consolidated.is_some());
        assert_ne!(clf.weights, original, "원본 가중치가 그대로입니다");
        assert_eq!(clf.predict("엄니 폰 좀 똑딱여줘").label, "CALL");
        let bytes = clf.to_model_bytes();
        let reloaded = IntentClassifier::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.predict("엄니 폰 좀 똑딱여줘").label, "CALL");
    }

    /// 교정 로그(corrections.tsv) → 다시 학습 → consolidate 왕복.
    #[test]
    fn corrections_log_roundtrip() {
        let probes = rows("personal.tsv");
        let log = tmp("corrections.tsv");
        for (text, label) in &probes {
            append_correction(&log, text, label).unwrap();
        }
        let replay = read_corrections(&log).unwrap();
        assert_eq!(replay.len(), probes.len());
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        for (text, label) in &replay {
            clf.learn(text, label).unwrap();
        }
        let (bytes, report) = clf.consolidated_bytes(&ConsolidateOptions::default()).unwrap();
        let baked = IntentClassifier::from_bytes(&bytes).unwrap();
        let ok = probes.iter().filter(|(t, l)| &baked.predict(t).label == l).count();
        assert_eq!(ok, probes.len(), "교정 로그 재생 후 {ok}/{}", probes.len());
        assert!(report.max_round_err <= 1.0, "반올림 오차 과다: {}", report.max_round_err);
        let _ = fs::remove_file(&log);
    }

    /// Clip 모드: 변경된 버킷 밖의 가중치는 한 칸도 안 바뀌고 scale도 그대로다.
    #[test]
    fn clip_mode_only_touches_changed_buckets() {
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        let original = clf.weights.clone();
        let scale = clf.scale;
        for (text, label) in rows("personal.tsv") {
            clf.learn(&text, &label).unwrap();
        }
        let touched: Vec<usize> = clf.delta.keys().cloned().collect();
        let opts = ConsolidateOptions { mode: RescaleMode::Clip, ..ConsolidateOptions::default() };
        clf.consolidate(&opts).unwrap();
        assert_eq!(clf.scale, scale);
        let b_n = clf.buckets;
        let c_n = clf.classes;
        let mut diffs = 0usize;
        for c in 0..c_n {
            for b in 0..b_n {
                if clf.weights[c * b_n + b] != original[c * b_n + b] {
                    diffs += 1;
                    assert!(touched.contains(&b), "변경되면 안 되는 버킷의 가중치가 바뀌었습니다: {b}");
                }
            }
        }
        assert!(diffs > 0, "clip 모드에서 아무 가중치도 안 바뀌었습니다");
    }

    /// 재양자화 게이트: 127을 넘는 가중치가 생기면 scale을 다시 잡고(Scale),
    /// 홀드아웃 정확도가 유지되며 새 모델이 1MB를 넘지 않는다.
    #[test]
    fn rescale_when_delta_overflows_int8() {
        let eval = rows("test.tsv");
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        let b_n = clf.buckets;
        let c_n = clf.classes;
        // 최대 절댓값 가중치를 찾아 그 버킷에 델타를 넣어 127을 넘긴다.
        let (idx, w) = clf
            .weights
            .iter()
            .enumerate()
            .max_by_key(|(_, w)| (**w as i32).abs())
            .unwrap();
        let (c, b, v) = (idx / b_n, idx % b_n, *w as i32);
        let sum: i64 = clf.weights.iter().map(|x| (*x as i64).abs()).sum();
        assert_eq!(
            v.abs(),
            127,
            "모델 최대 가중치가 127이 아닙니다: {v} (b_n={b_n}, c_n={c_n}, len={}, sum={sum}, w[101451]={}, path={})",
            clf.weights.len(),
            clf.weights[101451],
            model_path()
        );
        let mut row = vec![0i32; c_n];
        row[c] = if v > 0 { 30 } else { -30 };
        clf.delta.insert(b, row);
        let base_acc = {
            let mut clean = clf.clone();
            clean.reset_adapt();
            clean.accuracy(&eval)
        };
        let (bytes, report) = clf.consolidated_bytes(&ConsolidateOptions::default()).unwrap();
        let baked = IntentClassifier::from_bytes(&bytes).unwrap();
        let max_new = baked.weights.iter().map(|x| (*x as i32).abs()).max().unwrap();
        println!(
            "rescale: scale {:.6} → {:.6}, max |w| {} → {}, round_err {:.3}, {} bytes, acc {:.4} → {:.4}",
            report.old_scale,
            report.new_scale,
            v.abs(),
            max_new,
            report.max_round_err,
            bytes.len(),
            base_acc,
            baked.accuracy(&eval)
        );
        assert!(
            report.new_scale > report.old_scale,
            "scale이 다시 잡히지 않았습니다: {} → {}",
            report.old_scale,
            report.new_scale
        );
        assert_eq!(max_new, 127, "재양자화 후 최대 가중치가 127이 아닙니다");
        assert_eq!(report.clipped, 0, "127 초과분이 잘렸습니다(재양자화가 아니라 clip)");
        assert!(report.max_round_err <= 1.0, "반올림 오차 과다: {}", report.max_round_err);
        assert!(bytes.len() < 1_048_576, "1MB 초과: {}", bytes.len());
        assert!(baked.accuracy(&eval) + 0.002 >= base_acc, "재양자화로 정확도가 떨어졌습니다");
        // 반영된 델타도 실제로 적용됐는지(해당 버킷 가중치가 커졌는지)
        assert!(
            (baked.weights[c * b_n + b] as i32).abs() >= (v * 127 / 157).abs(),
            "해당 버킷이 반영되지 않았습니다"
        );
    }

    /// L2 앵커: anchor=0.5면 델타가 절반만 반영된다.
    #[test]
    fn anchor_halves_delta() {
        let mut clf = IntentClassifier::from_file(model_path()).unwrap();
        let b_n = clf.buckets;
        for (text, label) in rows("personal.tsv") {
            clf.learn(&text, &label).unwrap();
        }
        let full = clf
            .consolidated_bytes(&ConsolidateOptions::default())
            .unwrap()
            .1;
        let half = clf
            .consolidated_bytes(&ConsolidateOptions { anchor: 0.5, ..ConsolidateOptions::default() })
            .unwrap()
            .1;
        assert_eq!(full.changed_buckets, half.changed_buckets);
        assert!(half.max_delta < full.max_delta, "앵커가 델타를 줄이지 않았습니다");
        assert!(half.max_delta > 0, "앵커 0.5인데 델타가 사라졌습니다");
        let _ = b_n;
    }
}
