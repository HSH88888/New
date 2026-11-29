//! 1MB 한국어 의도 분류기 — 순수 Rust, 외부 크레이트 0개.
//!
//! `model.bin`(<=1MB)만 읽어 추론하고, [`IntentClassifier::learn`]으로 사용자 말투
//! 보정 가중치(`user_adapt.bin`)를 1스텝씩 누적한다.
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
//! use intent_classifier::IntentClassifier;
//! let mut clf = IntentClassifier::from_file("model.bin").unwrap();
//! let p = clf.predict("엄마한테 전화해줘");
//! assert_eq!(p.label, "CALL");
//! clf.learn("엄니 폰 좀 똑딱여줘", "CALL").unwrap();
//! clf.save_adapt("user_adapt.bin").unwrap();
//! ```

use std::collections::HashMap;
use std::fs;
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

/// 한국어 의도 분류기.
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
}
