//! 터미널용 CLI: 문장을 넣으면 의도와 확률을 출력한다.
//!
//! cargo run --release -- "엄마한테 전화해줘"
//! cargo run --release -- --learn "엄니 폰 좀 똑딱여줘" CALL
//! cargo run --release --                      (대화형)

use intent_classifier::IntentClassifier;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

fn usage() {
    println!("사용: predict [--model model.bin] [--adapt user_adapt.bin] [--learn \"문장\" 라벨] [문장...]");
}

fn main() {
    let mut model = PathBuf::from("model.bin");
    let mut adapt = Some(PathBuf::from("user_adapt.bin"));
    let mut learn: Option<(String, String)> = None;
    let mut texts: Vec<String> = Vec::new();
    let mut tsv: Option<PathBuf> = None;
    let mut learn_tsv: Option<PathBuf> = None;
    let mut bench = 0usize;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model = PathBuf::from(args.get(i).expect("--model 경로가 필요합니다"));
            }
            "--adapt" => {
                i += 1;
                adapt = Some(PathBuf::from(args.get(i).expect("--adapt 경로가 필요합니다")));
            }
            "--no-adapt" => adapt = None,
            "--tsv" => {
                i += 1;
                tsv = Some(PathBuf::from(args.get(i).expect("--tsv 경로가 필요합니다")));
            }
            "--bench" => {
                i += 1;
                bench = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(500);
            }
            "--learn-tsv" => {
                i += 1;
                learn_tsv = Some(PathBuf::from(args.get(i).expect("--learn-tsv 경로가 필요합니다")));
            }
            "--learn" | "-l" => {
                if i + 2 >= args.len() {
                    usage();
                    return;
                }
                let label = args.last().unwrap().clone();
                let text = args[i + 1..args.len() - 1].join(" ");
                learn = Some((text, label));
                break;
            }
            "--reset" => {
                if let Some(p) = &adapt {
                    let _ = std::fs::remove_file(p);
                }
                println!("적응 가중치를 초기화했습니다.");
                return;
            }
            "-h" | "--help" => {
                usage();
                return;
            }
            other => texts.push(other.to_string()),
        }
        i += 1;
    }

    let mut clf = match IntentClassifier::from_file(&model) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    if let Some(p) = &adapt {
        if p.exists() {
            if let Err(e) = clf.load_adapt(p) {
                eprintln!("적응 파일 무시: {e}");
            }
        }
    }

    if let Some((text, label)) = learn {
        let before = clf.predict(&text);
        match clf.learn(&text, &label) {
            Ok(mut changed) => {
                for _ in 0..2 {
                    if clf.predict(&text).label == label {
                        break;
                    }
                    changed |= clf.learn(&text, &label).unwrap_or(false);
                }
                let after = clf.predict(&text);
                println!("학습 전: {:<9} {:.1}%", before.label, before.confidence * 100.0);
                println!("학습 후: {:<9} {:.1}% (가중치 변경 {changed})",
                         after.label, after.confidence * 100.0);
                if let Some(p) = &adapt {
                    if let Err(e) = clf.save_adapt(p) {
                        eprintln!("{e}");
                    } else {
                        println!("저장: {} ({}개 특징, {}바이트)", p.display(), clf.adapt_len(),
                                 std::fs::metadata(p).map(|m| m.len()).unwrap_or(0));
                    }
                }
            }
            Err(e) => eprintln!("{e}"),
        }
        return;
    }

    if bench > 0 {
        let rows = std::fs::read_to_string("../data/test.tsv").unwrap_or_default();
        let texts: Vec<&str> = rows.lines().filter(|l| !l.trim().is_empty())
            .map(|l| &l[..l.rfind('\t').unwrap()]).collect();
        let start = std::time::Instant::now();
        for i in 0..bench {
            let _ = clf.predict(texts[i % texts.len()]);
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / bench as f64;
        println!("latency = {ms:.4} ms/sentence ({bench}회)");
        return;
    }

    if let Some(path) = learn_tsv {
        let body = std::fs::read_to_string(&path).unwrap_or_default();
        let mut n = 0;
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            let i = line.rfind('\t').unwrap();
            if clf.learn(&line[..i], &line[i + 1..]).unwrap_or(false) {
                n += 1;
            }
        }
        if let Some(p) = &adapt {
            if let Err(e) = clf.save_adapt(p) {
                eprintln!("{e}");
            }
        }
        println!("learned {n} corrections, adapt features {}", clf.adapt_len());
        return;
    }

    if let Some(path) = tsv {
        let body = std::fs::read_to_string(&path).unwrap_or_default();
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            let i = line.rfind('\t').unwrap();
            let (text, label) = (&line[..i], &line[i + 1..]);
            let p = clf.predict(text);
            println!("{}\t{}\t{}\t{:.4}", text, label, p.label, p.confidence);
        }
        return;
    }

    if texts.is_empty() {
        println!("의도 분류기 (빈 줄=종료). 예: 엄마한테 전화해줘");
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let text = match line {
                Ok(t) => t.trim().to_string(),
                Err(_) => break,
            };
            if text.is_empty() {
                break;
            }
            print_result(&clf, &text);
        }
        return;
    }
    for text in texts {
        print_result(&clf, &text);
    }
}

fn print_result(clf: &IntentClassifier, text: &str) {
    let p = clf.predict(text);
    let mut top: Vec<(usize, f32)> = p.probs.iter().cloned().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let names = clf.labels().to_vec();
    let detail: Vec<String> = top
        .iter()
        .take(3)
        .map(|(i, v)| format!("{} {:.1}%", names[*i], v * 100.0))
        .collect();
    println!("{:<10} {:<9} {:5.1}%  |  {}", text, p.label, p.confidence * 100.0, detail.join("  "));
    let _ = io::stdout().flush();
}
