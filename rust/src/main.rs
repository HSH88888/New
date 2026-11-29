//! 터미널용 CLI: 문장을 넣으면 의도와 확률을 출력한다.
//!
//! cargo run --release -- "엄마한테 전화해줘"
//! cargo run --release -- --learn "엄니 폰 좀 똑딱여줘" CALL
//! cargo run --release -- --learn "엄니 폰 좀 똑딱여줘" CALL --update-base
//! cargo run --release -- --consolidate                 (원본 model.bin 가중치 직접 갱신)
//! cargo run --release -- --apply-corrections corrections.tsv
//! cargo run --release --                      (대화형 — /consolidate)

use intent_classifier::{
    append_correction, backup_path, read_corrections, read_tsv, ConsolidateOptions,
    ConsolidateReport, IntentClassifier, RescaleMode, STEP,
};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

const USAGE: &str = "\
사용: predict [옵션] [문장...]

  추론
    \"문장\" ...                    의도·확률 출력
    --model M                      모델 경로 (기본 model.bin)
    --adapt A / --no-adapt         개인 적응 파일 경로 / 사용 안 함
    --tsv P                        배치 평가(문장<TAB>정답<TAB>예측<TAB>확신도)
    --bench N                      추론 속도 측정
    (문장 없음)                    대화형 (빈 줄=종료, /help)

  개인 적응 학습
    --learn \"문장\" 라벨             1~3스텝 학습 → user_adapt.bin
    --learn-tsv P                  TSV 전체 학습
    --update-base                  학습한 교정을 원본 model.bin에 바로 반영
    --log-corrections P            교정 1건을 로그에 추가 (기본 corrections.tsv)
    --no-log                       로그 남기지 않음

  원본 가중치 직접 갱신 (consolidate)
    --consolidate, --update-model  user_adapt.bin 델타를 원본 model.bin 가중치에 반영
    --apply-corrections P          교정 로그를 처음부터 재생해 반영
    --eval P                       검증 게이트 평가셋 (기본 data/test.tsv, 'none'이면 끔)
    --min-acc X                    게이트 기준 정확도 (기본 0.98)
    --anchor X                     L2 앵커: 델타 반영 비율 0~1 (기본 1.0)
    --max-step N                   버킷당 반영 델타 상한 (기본 127)
    --clip                         scale 재계산 없이 ±127로 자르기
    --keep-adapt                   반영 후에도 델타 유지 (기본은 비움 + 파일 .bak로 보관)
    --dry-run                      파일을 쓰지 않고 수치만 확인
    --force                        검증 게이트 무시
    --no-backup                    model.bin.bak 백업 생략

  기타
    -h, --help                     이 도움말
";

struct Config {
    model: PathBuf,
    adapt: Option<PathBuf>,
    learn: Option<(String, String)>,
    learn_tsv: Option<PathBuf>,
    update_base: bool,
    log_corrections: Option<PathBuf>,
    no_log: bool,
    consolidate: bool,
    apply_corrections: Option<PathBuf>,
    eval: Option<String>,
    min_acc: f64,
    anchor: f32,
    max_step: i32,
    mode: RescaleMode,
    keep_adapt: bool,
    dry_run: bool,
    force: bool,
    no_backup: bool,
    texts: Vec<String>,
    tsv: Option<PathBuf>,
    bench: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: PathBuf::from("model.bin"),
            adapt: Some(PathBuf::from("user_adapt.bin")),
            learn: None,
            learn_tsv: None,
            update_base: false,
            log_corrections: None,
            no_log: false,
            consolidate: false,
            apply_corrections: None,
            eval: None,
            min_acc: 0.98,
            anchor: 1.0,
            max_step: 127,
            mode: RescaleMode::Scale,
            keep_adapt: false,
            dry_run: false,
            force: false,
            no_backup: false,
            texts: Vec::new(),
            tsv: None,
            bench: 0,
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = Config::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                cfg.model = PathBuf::from(args.get(i).expect("--model 경로가 필요합니다"));
            }
            "--adapt" => {
                i += 1;
                cfg.adapt = Some(PathBuf::from(args.get(i).expect("--adapt 경로가 필요합니다")));
            }
            "--no-adapt" => cfg.adapt = None,
            "--tsv" => {
                i += 1;
                cfg.tsv = Some(PathBuf::from(args.get(i).expect("--tsv 경로가 필요합니다")));
            }
            "--bench" => {
                i += 1;
                cfg.bench = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(500);
            }
            "--learn-tsv" => {
                i += 1;
                cfg.learn_tsv = Some(PathBuf::from(args.get(i).expect("--learn-tsv 경로가 필요합니다")));
            }
            "--learn" | "-l" => {
                let mut toks: Vec<String> = Vec::new();
                while i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    i += 1;
                    toks.push(args[i].clone());
                }
                if toks.len() < 2 {
                    eprintln!("--learn \"문장\" 라벨 형식이 필요합니다");
                    return;
                }
                let label = toks.pop().unwrap();
                cfg.learn = Some((toks.join(" "), label));
            }
            "--update-base" => cfg.update_base = true,
            "--log-corrections" => {
                i += 1;
                cfg.log_corrections = Some(PathBuf::from(
                    args.get(i).expect("--log-corrections 경로가 필요합니다"),
                ));
            }
            "--no-log" => cfg.no_log = true,
            "--consolidate" | "--update-model" => cfg.consolidate = true,
            "--apply-corrections" => {
                i += 1;
                cfg.apply_corrections = Some(PathBuf::from(
                    args.get(i).expect("--apply-corrections 경로가 필요합니다"),
                ));
            }
            "--eval" => {
                i += 1;
                cfg.eval = Some(args.get(i).expect("--eval 경로가 필요합니다").clone());
            }
            "--min-acc" => {
                i += 1;
                cfg.min_acc = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0.98);
            }
            "--anchor" => {
                i += 1;
                cfg.anchor = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(1.0);
            }
            "--max-step" => {
                i += 1;
                cfg.max_step = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(127);
            }
            "--clip" => cfg.mode = RescaleMode::Clip,
            "--keep-adapt" => cfg.keep_adapt = true,
            "--dry-run" => cfg.dry_run = true,
            "--force" => cfg.force = true,
            "--no-backup" => cfg.no_backup = true,
            "--reset" => {
                if let Some(p) = &cfg.adapt {
                    let _ = std::fs::remove_file(p);
                }
                println!("적응 가중치를 초기화했습니다.");
                return;
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            other => cfg.texts.push(other.to_string()),
        }
        i += 1;
    }

    let mut clf = match IntentClassifier::from_file(&cfg.model) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    if let Some(p) = &cfg.adapt {
        if p.exists() {
            if let Err(e) = clf.load_adapt(p) {
                eprintln!("적응 파일 무시: {e}");
            }
        }
    }

    // ---- 원본 가중치 직접 갱신 계열 -------------------------------------
    if cfg.consolidate || cfg.apply_corrections.is_some() {
        match run_consolidate(&mut clf, &cfg) {
            Ok(()) => return,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }

    if let Some((text, label)) = cfg.learn.clone() {
        match run_learn(&mut clf, &cfg, &text, &label) {
            Ok(()) => return,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }

    if cfg.bench > 0 {
        let rows = std::fs::read_to_string("../data/test.tsv").unwrap_or_default();
        let texts: Vec<&str> = rows
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| &l[..l.rfind('\t').unwrap()])
            .collect();
        let start = std::time::Instant::now();
        for i in 0..cfg.bench {
            let _ = clf.predict(texts[i % texts.len()]);
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / cfg.bench as f64;
        println!("latency = {ms:.4} ms/sentence ({}회)", cfg.bench);
        return;
    }

    if let Some(path) = &cfg.learn_tsv {
        let body = std::fs::read_to_string(path).unwrap_or_default();
        let mut n = 0;
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            let i = line.rfind('\t').unwrap();
            if clf.learn(&line[..i], &line[i + 1..]).unwrap_or(false) {
                n += 1;
            }
        }
        if let Some(p) = &cfg.adapt {
            if let Err(e) = clf.save_adapt(p) {
                eprintln!("{e}");
            }
        }
        println!("learned {n} corrections, adapt features {}", clf.adapt_len());
        return;
    }

    if let Some(path) = &cfg.tsv {
        let body = std::fs::read_to_string(path).unwrap_or_default();
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            let i = line.rfind('\t').unwrap();
            let (text, label) = (&line[..i], &line[i + 1..]);
            let p = clf.predict(text);
            println!("{}\t{}\t{}\t{:.4}", text, label, p.label, p.confidence);
        }
        return;
    }

    if cfg.texts.is_empty() {
        println!("의도 분류기 (빈 줄=종료, /help). 예: 엄마한테 전화해줘");
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let text = match line {
                Ok(t) => t.trim().to_string(),
                Err(_) => break,
            };
            if text.is_empty() {
                break;
            }
            if let Some(rest) = text.strip_prefix('/') {
                handle_command(&mut clf, &mut cfg, rest);
                continue;
            }
            print_result(&clf, &text);
        }
        return;
    }
    for text in &cfg.texts {
        print_result(&clf, text);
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
    println!(
        "{:<10} {:<9} {:5.1}%  |  {}",
        text,
        p.label,
        p.confidence * 100.0,
        detail.join("  ")
    );
    let _ = io::stdout().flush();
}

// ---------------------------------------------------------------- 대화형 명령
fn handle_command(clf: &mut IntentClassifier, cfg: &mut Config, cmd: &str) {
    let cmd = cmd.trim();
    let mut parts = cmd.splitn(2, char::is_whitespace);
    let head = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();
    match head {
        "consolidate" | "update-model" | "bake" => {
            if let Some(p) = &cfg.adapt {
                let _ = clf.save_adapt(p);
            }
            match run_consolidate(clf, cfg) {
                Ok(()) => {}
                Err(e) => eprintln!("{e}"),
            }
        }
        "learn" => {
            // /learn 엄니 폰 좀 똑딱여줘 -> CALL
            let Some((text, label)) = rest.rsplit_once("->") else {
                println!("사용: /learn 문장 -> 라벨");
                return;
            };
            let text = text.trim().to_string();
            let label = label.trim().to_string();
            match run_learn(clf, cfg, &text, &label) {
                Ok(()) => {}
                Err(e) => eprintln!("{e}"),
            }
        }
        "stats" => {
            println!(
                "buckets={} classes={} scale={:.6} temp={:.2} | delta {}개 특징 | {}",
                clf.buckets(),
                clf.classes(),
                clf.scale(),
                clf.temp(),
                clf.adapt_len(),
                clf.labels().join(",")
            );
        }
        "help" => {
            println!("/consolidate (/update-model)  user_adapt.bin 교정을 원본 model.bin에 반영");
            println!("/learn 문장 -> 라벨            1~3스텝 학습 (+ --update-base면 즉시 반영)");
            println!("/stats                        모델·적응 상태");
        }
        other => println!("모르는 명령: /{other}  (/help)"),
    }
}

// ---------------------------------------------------------------- 원본 갱신 실행
fn eval_path(cfg: &Config) -> Option<PathBuf> {
    if let Some(e) = &cfg.eval {
        if e.eq_ignore_ascii_case("none") {
            return None;
        }
        return Some(PathBuf::from(e));
    }
    let model_dir = cfg.model.parent().unwrap_or_else(|| Path::new("."));
    let candidates = [
        model_dir.join("data").join("test.tsv"),
        model_dir.join("..").join("data").join("test.tsv"),
        PathBuf::from("data/test.tsv"),
        PathBuf::from("../data/test.tsv"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn correction_log(cfg: &Config) -> Option<PathBuf> {
    if cfg.no_log {
        return None;
    }
    if let Some(p) = &cfg.log_corrections {
        return Some(p.clone());
    }
    if cfg.update_base {
        let dir = cfg.model.parent().unwrap_or_else(|| Path::new(""));
        return Some(dir.join("corrections.tsv"));
    }
    None
}

fn print_report(r: &ConsolidateReport) {
    println!(
        "  원본 가중치 갱신: {}개 버킷 (최대 델타 {}) | scale {:.6} → {:.6} | temp {:.2}",
        r.changed_buckets, r.max_delta, r.old_scale, r.new_scale, r.temp
    );
    println!(
        "  재양자화: 잘린 가중치 {}개, 반올림 오차 최대 {:.3} (int8 단위) | model.bin {} bytes ({:.1} KB)",
        r.clipped,
        r.max_round_err,
        r.bytes,
        r.bytes as f32 / 1024.0
    );
}

fn run_learn(
    clf: &mut IntentClassifier,
    cfg: &Config,
    text: &str,
    label: &str,
) -> Result<(), String> {
    let before = clf.predict(text);
    if !cfg.update_base {
        // 기존 동작: 델타만 누적하고 user_adapt.bin 저장
        let mut changed = clf.learn(text, label)?;
        for _ in 0..2 {
            if clf.predict(text).label == label {
                break;
            }
            changed |= clf.learn(text, label).unwrap_or(false);
        }
        let after = clf.predict(text);
        println!("학습 전: {:<9} {:.1}%", before.label, before.confidence * 100.0);
        println!(
            "학습 후: {:<9} {:.1}% (가중치 변경 {changed})",
            after.label,
            after.confidence * 100.0
        );
        if let Some(p) = &cfg.adapt {
            if let Err(e) = clf.save_adapt(p) {
                eprintln!("{e}");
            } else {
                println!(
                    "저장: {} ({}개 특징, {}바이트)",
                    p.display(),
                    clf.adapt_len(),
                    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
                );
            }
        }
        if let Some(log) = correction_log(cfg) {
            append_correction(&log, text, label)?;
            println!("교정 로그: {}", log.display());
        }
        return Ok(());
    }

    // --update-base: 학습 → 원본 가중치 즉시 반영
    let opts = consolidate_opts(cfg);
    let eval = if cfg.force { Vec::new() } else { eval_rows(cfg) };
    let min_acc = cfg.min_acc;
    let mut trial = clf.clone();
    let out = trial.learn_update_base(text, label, &opts, &eval, min_acc)?;
    *clf = trial;
    println!("학습 전: {:<9} {:.1}%", before.label, before.confidence * 100.0);
    let after = clf.predict(text);
    println!("학습 후: {:<9} {:.1}%", after.label, after.confidence * 100.0);
    if let Some(c) = &out.consolidated {
        print_report(&c.report);
        if !c.new_acc.is_nan() {
            println!(
                "  검증 게이트 통과: test.tsv {:.2}% (기본 {:.2}%, 적응 {:.2}%)",
                c.new_acc * 100.0,
                c.base_acc * 100.0,
                c.adapted_acc * 100.0
            );
        } else if cfg.force {
            println!("  (--force: 검증 게이트를 건너뛰었습니다)");
        }
        write_model(clf, cfg)?;
    }
    if let Some(log) = correction_log(cfg) {
        append_correction(&log, text, label)?;
        println!("교정 로그: {}", log.display());
    }
    Ok(())
}

fn consolidate_opts(cfg: &Config) -> ConsolidateOptions {
    ConsolidateOptions {
        anchor: cfg.anchor,
        max_step: cfg.max_step,
        mode: cfg.mode,
        clear_adapt: !cfg.keep_adapt,
    }
}

fn eval_rows(cfg: &Config) -> Vec<(String, String)> {
    match eval_path(cfg) {
        Some(p) => match read_tsv(&p) {
            Ok(rows) => rows,
            Err(e) => {
                eprintln!("검증셋 무시: {e}");
                Vec::new()
            }
        },
        None => Vec::new(),
    }
}

/// 대화형 `STEP` 재노출용(문서·테스트에서 참조).
#[allow(dead_code)]
const LEARN_STEP: i32 = STEP;

fn write_model(clf: &mut IntentClassifier, cfg: &Config) -> Result<(), String> {
    if cfg.dry_run {
        println!("  (--dry-run: 파일을 쓰지 않았습니다)");
        return Ok(());
    }
    let size = if cfg.no_backup {
        clf.save_model(&cfg.model)?
    } else {
        clf.save_model_with_backup(&cfg.model)?
    };
    println!("  저장: {} ({} bytes, {:.1} KB)", cfg.model.display(), size, size as f32 / 1024.0);
    if !cfg.no_backup {
        let bak = backup_path(&cfg.model);
        if bak.exists() {
            println!("  백업: {}", bak.display());
        }
    }
    if !cfg.keep_adapt {
        if let Some(p) = &cfg.adapt {
            if p.exists() {
                let bak = backup_path(p);
                if !bak.exists() {
                    let _ = std::fs::rename(p, &bak);
                    clf.reset_adapt();
                    println!(
                        "  적응 파일은 새 model.bin에 이미 들어갔으므로 {} 이름으로 옮겨 두었습니다 (중복 적용 방지)",
                        bak.display()
                    );
                }
            }
        }
    }
    Ok(())
}

fn run_consolidate(clf: &mut IntentClassifier, cfg: &Config) -> Result<(), String> {
    // 교정 로그 재생(선택) — 로그 순서대로 1스텝씩 학습한다.
    let mut replayed = 0usize;
    if let Some(path) = &cfg.apply_corrections {
        let rows = read_corrections(path)?;
        for (text, label) in &rows {
            if clf.learn(text, label)? {
                replayed += 1;
            }
        }
        println!("교정 로그 재생: {} ({}문장 중 {}건이 델타를 바꿈)", path.display(), rows.len(), replayed);
    }

    if clf.adapt_len() == 0 {
        println!("반영할 교정이 없습니다 (user_adapt.bin 델타 0개). 원본 model.bin을 그대로 둡니다.");
        return Ok(());
    }

    let opts = consolidate_opts(cfg);
    let eval = eval_rows(cfg);
    println!(
        "원본 가중치 직접 갱신: 델타 {}개 버킷 → model.bin{}",
        clf.adapt_len(),
        if eval.is_empty() { " (검증 게이트 없음)" } else { "" }
    );

    if cfg.dry_run {
        let (bytes, report) = clf.consolidated_bytes(&opts)?;
        let baked = IntentClassifier::from_bytes(&bytes)?;
        print_report(&report);
        if !eval.is_empty() {
            let clean_acc = {
                let mut clean = clf.clone();
                clean.reset_adapt();
                clean.accuracy(&eval)
            };
            println!(
                "  정확도: 기본 {:.2}% → 적응 {:.2}% → 새 모델 {:.2}%",
                clean_acc * 100.0,
                clf.accuracy(&eval) * 100.0,
                baked.accuracy(&eval) * 100.0
            );
        }
        println!("  (--dry-run: 파일을 쓰지 않았습니다)");
        return Ok(());
    }

    if eval.is_empty() || cfg.force {
        let (bytes, report) = clf.consolidated_bytes(&opts)?;
        *clf = IntentClassifier::from_bytes(&bytes)?;
        if !cfg.keep_adapt {
            clf.reset_adapt();
        }
        print_report(&report);
        if !eval.is_empty() {
            println!("  (--force: 검증 게이트를 건너뛰었습니다)");
        }
        write_model(clf, cfg)?;
        return Ok(());
    }

    let trial = clf.clone();
    let mut work = trial;
    match work.consolidate_gated(&opts, &eval, cfg.min_acc) {
        Ok(c) => {
            *clf = work;
            print_report(&c.report);
            println!(
                "  정확도: 기본 {:.2}% → 적응 {:.2}% → 새 모델 {:.2}% (test.tsv {}문장)",
                c.base_acc * 100.0,
                c.adapted_acc * 100.0,
                c.new_acc * 100.0,
                eval.len()
            );
            write_model(clf, cfg)?;
            Ok(())
        }
        Err(e) => Err(e),
    }
}
