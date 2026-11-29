use std::path::Path;
use intent_classifier::{
    ConsolidateOptions, IntentClassifier, read_tsv,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 작업용 임시 폴더에 model.bin 복사 (원본 보존)
    let work = Path::new("/tmp/rust_sample_demo");
    let _ = std::fs::remove_dir_all(work);
    std::fs::create_dir_all(work)?;
    let model_path = work.join("model.bin");
    std::fs::copy("../model.bin", &model_path)?;

    // 1. 기본 모델 불러오기
    let mut clf = IntentClassifier::from_file(&model_path)?;
    let text = "집에 가는 길 길찾기";

    let before = clf.predict(text);
    println!("[1] 교정 전: \"{}\" -> {} ({:.1}%)", text, before.label, before.confidence * 100.0);

    // 2. 틀린 말투 1번 교정 + 원본 model.bin 가중치 직접 갱신 (정확도 98% 미만이면 자동 차단)
    let eval_rows = read_tsv("../data/test.tsv")?;
    let opts = ConsolidateOptions::default();
    let outcome = clf.learn_update_base(text, "SEARCH", &opts, &eval_rows, 0.98)?;
    clf.save_model_with_backup(&model_path)?;

    if let Some(c) = outcome.consolidated {
        println!(
            "[2] 원본 model.bin 직접 갱신 완료! (버킷 {}개, 평가 정확도 {:.2}% -> {:.2}%)",
            c.report.changed_buckets,
            c.base_acc * 100.0,
            c.new_acc * 100.0
        );
    }

    // 3. user_adapt.bin 없이 새 model.bin 단독으로 다시 불러와 확인
    let fresh = IntentClassifier::from_file(&model_path)?;
    let after = fresh.predict(text);
    println!("[3] 새 model.bin 단독 판별: \"{}\" -> {} ({:.1}%)", text, after.label, after.confidence * 100.0);

    Ok(())
}
