use serde_json::Value;
use std::process::Command;

fn run(args: &[&str]) -> Vec<u8> {
    let output = Command::new(env!("CARGO_BIN_EXE_ovo-server"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn export_yaml_validate_and_resume_a_saved_run() {
    let dir = std::env::temp_dir().join(format!("ovo-cli-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let layout = dir.join("school.yaml");
    let recording = dir.join("session.json");
    std::fs::write(
        &layout,
        run(&["layout", "--preset", "school", "--format", "yaml"]),
    )
    .unwrap();
    let path = layout.to_str().unwrap();
    let save = recording.to_str().unwrap();
    let report: Value = serde_json::from_slice(&run(&["validate", "--layout", path])).unwrap();
    assert_eq!(report["error_count"], 0);
    let original = run(&[
        "run", "--layout", path, "--demo", "2", "--ticks", "5500", "--save", save,
    ]);
    let result: Value = serde_json::from_slice(&original).unwrap();
    assert_eq!(result["kpi"]["completed_putaways"], 2);
    assert_eq!(result["kpi"]["total_collisions"], 0);
    assert_eq!(original, run(&["run", "--recording", save]));
    let resumed = run(&["run", "--recording", save, "--ticks", "300"]);
    assert_eq!(
        resumed,
        run(&["run", "--layout", path, "--demo", "2", "--ticks", "5800"])
    );
    std::fs::remove_file(layout).unwrap();
    std::fs::remove_file(recording).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn seeded_shift_is_reproducible_and_invalid_options_are_errors() {
    let args = ["shift", "--hours", "0.1", "--rate", "60", "--seed", "31"];
    let result = run(&args);
    assert_eq!(result, run(&args));
    let report: Value = serde_json::from_slice(&result).unwrap();
    assert_eq!(report["demand_arrivals"], 6);
    for args in [
        ["shift", "--hours", "NaN"],
        ["shift", "--rate", "-1"],
        ["run", "--ticks", "-2"],
        ["run", "--rate", "30"],
        ["serve", "--events", "bad"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ovo-server"))
            .args(args)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!output.stderr.is_empty());
    }
}

#[test]
fn physical_plan_runs_to_duration_and_resumes_mid_shift() {
    let dir = std::env::temp_dir().join(format!("ovo-shift-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let plan = dir.join("plan.json");
    let save = dir.join("run.json");
    std::fs::write(&plan, r#"{"hours":0.01,"inbound_per_hour":120,"outbound_per_hour":0,"seed":31,"initial_fill":0.3}"#).unwrap();
    let path = plan.to_str().unwrap();
    let record = save.to_str().unwrap();
    let whole = run(&["run", "--preset", "school", "--shift-plan", path]);
    let result: Value = serde_json::from_slice(&whole).unwrap();
    assert_eq!(result["kpi"]["tick"], 720);
    assert_eq!(result["shift"]["seeded_pallets"], 27);
    assert_eq!(result["shift"]["stopped"], false);
    run(&[
        "run",
        "--preset",
        "school",
        "--shift-plan",
        path,
        "--ticks",
        "250",
        "--save",
        record,
    ]);
    assert_eq!(
        whole,
        run(&["run", "--recording", record, "--ticks", "470"])
    );
    std::fs::remove_dir_all(dir).unwrap();
}
