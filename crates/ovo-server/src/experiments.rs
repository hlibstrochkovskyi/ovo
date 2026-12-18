use super::*;
use serde_json::{Value, json};
use std::path::{Path as FsPath, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

type Error = (StatusCode, String);
type Runner = Arc<tokio::sync::Mutex<SweepRunner>>;

fn invalid(e: impl ToString) -> Error {
    (StatusCode::UNPROCESSABLE_ENTITY, e.to_string())
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn runs_dir() -> PathBuf {
    root().join("training/runs")
}

fn examples_dir() -> PathBuf {
    root().join("examples")
}

fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn is_safe_config(name: &str) -> bool {
    name.ends_with(".json")
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && !name.contains("..")
}

#[derive(Default)]
struct SweepRunner {
    child: Option<Child>,
    name: Option<String>,
    config: Option<String>,
    state: &'static str,
}

impl SweepRunner {
    fn update(&mut self) -> Result<(), Error> {
        if let Some(child) = self.child.as_mut()
            && let Some(status) = child.try_wait().map_err(invalid)?
        {
            self.state = if status.success() {
                "complete"
            } else {
                "failed"
            };
            self.child = None;
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<(), Error> {
        if let Some(child) = self.child.as_mut() {
            #[cfg(unix)]
            {
                let pgid = format!("-{}", child.id());
                let _ = Command::new("kill")
                    .args(["-TERM", &pgid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                std::thread::sleep(std::time::Duration::from_millis(100));
                let _ = Command::new("kill")
                    .args(["-KILL", &pgid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
            self.child = None;
            self.state = "stopped";
        }
        Ok(())
    }
}

impl Drop for SweepRunner {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

pub(super) fn routes() -> Router {
    Router::new()
        .route("/api/experiments", get(list_experiments))
        .route("/api/experiments/runs/{name}/summary", get(run_summary))
        .route("/api/experiments/runs/{name}/report", get(run_report))
        .route("/api/experiments/runs/{name}/csv", get(run_csv))
        .route(
            "/api/experiments/run",
            get(run_status).post(start_run).delete(cancel_run),
        )
        .with_state(Runner::default())
}

#[derive(Serialize)]
struct RunMeta {
    name: String,
    modified_s: u64,
    groups: usize,
    failed: u64,
    duration: f64,
    drain: f64,
    peak_orders_per_hour: f64,
    total_collisions: f64,
    has_report: bool,
}

#[derive(Serialize)]
struct ExperimentIndex {
    configs: Vec<String>,
    runs: Vec<RunMeta>,
}

fn read_configs(dir: &FsPath) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut configs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_safe_config(name) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        if val.get("plan").is_some() && val.get("seeds").is_some() {
            configs.push(name.to_string());
        }
    }
    configs.sort();
    configs
}

fn read_runs(dir: &FsPath) -> Vec<RunMeta> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut runs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_safe_name(name) {
            continue;
        }
        let summary_path = path.join("summary.json");
        let Ok(bytes) = std::fs::read(&summary_path) else {
            continue;
        };
        let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let Some(groups) = val.get("groups").and_then(Value::as_array) else {
            continue;
        };
        let modified_s = std::fs::metadata(&summary_path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let peak_orders_per_hour = groups
            .iter()
            .filter_map(|g| g.get("orders_per_hour").and_then(Value::as_f64))
            .fold(0.0f64, f64::max);
        let total_collisions = groups
            .iter()
            .filter_map(|g| g.get("total_collisions").and_then(Value::as_f64))
            .sum();
        runs.push(RunMeta {
            name: name.to_string(),
            modified_s,
            groups: groups.len(),
            failed: val.get("failed").and_then(Value::as_u64).unwrap_or(0),
            duration: val.get("duration").and_then(Value::as_f64).unwrap_or(0.0),
            drain: val.get("drain").and_then(Value::as_f64).unwrap_or(0.0),
            peak_orders_per_hour,
            total_collisions,
            has_report: path.join("report.html").is_file(),
        });
    }
    runs.sort_by(|a, b| {
        b.modified_s
            .cmp(&a.modified_s)
            .then_with(|| a.name.cmp(&b.name))
    });
    runs
}

async fn list_experiments() -> Json<ExperimentIndex> {
    let configs = read_configs(&examples_dir());
    let runs = read_runs(&runs_dir());
    Json(ExperimentIndex { configs, runs })
}

async fn run_summary(Path(name): Path<String>) -> Result<impl IntoResponse, StatusCode> {
    if !is_safe_name(&name) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let bytes = tokio::fs::read(runs_dir().join(&name).join("summary.json"))
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    Ok(([(axum::http::header::CONTENT_TYPE, "application/json")], bytes))
}

async fn run_report(Path(name): Path<String>) -> Result<impl IntoResponse, StatusCode> {
    if !is_safe_name(&name) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let bytes = tokio::fs::read(runs_dir().join(&name).join("report.html"))
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    Ok((
        [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
        bytes,
    ))
}

async fn run_csv(Path(name): Path<String>) -> Result<impl IntoResponse, StatusCode> {
    if !is_safe_name(&name) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let bytes = tokio::fs::read(runs_dir().join(&name).join("runs.csv"))
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    Ok((
        [(axum::http::header::CONTENT_TYPE, "text/csv; charset=utf-8")],
        bytes,
    ))
}

#[derive(Deserialize)]
struct StartRequest {
    config: String,
    name: Option<String>,
    #[serde(default = "default_jobs")]
    jobs: u8,
}

fn default_jobs() -> u8 {
    2
}

async fn start_run(
    State(runner): State<Runner>,
    Json(req): Json<StartRequest>,
) -> Result<Json<Value>, Error> {
    let mut guard = runner.lock().await;
    guard.update()?;
    if guard.child.is_some() {
        return Err((StatusCode::CONFLICT, "An experiment sweep is already running".into()));
    }
    if !is_safe_config(&req.config) {
        return Err(invalid("Invalid experiment configuration file"));
    }
    let config_path = examples_dir().join(&req.config);
    if !config_path.is_file() {
        return Err(invalid("Experiment configuration not found"));
    }
    if !(1..=4).contains(&req.jobs) {
        return Err(invalid("Parallel jobs must be between 1 and 4"));
    }
    let name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => {
            if !is_safe_name(custom) {
                return Err(invalid("Run name may use letters, digits, '-' and '_' only"));
            }
            custom.to_string()
        }
        None => {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(invalid)?
                .as_secs();
            let stem: String = req
                .config
                .trim_end_matches(".json")
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(48)
                .collect();
            let generated = format!("{stem}-{stamp}");
            if !is_safe_name(&generated) {
                return Err(invalid("Generated run name is invalid"));
            }
            generated
        }
    };
    let out_dir = runs_dir().join(&name);
    if out_dir.exists() {
        return Err((
            StatusCode::CONFLICT,
            "Choose a new output name; that run directory already exists".into(),
        ));
    }
    std::fs::create_dir_all(&out_dir).map_err(invalid)?;

    let engine = if let Ok(explicit) = std::env::var("OVO_ENGINE")
        && !explicit.is_empty()
    {
        PathBuf::from(explicit)
    } else {
        let current = std::env::current_exe().map_err(invalid)?;
        let release = root().join("target/release/ovo-server");
        let newer_release = release.is_file()
            && std::fs::metadata(&release)
                .and_then(|m| m.modified())
                .ok()
                >= std::fs::metadata(&current)
                    .and_then(|m| m.modified())
                    .ok();
        if newer_release { release } else { current }
    };
    let python = root().join(".venv/bin/python");
    let mut cmd = Command::new(if python.is_file() {
        python
    } else {
        PathBuf::from("python3")
    });
    let log = std::fs::File::create(out_dir.join("log.txt")).map_err(invalid)?;
    cmd.current_dir(root())
        .arg("training/experiment.py")
        .arg(&config_path)
        .arg("--out")
        .arg(&out_dir)
        .arg("--engine")
        .arg(engine)
        .arg("--jobs")
        .arg(req.jobs.to_string())
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(invalid)?)
        .stderr(log);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let child = cmd.spawn().map_err(invalid)?;
    guard.name = Some(name.clone());
    guard.config = Some(req.config);
    guard.child = Some(child);
    guard.state = "running";
    Ok(Json(json!({ "name": name, "state": "running" })))
}

async fn run_status(State(runner): State<Runner>) -> Result<Json<Value>, Error> {
    let mut guard = runner.lock().await;
    guard.update()?;
    let Some(name) = guard.name.clone() else {
        return Ok(Json(json!({ "state": "idle" })));
    };
    let state = guard.state;
    let config = guard.config.clone();
    drop(guard);
    let dir = runs_dir().join(&name);
    let log = tokio::fs::read_to_string(dir.join("log.txt"))
        .await
        .unwrap_or_default();
    let last = log.lines().last().unwrap_or("").to_string();
    let (mut completed, mut total) = (0u64, 0u64);
    for line in log.lines() {
        if let Some(first) = line.split_whitespace().next()
            && let Some((a, b)) = first.split_once('/')
            && let (Ok(done), Ok(all)) = (a.parse::<u64>(), b.parse::<u64>())
        {
            completed = done;
            total = all;
        }
    }
    Ok(Json(json!({
        "state": state,
        "name": name,
        "config": config,
        "completed": completed,
        "total": total,
        "last": last,
    })))
}

async fn cancel_run(State(runner): State<Runner>) -> Result<StatusCode, Error> {
    let mut guard = runner.lock().await;
    guard.update()?;
    guard.stop()?;
    Ok(StatusCode::NO_CONTENT)
}
