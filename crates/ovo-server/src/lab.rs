use super::*;
use ovo_sim::collision::{LIDAR_RANGE_M, LIDAR_RAYS};
use ovo_sim::micro_env::{CurriculumStage, MicroArena, VecMicroEnv};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

type Error = (StatusCode, String);
fn invalid(e: impl ToString) -> Error {
    (StatusCode::UNPROCESSABLE_ENTITY, e.to_string())
}
type Lab = Arc<tokio::sync::Mutex<Trainer>>;

pub(super) fn routes() -> Router {
    Router::new()
        .route(
            "/api/lab/motion",
            get(|| async {
                (
                    [(axum::http::header::CONTENT_TYPE, "application/json")],
                    include_str!("../../../models/maneuver_pilot.json"),
                )
            }),
        )
        .route("/api/lab/policy/{run}/{version}/{role}", get(policy))
        .route("/api/lab/evaluate", post(evaluate))
        .route(
            "/api/lab/training",
            get(progress).post(start).delete(cancel),
        )
        .route("/api/lab/checkpoint/{run}/{version}", get(checkpoint))
        .with_state(Lab::default())
}

#[derive(Deserialize)]
struct Trial {
    model: Option<MlpModel>,
    stage: u8,
    seed: u64,
    episodes: u32,
    shield: bool,
    width: f32,
}
#[derive(Serialize)]
struct Frame {
    tick: u32,
    trucks: Vec<[f32; 9]>,
    lidar: [f32; LIDAR_RAYS],
    reward: f32,
}
impl Frame {
    fn capture(arena: &MicroArena, obs: &[f32; MICRO_OBS_DIM], reward: f32) -> Self {
        let f = &arena.engine.forklifts;
        Self {
            tick: arena.step_count,
            trucks: (0..f.len())
                .map(|i| {
                    [
                        f.x[i],
                        f.y[i],
                        f.yaw[i],
                        f.v_front[i],
                        f.steer[i],
                        f.mast_h[i],
                        f.mast_tilt_deg[i],
                        f.status_flags[i] as f32,
                        f32::from(f.carried_pallet[i].is_valid()),
                    ]
                })
                .collect(),
            lidar: std::array::from_fn(|i| obs[20 + i] * LIDAR_RANGE_M),
            reward,
        }
    }
}

async fn evaluate(Json(trial): Json<Trial>) -> Result<Json<Value>, Error> {
    if !(1..=128).contains(&trial.episodes) || !(3.0..=7.0).contains(&trial.width) {
        return Err(invalid("Expected 1–128 trials and a 3–7 m aisle"));
    }
    let stage = CurriculumStage::from_id(trial.stage).ok_or_else(|| invalid("Unknown exercise"))?;
    if let Some(model) = &trial.model {
        model.check_shape(MICRO_OBS_DIM, 2, 256).map_err(invalid)?;
    }
    tokio::task::spawn_blocking(move || run_trial(trial, stage))
        .await
        .map_err(invalid)?
}
fn run_trial(trial: Trial, stage: CurriculumStage) -> Result<Json<Value>, Error> {
    let mut env =
        VecMicroEnv::new(1, trial.seed, stage, trial.width, trial.shield).map_err(invalid)?;
    let a = &mut env.arenas[0];
    let layout = ovo_schema::generator::driving_school_spec(trial.width);
    let world =
        world_view::WorldView::build(&a.engine.world, &layout, &a.engine.forklifts.archetype_idx);
    let goal = a.goal_pose;
    let partner_goal = a.partner_goal();
    if partner_goal.is_some() {
        a.partner = trial.model.clone().map(Arc::new);
    }
    let slot = a.goal_slot.is_valid().then_some(a.goal_slot.0);
    let mut frames = vec![Frame::capture(a, &a.observe(), 0.)];
    let mut success = 0;
    let mut collisions = 0;
    let mut timeout = 0;
    let mut steps = 0;
    let mut shield = 0;
    let mut reward = 0.;
    let mut outcome = "";
    for episode in 0..trial.episodes {
        let mut obs = if episode == 0 { a.observe() } else { a.reset() };
        loop {
            let action = trial
                .model
                .as_ref()
                .and_then(|m| a.policy_action(m, &obs))
                .unwrap_or_else(|| a.expert_action());
            let (next, r, done, truncated) = a.advance(action, false);
            obs = next;
            reward += f64::from(r);
            if episode == 0 {
                frames.push(Frame::capture(a, &obs, reward as f32));
            }
            if done || truncated {
                steps += a.step_count;
                shield += a.engine.total_shield_interventions;
                let result = if a.last_success {
                    success += 1;
                    "Success"
                } else if truncated {
                    timeout += 1;
                    "Timeout"
                } else {
                    collisions += 1;
                    "Collision"
                };
                if episode == 0 {
                    outcome = result;
                }
                break;
            }
        }
    }
    Ok(Json(
        json!({"world":world,"goal":goal,"partner_goal":partner_goal,"slot":slot,"dt":a.engine.config.dt,"lidar_height_m":LIDAR_HEIGHT_M,"frames":frames,"outcome":outcome,"success":success,"collisions":collisions,"timeouts":timeout,"shield":shield,"episodes":trial.episodes,"mean_steps":steps as f64/trial.episodes as f64,"mean_reward":reward/trial.episodes as f64}),
    ))
}

#[derive(Default)]
struct Trainer {
    child: Option<Child>,
    run: Option<u64>,
    state: &'static str,
}

impl Trainer {
    fn update(&mut self) -> Result<(), Error> {
        if let Some(c) = self.child.as_mut()
            && let Some(code) = c.try_wait().map_err(invalid)?
        {
            self.state = if code.success() { "complete" } else { "failed" };
            self.child = None;
        }
        Ok(())
    }
    fn stop(&mut self) -> Result<(), Error> {
        if let Some(child) = self.child.as_mut() {
            child.kill().map_err(invalid)?;
            child.wait().map_err(invalid)?;
            self.child = None;
            self.state = "stopped";
        }
        Ok(())
    }
}
impl Drop for Trainer {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn output(id: u64) -> PathBuf {
    root().join("training/runs").join(format!("lab-{id}"))
}

#[derive(Deserialize)]
struct Train {
    #[serde(default)]
    strategy: bool,
    #[serde(default)]
    stages: Vec<u8>,
    rounds: u8,
    seed: u32,
    init: Option<MlpModel>,
}
async fn start(State(lab): State<Lab>, Json(settings): Json<Train>) -> Result<Json<u64>, Error> {
    let mut trainer = lab.lock().await;
    trainer.update()?;
    if trainer.child.is_some() {
        return Err((StatusCode::CONFLICT, "Training is already running".into()));
    }
    let mut stages = settings.stages;
    stages.sort_unstable();
    stages.dedup();
    if !(1..=40).contains(&settings.rounds)
        || (settings.strategy && settings.init.is_some())
        || (!settings.strategy && (stages.is_empty() || stages.iter().any(|&v| v > 9)))
    {
        return Err(invalid("Choose exercises and 1–40 training rounds"));
    }
    if let Some(model) = &settings.init {
        model.check_shape(MICRO_OBS_DIM, 2, 256).map_err(invalid)?;
        if stages.iter().any(|v| matches!(v, 2 | 3)) {
            return Err(invalid(
                "PPO requires full-policy exercises. Choose 0, 1 or 4–9.",
            ));
        }
    }
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(invalid)?
        .as_micros() as u64;
    let dir = output(id);
    std::fs::create_dir_all(dir.parent().unwrap()).map_err(invalid)?;
    std::fs::create_dir(&dir).map_err(invalid)?;
    let python = root().join(".venv/bin/python");
    let mut job = Command::new(if python.is_file() {
        python
    } else {
        PathBuf::from("python3")
    });
    job.current_dir(root())
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "4");
    if settings.strategy {
        job.arg("training/train_macro.py")
            .arg("--rounds")
            .arg(settings.rounds.to_string());
    } else if let Some(init) = settings.init {
        let path = dir.join("initial.json");
        std::fs::write(&path, serde_json::to_vec(&init).map_err(invalid)?).map_err(invalid)?;
        job.arg("training/finetune_ppo.py")
            .arg("--init")
            .arg(path)
            .arg("--iterations")
            .arg(settings.rounds.to_string())
            .args(["--checkpoint-every", "1", "--eval-stages"])
            .args(stages.iter().map(u8::to_string));
    } else {
        job.arg("training/train_pilot.py")
            .arg("--rounds")
            .arg(settings.rounds.to_string())
            .args([
                "--epochs",
                "30",
                "--perception-noise",
                "0.1",
                "--save-demos",
                "--checkpoints",
            ])
            .args((1..=settings.rounds).map(|r| r.to_string()));
    }
    if !settings.strategy {
        job.arg("--stages")
            .args(stages.iter().map(u8::to_string))
            .args(["--envs", "24", "--eval-episodes", "40"]);
    }
    let log = std::fs::File::create(dir.join("log.txt")).map_err(invalid)?;
    let child = job
        .arg("--out")
        .arg(&dir)
        .arg("--seed")
        .arg(settings.seed.to_string())
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(invalid)?)
        .stderr(log)
        .spawn()
        .map_err(invalid)?;
    trainer.run = Some(id);
    trainer.child = Some(child);
    trainer.state = "training";
    Ok(Json(id))
}
async fn progress(State(lab): State<Lab>) -> Result<Json<Value>, Error> {
    let mut trainer = lab.lock().await;
    trainer.update()?;
    let Some(run) = trainer.run else {
        return Ok(Json(json!({"state":"idle"})));
    };
    let state = trainer.state;
    drop(trainer);
    let path = output(run);
    let report = tokio::fs::read(path.join("progress.json"))
        .await
        .ok()
        .and_then(|buf| serde_json::from_slice::<Value>(&buf).ok());
    let last = tokio::fs::read_to_string(path.join("log.txt"))
        .await
        .unwrap_or_default()
        .lines()
        .last()
        .unwrap_or("")
        .to_string();
    Ok(Json(
        json!({"run":run,"state":state,"report":report,"last":last}),
    ))
}
async fn cancel(State(lab): State<Lab>, Json(_): Json<()>) -> Result<StatusCode, Error> {
    let mut trainer = lab.lock().await;
    trainer.update()?;
    trainer.stop()?;
    Ok(StatusCode::NO_CONTENT)
}
async fn checkpoint(Path((id, version)): Path<(u64, u32)>) -> Result<Json<MlpModel>, StatusCode> {
    let bytes = tokio::fs::read(output(id).join(format!("pilot_v{version}.json")))
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    MlpModel::from_bytes(&bytes)
        .map(Json)
        .map_err(|_| StatusCode::UNPROCESSABLE_ENTITY)
}

async fn policy(
    Path((id, version, role)): Path<(u64, u32, String)>,
) -> Result<Json<MlpModel>, StatusCode> {
    if !matches!(role.as_str(), "dispatcher" | "slotter") {
        return Err(StatusCode::NOT_FOUND);
    }
    let bytes = tokio::fs::read(output(id).join(format!("{role}_v{version}.json")))
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    MlpModel::from_bytes(&bytes)
        .map(Json)
        .map_err(|_| StatusCode::UNPROCESSABLE_ENTITY)
}
