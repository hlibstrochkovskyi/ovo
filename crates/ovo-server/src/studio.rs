use super::*;
use axum::extract::Request;
use axum::http::Uri;
use axum::response::Response;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use std::collections::BTreeMap;
use tower::ServiceExt;

type Error = (StatusCode, String);
fn invalid(error: impl ToString) -> Error {
    (StatusCode::UNPROCESSABLE_ENTITY, error.to_string())
}

#[derive(Default)]
struct Drafts {
    next: u64,
    sessions: BTreeMap<u64, (String, Router, tokio::task::JoinHandle<()>)>,
}
type Pool = Arc<RwLock<Drafts>>;

pub(super) fn routes() -> Router {
    Router::new()
        .route("/api/studio/preset/{name}", get(preset))
        .route("/api/studio/import", post(import))
        .route("/api/studio/yaml", post(yaml))
        .route("/api/studio/inspect", post(inspect))
        .route("/api/studio/runs", get(list).post(launch))
        .route("/api/studio/runs/{id}", axum::routing::delete(close))
        .nest("/draft", Router::new().fallback(forward))
        .with_state(Pool::default())
}

async fn preset(Path(name): Path<String>) -> Result<Json<LayoutSpec>, StatusCode> {
    let cfg = match name.as_str() {
        "school" => return Ok(Json(driving_school_spec(4.2))),
        "hub" => MegaWarehouseConfig::hub(),
        "mega" => MegaWarehouseConfig::default(),
        "corner" => MegaWarehouseConfig {
            g_shaped: true,
            ..MegaWarehouseConfig::hub()
        },
        "large" => MegaWarehouseConfig {
            width_m: 300.,
            depth_m: 200.,
            forklift_count: 320,
            charger_count: 60,
            inbound_docks: 20,
            outbound_docks: 20,
            ..Default::default()
        },
        _ => return Err(StatusCode::NOT_FOUND),
    };
    Ok(Json(mega_warehouse_spec(&cfg)))
}

async fn import(text: String) -> Result<Json<LayoutSpec>, Error> {
    LayoutSpec::from_yaml(&text).map(Json).map_err(invalid)
}

async fn yaml(Json(layout): Json<LayoutSpec>) -> Result<String, Error> {
    layout.to_yaml().map_err(invalid)
}

#[derive(Serialize)]
struct Inspection {
    bays: Vec<[[f32; 2]; 4]>,
    aisles: Vec<[[f32; 2]; 2]>,
    rack_slots: usize,
    trucks: usize,
    report: ValidationReport,
}

async fn inspect(Json(layout): Json<LayoutSpec>) -> Result<Json<Inspection>, Error> {
    tokio::task::spawn_blocking(move || {
        let w = compile_layout(&layout).map_err(invalid)?;
        Ok(Json(Inspection {
            bays: w
                .bays
                .iter()
                .map(|b| b.obb.corners().map(|p| p.to_array()))
                .collect(),
            aisles: w
                .topology
                .aisles
                .iter()
                .map(|a| [a.start_pos.to_array(), a.end_pos.to_array()])
                .collect(),
            rack_slots: w.slots.rack_slot_ids.len(),
            trucks: w.fleet_spawns.len(),
            report: w.validation,
        }))
    })
    .await
    .map_err(invalid)?
}

async fn list(State(pool): State<Pool>) -> Json<Vec<(u64, String)>> {
    Json(
        pool.read()
            .await
            .sessions
            .iter()
            .map(|(&id, (name, ..))| (id, name.clone()))
            .collect(),
    )
}

async fn launch(
    State(pool): State<Pool>,
    Json(layout): Json<LayoutSpec>,
) -> Result<Json<u64>, Error> {
    let name = layout.name.clone();
    let state = tokio::task::spawn_blocking(move || {
        let session = Session::new(layout, SimConfig::default()).map_err(invalid)?;
        if !session.sim.engine.world.validation.is_valid() {
            return Err(invalid("Resolve engineering errors before launching"));
        }
        Ok(AppState::from_session(session))
    })
    .await
    .map_err(invalid)??;
    let mut drafts = pool.write().await;
    if drafts.sessions.len() >= 4 {
        return Err((
            StatusCode::CONFLICT,
            "Close an unused Studio run before launching another".into(),
        ));
    }
    drafts.next += 1;
    let id = drafts.next;
    let router = session_router(state.clone());
    let weak = Arc::downgrade(&state);
    let worker = tokio::spawn(async move {
        let mut clock = tokio::time::interval(Duration::from_secs_f32(SimConfig::default().dt));
        clock.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            clock.tick().await;
            let Some(state) = weak.upgrade() else {
                break;
            };
            if state.session.read().await.running {
                state.advance_if_running().await;
            }
        }
    });
    drafts.sessions.insert(id, (name, router, worker));
    Ok(Json(id))
}

async fn close(State(pool): State<Pool>, Path(id): Path<u64>) -> StatusCode {
    match pool.write().await.sessions.remove(&id) {
        Some((_, _, worker)) => {
            worker.abort();
            StatusCode::NO_CONTENT
        }
        None => StatusCode::NOT_FOUND,
    }
}

async fn forward(State(pool): State<Pool>, mut request: Request) -> Result<Response, StatusCode> {
    let uri = request
        .uri()
        .path_and_query()
        .ok_or(StatusCode::NOT_FOUND)?
        .as_str();
    let (id, rest) = uri
        .trim_start_matches('/')
        .split_once('/')
        .ok_or(StatusCode::NOT_FOUND)?;
    let id = id.parse::<u64>().map_err(|_| StatusCode::NOT_FOUND)?;
    let router = pool
        .read()
        .await
        .sessions
        .get(&id)
        .map(|s| s.1.clone())
        .ok_or(StatusCode::NOT_FOUND)?;
    *request.uri_mut() = format!("/{rest}")
        .parse::<Uri>()
        .map_err(|_| StatusCode::BAD_REQUEST)?;
    Ok(router.oneshot(request).await.unwrap())
}
