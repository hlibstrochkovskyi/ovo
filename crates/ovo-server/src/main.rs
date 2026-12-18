use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, driving_school_spec, mega_warehouse_spec};
use ovo_schema::spec::LayoutSpec;
use ovo_server::{AppState, Recording, TimedInput, build_router, with_static_files};
use ovo_sim::engine::SimConfig;
use ovo_sim::nn::MlpModel;
use ovo_sim::shift::ShiftPlan;
use ovo_sim::surrogate::SurrogateEngine;
use ovo_sim::wms::{AbcCongestionSlotter, HeuristicDispatcher};
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const DEFAULT_WEB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../web/dist");

const HELP: &str = r#"OVO warehouse simulator

ovo-server [serve] [--port 8787] [--demo 24 | --shift-plan FILE] [--recording FILE] [--pilot-model FILE] [--web DIR]
ovo-server run [--ticks N] [--demo N | --events FILE | --shift-plan FILE] [--save FILE] [--recording FILE] [--pilot-model FILE]
ovo-server shift [--hours 8] [--rate 300] [--fill 0.45] [--skus 500] [--seed 42]
ovo-server layout [--format json|yaml]
ovo-server validate

Choose --preset hub|mega|large|school or --layout FILE.json|FILE.yaml for any new session.
Generated warehouses support --fleet N, --aisle-width M and --chargers N.
For paired physical experiments use python3 training/experiment.py examples/experiment.json --out training/runs/comparison
The default hub has 64 forklifts. The server listens on localhost and starts paused.
Serve opens Mission Control at the root URL from web/dist or --web DIR.
Use --demo to queue inbound pallets across the available inbound docks.
Run advances the physical simulation by N ticks. Events use absolute ticks in order.
Use --shift-plan FILE to schedule physical demand from a JSON plan. For example
{"hours":1,"inbound_per_hour":40,"outbound_per_hour":40,"start_hour":9,"initial_fill":0.3,"skus":400,"seed":7}
Run defaults to the duration of a new plan when --ticks is omitted. Serve starts paused.
Events can also use {"tick":0,"action":"start_shift","plan":{...}} and {"tick":100,"action":"stop_shift"}.
Stopping demand leaves existing orders and inventory intact.
Shift runs the event-based simulation. Rate is demand arrivals per hour.
Layout writes the selected layout to stdout. Validate prints its engineering report.
Run and serve accept --pilot-model FILE, --dispatcher-model FILE and --slotter-model FILE.
The recording includes each loaded model. Generate strategic policies with
.venv/bin/python training/train_macro.py --out training/runs/policies
Save writes a new recording file. Resume a recording at its saved position with --recording.
Faults suspend a truck's job until its deadline or an earlier repair. Example events
[{"tick":100,"action":"fault_forklift","forklift_id":0,"duration_ticks":600},
 {"tick":300,"action":"repair_forklift","forklift_id":0}]
Export the live session with GET /api/sim/recording and inspect it with GET /api/sim/status.

Example event file
[{"tick":0,"action":"enqueue","command":{"type":"putaway","command_id":1,"sku_id":3,
  "pallet_spec_id":"eur_1200x800","mass_kg":500,"velocity_class":"a","source_dock_id":"IN-00"}}]
"#;

#[derive(Default)]
struct Options(BTreeMap<String, String>);

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut options = Self::default();
        while let Some(key) = args.next() {
            if !key.starts_with("--") {
                return Err(format!("unexpected argument {key}").into());
            }
            let value = args
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| format!("{key} needs a value"))?;
            if options.0.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate option {key}").into());
            }
        }
        Ok(options)
    }

    fn take(&mut self, key: &str) -> Option<String> {
        self.0.remove(key)
    }

    fn number<T: FromStr>(&mut self, key: &str, default: T) -> Result<T> {
        match self.take(key) {
            None => Ok(default),
            Some(value) => value
                .parse()
                .map_err(|_| format!("invalid {key} value {value}").into()),
        }
    }

    fn finish(self) -> Result<()> {
        if let Some(key) = self.0.keys().next() {
            return Err(format!("unsupported option {key}").into());
        }
        Ok(())
    }

    fn layout(&mut self) -> Result<LayoutSpec> {
        if let Some(path) = self.take("--layout") {
            let text = fs::read_to_string(&path)?;
            return Ok(if path.ends_with(".yaml") || path.ends_with(".yml") {
                LayoutSpec::from_yaml(&text)?
            } else {
                LayoutSpec::from_json(&text)?
            });
        }
        let mut cfg = match self.take("--preset").as_deref().unwrap_or("hub") {
            "hub" => MegaWarehouseConfig::hub(),
            "mega" => MegaWarehouseConfig::default(),
            "large" => MegaWarehouseConfig::large(),
            "school" => return Ok(driving_school_spec(4.2)),
            other => return Err(format!("unknown preset {other}").into()),
        };
        cfg.forklift_count = self.number("--fleet", cfg.forklift_count)?;
        cfg.aisle_width_m = self.number("--aisle-width", cfg.aisle_width_m)?;
        cfg.charger_count = self.number("--chargers", cfg.charger_count)?;
        if !(1..=512).contains(&cfg.forklift_count)
            || !(1..=256).contains(&cfg.charger_count)
            || !(1.0..=30.0).contains(&cfg.aisle_width_m)
        {
            return Err("expected 1–512 forklifts, 1–256 chargers and 1–30 m aisles".into());
        }
        Ok(mega_warehouse_spec(&cfg))
    }
}

fn shift(mut options: Options) -> Result<()> {
    let layout = options.layout()?;
    let hours = options.number("--hours", 8.0_f64)?;
    let rate = options.number("--rate", 300.0_f64)?;
    let fill = options.number("--fill", 0.45_f32)?;
    let skus = options.number("--skus", 500_u32)?;
    let seed = options.number("--seed", 42_u64)?;
    options.finish()?;
    if !hours.is_finite()
        || hours <= 0.0
        || !(hours * 3600.0).is_finite()
        || !rate.is_finite()
        || rate < 0.0
        || !(0.0..=0.95).contains(&fill)
        || skus == 0
    {
        return Err(
            "hours and skus must be positive, rate nonnegative and fill in [0,0.95]".into(),
        );
    }
    let world = Arc::new(compile_layout(&layout)?);
    let mut sim = SurrogateEngine::new(world, seed, fill, skus);
    let metrics = sim.run_shift(
        hours * 3600.0,
        rate,
        skus,
        &HeuristicDispatcher,
        &AbcCongestionSlotter,
    );
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}

async fn serve(state: Arc<AppState>, port: u16, web: PathBuf) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    eprintln!(
        "OVO listening on http://{} (paused)",
        listener.local_addr()?
    );
    if !web.join("index.html").is_file() {
        eprintln!(
            "Mission Control is not built at {}. Run npm install && npm run build in web/",
            web.display()
        );
    }
    let bg_state = state.clone();
    tokio::spawn(async move {
        let mut interval =
            tokio::time::interval(Duration::from_secs_f32(bg_state.step_seconds().await));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            bg_state.advance_if_running().await;
        }
    });
    axum::serve(listener, with_static_files(build_router(state), web)).await?;
    Ok(())
}

async fn execute() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args
        .peek()
        .is_some_and(|s| matches!(s.as_str(), "help" | "-h" | "--help"))
    {
        print!("{HELP}");
        return Ok(());
    }
    let command = args
        .next_if(|s| !s.starts_with("--"))
        .unwrap_or_else(|| "serve".into());
    let mut options = Options::parse(args)?;
    match command.as_str() {
        "layout" => {
            let layout = options.layout()?;
            let format = options.take("--format");
            options.finish()?;
            match format.as_deref().unwrap_or("json") {
                "json" => println!("{}", layout.to_json_pretty()?),
                "yaml" => println!("{}", layout.to_yaml()?),
                other => return Err(format!("unknown format {other}").into()),
            }
            return Ok(());
        }
        "validate" => {
            let layout = options.layout()?;
            options.finish()?;
            let world = compile_layout(&layout)?;
            println!("{}", serde_json::to_string_pretty(&world.validation)?);
            if !world.validation.is_valid() {
                return Err("layout failed validation".into());
            }
            return Ok(());
        }
        "shift" => return shift(options),
        "serve" | "run" => {}
        _ => return Err(format!("unknown command {command}").into()),
    }
    let state = if let Some(file) = options.take("--recording") {
        let recording: Recording = serde_json::from_slice(&fs::read(file)?)?;
        recording.restore()?
    } else {
        let layout = options.layout()?;
        AppState::new(&layout, SimConfig::default())?
    };
    let report = state.report().await;
    let start = report.kpi.tick;
    let mut models = Vec::new();
    for flag in [
        "--pilot-model",
        "--dispatcher-model",
        "--slotter-model",
        "--router-model",
    ] {
        if let Some(path) = options.take(flag) {
            if report.latest_tick > start {
                return Err(format!(
                    "{flag} would discard the inputs recorded after the resume tick"
                )
                .into());
            }
            let model = MlpModel::from_bytes(&fs::read(&path)?)
                .map_err(|e| format!("invalid model {path}: {e}"))?;
            models.push(match flag {
                "--pilot-model" => TimedInput::swap_pilot_neural(start, model),
                "--dispatcher-model" => TimedInput::swap_dispatcher_neural(start, model),
                "--router-model" => TimedInput::swap_router_neural(start, model),
                _ => TimedInput::swap_slotter_neural(start, model),
            });
        }
    }
    let mut default_ticks = 0;
    let mut events = if let Some(path) = options.take("--shift-plan") {
        if report.latest_tick > start {
            return Err(
                "--shift-plan would discard the inputs recorded after the resume tick".into(),
            );
        }
        let plan: ShiftPlan = serde_json::from_slice(&fs::read(path)?)?;
        default_ticks = plan.duration_ticks(report.tick_seconds)?;
        vec![TimedInput::start_shift(start, plan)]
    } else if command == "run"
        && let Some(path) = options.take("--events")
    {
        serde_json::from_slice::<Vec<TimedInput>>(&fs::read(path)?)?
    } else {
        let n = options.number("--demo", 0_usize)?;
        state.demo_inputs(n).await?
    };
    events.splice(0..0, models);
    if command == "serve" {
        let port = options.number("--port", 8787_u16)?;
        let web = options
            .take("--web")
            .map_or_else(|| PathBuf::from(DEFAULT_WEB), PathBuf::from);
        options.finish()?;
        state.run_until(events, start).await?;
        return serve(state, port, web).await;
    }
    let mut ticks = options.number("--ticks", default_ticks)?;
    if default_ticks > 0 {
        let drain = options.number("--drain-seconds", 0u32)?;
        ticks = ticks
            .checked_add((f64::from(drain) / f64::from(report.tick_seconds)).round() as u64)
            .ok_or("drain duration overflow")?;
    }
    let end = start.checked_add(ticks).ok_or("tick overflow")?;
    let save = options.take("--save");
    options.finish()?;
    let report = state.run_until(events, end).await?;
    if let Some(path) = save {
        let bytes = serde_json::to_vec(&state.recording().await)?;
        fs::File::create_new(path)?.write_all(&bytes)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match execute().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("OVO failed to run. {error}");
            ExitCode::FAILURE
        }
    }
}
