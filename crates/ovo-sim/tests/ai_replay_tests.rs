use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_sim::engine::SimConfig;
use ovo_sim::kpi::KpiSnapshot;
use ovo_sim::micro_env::{CurriculumStage, VecMicroEnv};
use ovo_sim::nn::{
    Activation, DISPATCH_FEAT_DIM, DenseLayer, MICRO_OBS_DIM, MlpModel, NeuralDispatcher,
    NeuralPilot, NeuralSlotter, SLOT_FEAT_DIM,
};
use ovo_sim::replay::ReplayRecorder;
use ovo_sim::simulation::WarehouseSimulation;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn pure_rust_mlp_inference_and_neural_hot_swap() {
    let pilot_model = MlpModel::new(
        "micro_driver_v1",
        1,
        vec![
            DenseLayer::zeros(MICRO_OBS_DIM, 128, Activation::Tanh),
            DenseLayer::zeros(128, 128, Activation::Tanh),
            DenseLayer::zeros(128, 2, Activation::Tanh),
        ],
    )
    .unwrap();
    let slot_model = MlpModel::new(
        "slotter_v1",
        1,
        vec![
            DenseLayer::zeros(SLOT_FEAT_DIM, 64, Activation::Relu),
            DenseLayer::zeros(64, 1, Activation::Linear),
        ],
    )
    .unwrap();
    let disp_model = MlpModel::new(
        "dispatcher_v1",
        1,
        vec![
            DenseLayer::zeros(DISPATCH_FEAT_DIM, 64, Activation::Relu),
            DenseLayer::zeros(64, 1, Activation::Linear),
        ],
    )
    .unwrap();

    let obs = [0.25f32; MICRO_OBS_DIM];
    let mut out = [0.0f32; 2];
    let t0 = Instant::now();
    for _ in 0..10_000 {
        pilot_model.forward_stack::<256>(&obs, &mut out).unwrap();
    }
    let us_per_inf = t0.elapsed().as_secs_f64() * 1e6 / 10_000.0;
    assert!(out[0].is_finite() && out[1].is_finite());

    let bytes = pilot_model.to_bytes();
    let roundtrip = MlpModel::from_bytes(&bytes).unwrap();
    assert_eq!(roundtrip.version, 1);

    let cfg = MegaWarehouseConfig {
        width_m: 70.0,
        depth_m: 50.0,
        aisle_width_m: 4.1,
        levels: 3,
        forklift_count: 10,
        inbound_docks: 2,
        outbound_docks: 2,
        charger_count: 4,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world, SimConfig::default());
    sim.swap_pilot(Box::new(NeuralPilot::new(pilot_model)));
    sim.swap_slotter(Box::new(NeuralSlotter { scorer: slot_model }));
    sim.swap_dispatcher(Box::new(NeuralDispatcher { scorer: disp_model }));
    for _ in 0..20 {
        sim.step();
    }
    let kpi = KpiSnapshot::collect(&sim);
    assert_eq!(kpi.tick, 20);
    eprintln!("MLP [52->128->128->2] inference: {:.2} us/call", us_per_inf);
}

#[test]
fn vec_micro_env_throughput_and_bc_dataset_recording() {
    let n_envs = 128usize;
    let mut vec_env =
        VecMicroEnv::new(n_envs, 7, CurriculumStage::StraightInsertion, 4.2, false).unwrap();
    let mut obs = vec![0.0f32; n_envs * MICRO_OBS_DIM];
    let mut rew = vec![0.0f32; n_envs];
    let mut term = vec![0u8; n_envs];
    let mut trunc = vec![0u8; n_envs];
    let actions = vec![0.4f32; n_envs * 2];

    vec_env.reset_all(&mut obs).unwrap();
    let steps = 200usize;
    let t0 = Instant::now();
    for _ in 0..steps {
        vec_env
            .step_batch(&actions, &mut obs, &mut rew, &mut term, &mut trunc)
            .unwrap();
    }
    let dt_s = t0.elapsed().as_secs_f64();
    let sps = (n_envs * steps) as f64 / dt_s;

    let mut small_env =
        VecMicroEnv::new(4, 11, CurriculumStage::AngledAlignment, 4.2, true).unwrap();
    let bc = small_env.record_bc_dataset(50).unwrap();
    assert_eq!(bc.len(), 200);
    assert!(
        bc.iter()
            .all(|t| t.action[0].is_finite() && t.action[1].is_finite())
    );

    eprintln!(
        "VecMicroEnv (128 envs): {:.0} env-steps/sec ({:.2} ms for {} steps)",
        sps,
        dt_s * 1000.0,
        n_envs * steps
    );
}

#[test]
fn replay_recorder_fits_8_hour_200_bot_shift_under_50mb() {
    let cfg = MegaWarehouseConfig {
        width_m: 140.0,
        depth_m: 90.0,
        aisle_width_m: 4.1,
        levels: 4,
        forklift_count: 200,
        inbound_docks: 6,
        outbound_docks: 6,
        charger_count: 20,
        include_pillars: false,
        ..MegaWarehouseConfig::default()
    };
    let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
    let mut sim = WarehouseSimulation::new(world, SimConfig::default());
    let mut rec = ReplayRecorder::new(200);

    for kf in 0..2880u64 {
        let tick = kf * 200;
        sim.engine.forklifts.x[0] = 5.0 + (kf as f32) * 0.01;
        rec.record_tick(tick, &sim.engine.forklifts);
    }

    let mb = rec.memory_bytes() as f64 / (1024.0 * 1024.0);
    assert!(
        mb < 50.0,
        "expected < 50 MB for 8h replay, got {:.2} MB",
        mb
    );

    let t0 = Instant::now();
    let (kf_tick, frames) = rec.decode_keyframe_at_or_before(300_123).unwrap();
    let seek_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(kf_tick, 300_000);
    assert_eq!(frames.len(), 200);
    eprintln!(
        "8h Replay (200 bots, 2880 LZ4 keyframes): {:.2} MB, seek decode: {:.1} us",
        mb, seek_us
    );
}

#[test]
fn malformed_models_and_nonfinite_inference_are_rejected() {
    let layer = DenseLayer::zeros(2, 1, Activation::Linear);
    let mut bad = layer.clone();
    bad.layer_norm_beta = Some(vec![1.0]);
    assert!(MlpModel::new("bad", 1, vec![bad]).is_err());
    let mut bad = layer.clone();
    bad.weights[0] = f32::INFINITY;
    assert!(MlpModel::new("bad", 1, vec![bad]).is_err());
    assert!(MlpModel::new("bad", 1, vec![layer.clone(), layer.clone()]).is_err());
    let mut huge = layer;
    huge.weights.fill(f32::MAX);
    let model = MlpModel::new("huge", 1, vec![huge]).unwrap();
    let mut out = [3.0];
    assert!(model.forward_stack::<1>(&[0.0, 0.0], &mut out).is_err());
    assert!(model.forward_stack::<2>(&[2.0, 2.0], &mut out).is_err());
    assert_eq!(out, [3.0]);
    let mut json = serde_json::to_value(model).unwrap();
    json["layers"][0]["weights"] = serde_json::json!([]);
    assert!(MlpModel::from_bytes(&serde_json::to_vec(&json).unwrap()).is_err());
}

#[test]
fn resets_are_clear_and_terminal_observations_survive_auto_reset() {
    for stage in [
        CurriculumStage::StraightInsertion,
        CurriculumStage::AngledAlignment,
        CurriculumStage::RightAngleStacking,
        CurriculumStage::TightAisleRandom,
    ] {
        let mut batch = VecMicroEnv::new(64, 43, stage, 4.2, false).unwrap();
        for arena in &mut batch.arenas {
            for _ in 0..4 {
                arena.reset();
                assert_eq!(
                    arena.engine.world.slots.level_index[arena.goal_slot.index()],
                    0
                );
                assert_eq!(arena.engine.pallets.records.len(), 1);
                let (_, _, done, _) = arena.step_action([0.0, 0.0]);
                assert!(!done, "{stage:?} unexpectedly ended on first step");
            }
            arena.max_steps = 2;
            let (_, _, done, truncated) = arena.step_action([0.0, 0.0]);
            assert!(truncated && !done && !arena.last_success);
            assert!(arena.final_observation.is_some());
            assert_eq!(arena.step_count, 0);
        }
    }
}

#[test]
fn straight_expert_engages_a_real_pallet_and_bad_batches_do_not_advance() {
    let mut batch =
        VecMicroEnv::new(32, 123, CurriculumStage::StraightInsertion, 4.2, false).unwrap();
    let mut obs = vec![0.0; 32 * MICRO_OBS_DIM];
    assert!(
        batch
            .step_batch(
                &[0.0; 64],
                &mut obs,
                &mut [0.0; 31],
                &mut [0; 32],
                &mut [0; 32]
            )
            .is_err()
    );
    assert!(
        batch
            .step_batch(
                &[f32::NAN; 64],
                &mut obs,
                &mut [0.0; 32],
                &mut [0; 32],
                &mut [0; 32]
            )
            .is_err()
    );
    for a in &mut batch.arenas {
        assert_eq!(a.step_count, 0);
        for _ in 0..a.max_steps {
            let (_, _, done, truncated) = a.step_action(a.expert_action());
            if done || truncated {
                break;
            }
        }
        assert!(
            a.last_success,
            "failed to engage: {:?}",
            a.final_observation.map(|o| o[..14].to_vec())
        );
        assert_eq!(a.final_observation.unwrap()[6], 1.0);
        assert_eq!(a.observe()[6], 0.0);
    }
}

#[test]
fn demonstrations_exclude_collisions_and_timeouts_at_every_stage() {
    for stage in [
        CurriculumStage::StraightInsertion,
        CurriculumStage::AngledAlignment,
        CurriculumStage::RightAngleStacking,
        CurriculumStage::TightAisleRandom,
    ] {
        let mut env = VecMicroEnv::new(4, 7, stage, 4.2, false).unwrap();
        let data = env.record_bc_dataset(240).unwrap();
        assert_eq!(data.len(), 4 * 240);
        for episode_batch in data.as_chunks::<240>().0 {
            assert!(episode_batch.iter().any(|t| t.done));
            assert!(
                episode_batch
                    .iter()
                    .filter(|t| t.done)
                    .all(|t| t.reward > 20.0)
            );
        }
    }
}

#[test]
fn driving_curriculum_completes_loaded_reverse_parking_and_crossing_trials() {
    use ovo_sim::micro_env::{CurriculumStage, VecMicroEnv};
    let mut env = VecMicroEnv::new(1, 7, CurriculumStage::DriveAisle, 4.2, true).unwrap();
    for stage in [4, 5, 6, 7, 8, 0] {
        env.set_stage(CurriculumStage::from_id(stage).unwrap());
        let a = &mut env.arenas[0];
        let mut successes = 0;
        for _ in 0..12 {
            assert_eq!(a.engine.forklifts.len(), if stage == 8 { 2 } else { 1 });
            assert_eq!(
                a.engine.forklifts.carried_pallet[0].is_valid(),
                matches!(stage, 5 | 6)
            );
            loop {
                let (_, _, done, timeout) = a.step_action(a.expert_action());
                if done || timeout {
                    successes += usize::from(a.last_success);
                    break;
                }
            }
        }
        println!("stage {stage} successes {successes}");
        assert!(successes >= 10, "stage {stage} passed {successes} of 12");
    }
}
