use ovo_schema::generator::driving_school_spec;
use ovo_server::{AppState, encode_binary_frame};
use ovo_sim::engine::SimConfig;
use ovo_sim::replay::PackedForkliftFrame;

#[test]
fn server_state_and_packed_binary_frame_layout() {
    let spec = driving_school_spec(4.2);
    let state = AppState::new(&spec, SimConfig::default()).unwrap();
    {
        let mut sim = state.sim.write().unwrap();
        let mut replay = state.replay.write().unwrap();
        for _ in 0..20 {
            sim.step();
            replay.record_tick(sim.engine.tick, &sim.engine.forklifts);
        }
    }
    let sim = state.sim.read().unwrap();
    let mut frames = Vec::new();
    PackedForkliftFrame::pack_all(&sim.engine.forklifts, &mut frames);
    assert_eq!(std::mem::size_of::<PackedForkliftFrame>(), 40);
    let mut bytes = Vec::new();
    encode_binary_frame(sim.engine.tick, &frames, &mut bytes);
    assert_eq!(bytes.len(), 16 + frames.len() * 40);
}
