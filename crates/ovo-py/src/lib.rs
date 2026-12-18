mod macro_env;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods, ndarray::Array2,
};
use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_sim::micro_env::{CurriculumStage, VecMicroEnv};
use ovo_sim::nn::{MICRO_OBS_DIM, MlpModel};
use ovo_sim::surrogate::SurrogateEngine;
use ovo_sim::wms::{AbcCongestionSlotter, HeuristicDispatcher};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

fn stage_from_id(stage: u8) -> PyResult<CurriculumStage> {
    CurriculumStage::from_id(stage)
        .ok_or_else(|| PyValueError::new_err("stage must be between 0 and 9"))
}

fn borrow_error(_: numpy::BorrowError) -> PyErr {
    PyValueError::new_err("arrays must be distinct and output arrays must be writable")
}

type Dataset<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
);

#[pyclass]
struct PyVecMicroEnv {
    inner: VecMicroEnv,
}

#[pymethods]
impl PyVecMicroEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, stage=0, aisle_width_m=4.2, shield=false))]
    fn new(
        num_envs: usize,
        seed: u64,
        stage: u8,
        aisle_width_m: f32,
        shield: bool,
    ) -> PyResult<Self> {
        let st = stage_from_id(stage)?;
        Ok(Self {
            inner: VecMicroEnv::new(num_envs, seed, st, aisle_width_m, shield)
                .map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        MICRO_OBS_DIM
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    fn set_stage(&mut self, stage: u8) -> PyResult<()> {
        self.inner.set_stage(stage_from_id(stage)?);
        Ok(())
    }

    fn reset_into(&mut self, obs_out: &Bound<'_, PyArray2<f32>>) -> PyResult<()> {
        if obs_out.shape() != [self.inner.num_envs(), MICRO_OBS_DIM]
            || !obs_out.is_c_contiguous()
            || !obs_out.data().is_aligned()
        {
            return Err(PyValueError::new_err(
                "expected aligned C-contiguous observation matrix",
            ));
        }
        let mut obs = obs_out.try_readwrite().map_err(borrow_error)?;
        self.inner
            .reset_all(obs.as_slice_mut()?)
            .map_err(PyValueError::new_err)
    }

    fn step_into(
        &mut self,
        actions: &Bound<'_, PyArray2<f32>>,
        obs_out: &Bound<'_, PyArray2<f32>>,
        rewards_out: &Bound<'_, PyArray1<f32>>,
        terminated_out: &Bound<'_, PyArray1<u8>>,
        truncated_out: &Bound<'_, PyArray1<u8>>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        if actions.shape() != [n, 2]
            || obs_out.shape() != [n, MICRO_OBS_DIM]
            || rewards_out.shape() != [n]
            || terminated_out.shape() != [n]
            || truncated_out.shape() != [n]
        {
            return Err(PyValueError::new_err("invalid batch shapes"));
        }
        if !actions.is_c_contiguous()
            || !obs_out.is_c_contiguous()
            || !rewards_out.is_c_contiguous()
            || !terminated_out.is_c_contiguous()
            || !truncated_out.is_c_contiguous()
            || !actions.data().is_aligned()
            || !obs_out.data().is_aligned()
            || !rewards_out.data().is_aligned()
        {
            return Err(PyValueError::new_err(
                "expected aligned C-contiguous arrays",
            ));
        }
        let act = actions.try_readonly().map_err(borrow_error)?;
        let mut obs = obs_out.try_readwrite().map_err(borrow_error)?;
        let mut rew = rewards_out.try_readwrite().map_err(borrow_error)?;
        let mut term = terminated_out.try_readwrite().map_err(borrow_error)?;
        let mut trunc = truncated_out.try_readwrite().map_err(borrow_error)?;
        self.inner
            .step_batch(
                act.as_slice()?,
                obs.as_slice_mut()?,
                rew.as_slice_mut()?,
                term.as_slice_mut()?,
                trunc.as_slice_mut()?,
            )
            .map_err(PyValueError::new_err)
    }

    fn expert_into(&self, actions_out: &Bound<'_, PyArray2<f32>>) -> PyResult<()> {
        if actions_out.shape() != [self.inner.num_envs(), 2]
            || !actions_out.is_c_contiguous()
            || !actions_out.data().is_aligned()
        {
            return Err(PyValueError::new_err(
                "expected aligned C-contiguous action matrix",
            ));
        }
        let mut out = actions_out.try_readwrite().map_err(borrow_error)?;
        for (dst, arena) in out
            .as_slice_mut()?
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&self.inner.arenas)
        {
            *dst = arena.expert_action();
        }
        Ok(())
    }

    fn set_partner(&mut self, model_json: &str) -> PyResult<()> {
        let model = Arc::new(
            MlpModel::from_bytes(model_json.as_bytes())
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        model
            .check_shape(MICRO_OBS_DIM, 2, 256)
            .map_err(PyValueError::new_err)?;
        if self.inner.arenas[0].partner_goal().is_none() {
            return Err(PyValueError::new_err(
                "partner policy requires the shared crossing",
            ));
        }
        for arena in &mut self.inner.arenas {
            arena.partner = Some(model.clone());
        }
        Ok(())
    }

    fn partner_labels(&self) -> PyResult<Vec<(Vec<f32>, [f32; 2])>> {
        self.inner
            .arenas
            .iter()
            .map(|arena| {
                let (o, a) = arena
                    .partner_sample()
                    .ok_or_else(|| PyValueError::new_err("no trainable partner"))?;
                Ok((o.to_vec(), a))
            })
            .collect()
    }

    fn episode_ends(&self) -> Vec<(usize, bool, Vec<f32>)> {
        self.inner
            .arenas
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.final_observation.map(|o| (i, a.last_success, o.to_vec())))
            .collect()
    }

    fn record_bc<'py>(&mut self, py: Python<'py>, steps_per_env: usize) -> PyResult<Dataset<'py>> {
        if steps_per_env
            .checked_mul(self.inner.num_envs())
            .and_then(|n| n.checked_mul(std::mem::size_of::<ovo_sim::micro_env::BcTransition>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(PyValueError::new_err("dataset size overflow"));
        }
        let data = py
            .allow_threads(|| self.inner.record_bc_dataset(steps_per_env))
            .map_err(PyValueError::new_err)?;
        let total = data.len();
        let mut obs = Vec::with_capacity(total * MICRO_OBS_DIM);
        let mut acts = Vec::with_capacity(total * 2);
        let mut rews = Vec::with_capacity(total);
        for t in data {
            obs.extend_from_slice(&t.obs);
            acts.extend_from_slice(&t.action);
            rews.push(t.reward);
        }
        let obs_arr = Array2::from_shape_vec((total, MICRO_OBS_DIM), obs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let act_arr = Array2::from_shape_vec((total, 2), acts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let rew_arr = PyArray1::from_vec(py, rews);
        Ok((obs_arr, act_arr, rew_arr))
    }
}

#[pyfunction]
#[pyo3(signature = (hours=8.0, forklift_count=120, orders_per_hour=1800.0, seed=42, *, dock_queue_capacity=64, dock_rate_per_hour=45.0))]
fn run_surrogate_shift_json(
    py: Python<'_>,
    hours: f64,
    forklift_count: u32,
    orders_per_hour: f64,
    seed: u64,
    dock_queue_capacity: usize,
    dock_rate_per_hour: f32,
) -> PyResult<String> {
    if !hours.is_finite()
        || !(hours * 3600.0).is_finite()
        || hours <= 0.0
        || !orders_per_hour.is_finite()
        || orders_per_hour < 0.0
        || !dock_rate_per_hour.is_finite()
        || dock_rate_per_hour <= 0.0
        || forklift_count == 0
    {
        return Err(PyValueError::new_err("invalid shift parameters"));
    }
    py.allow_threads(|| {
        let cfg = MegaWarehouseConfig {
            width_m: 160.0,
            depth_m: 100.0,
            aisle_width_m: 4.1,
            levels: 4,
            forklift_count,
            inbound_docks: 8,
            outbound_docks: 8,
            charger_count: 24,
            include_pillars: true,
            sdf_resolution_m: 0.20,
            ..MegaWarehouseConfig::default()
        };
        let mut layout = mega_warehouse_spec(&cfg);
        for dock in &mut layout.docks {
            dock.throughput_pallets_per_hr = dock_rate_per_hour;
        }
        let world =
            Arc::new(compile_layout(&layout).map_err(|e| PyValueError::new_err(e.to_string()))?);
        let mut eng = SurrogateEngine::new(world, seed, 0.45, 400);
        eng.set_dock_queue_capacity(dock_queue_capacity);
        let metrics = eng.run_shift(
            hours * 3600.0,
            orders_per_hour,
            400,
            &HeuristicDispatcher,
            &AbcCongestionSlotter,
        );
        serde_json::to_string(&metrics).map_err(|e| PyValueError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn mlp_forward<'py>(
    py: Python<'py>,
    model_json: &str,
    inputs: &Bound<'py, PyArray2<f32>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let model = MlpModel::from_bytes(model_json.as_bytes())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (rows, cols) = (inputs.shape()[0], inputs.shape()[1]);
    if model.input_dim() != cols {
        return Err(PyValueError::new_err(format!(
            "model expects {} inputs, got {cols}",
            model.input_dim()
        )));
    }
    let out_dim = model.output_dim();
    let inputs = inputs.try_readonly().map_err(borrow_error)?;
    let inputs = inputs.as_array();
    let mut out = Array2::<f32>::zeros((rows, out_dim));
    let mut row = vec![0.0f32; cols];
    for (r, mut dst) in out.rows_mut().into_iter().enumerate() {
        row.iter_mut().zip(inputs.row(r)).for_each(|(d, s)| *d = *s);
        model
            .forward_stack::<256>(&row, dst.as_slice_mut().unwrap())
            .map_err(PyValueError::new_err)?;
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (model_json=None, episodes=128, seed=42, stage=0, aisle_width_m=4.2, shield=false))]
fn evaluate_pilot_json(
    py: Python<'_>,
    model_json: Option<&str>,
    episodes: u32,
    seed: u64,
    stage: u8,
    aisle_width_m: f32,
    shield: bool,
) -> PyResult<String> {
    if episodes == 0 {
        return Err(PyValueError::new_err("episodes must be positive"));
    }
    let stage = stage_from_id(stage)?;
    let model = model_json
        .map(|data| MlpModel::from_bytes(data.as_bytes()))
        .transpose()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if let Some(model) = &model {
        model
            .check_shape(MICRO_OBS_DIM, 2, 256)
            .map_err(PyValueError::new_err)?;
    }
    py.allow_threads(move || {
        let mut env = VecMicroEnv::new(1, seed, stage, aisle_width_m, shield)
            .map_err(PyValueError::new_err)?;
        let arena = &mut env.arenas[0];
        if arena.partner_goal().is_some() {
            arena.partner=model.clone().map(Arc::new);
        }
        let mut obs = arena.observe();
        let mut steps = 0u64;
        let mut successes = 0u32;
        let mut collisions = 0u32;
        let mut timeouts = 0u32;
        let mut total_reward = 0.0;
        let mut policy_steps = 0u64;
        for _ in 0..episodes {
            loop {
                let action = if let Some(action) =
                    model.as_ref().and_then(|m| arena.policy_action(m, &obs))
                {
                    policy_steps += 1;
                    action
                } else {
                    arena.expert_action()
                };
                let (next, reward, terminated, truncated) = arena.step_action(action);
                steps += 1;
                obs = next;
                total_reward += f64::from(reward);
                if terminated || truncated {
                    successes += u32::from(arena.last_success);
                    timeouts += u32::from(truncated);
                    collisions += u32::from(terminated && !arena.last_success);
                    break;
                }
            }
        }
        let count = f64::from(episodes);
        Ok(serde_json::json!({
            "episodes":episodes, "stage":stage as u8, "seed":seed, "shield":shield,
            "successes":successes, "collisions":collisions, "timeouts":timeouts,
            "mean_reward":total_reward/count, "mean_steps":steps as f64/count,
            "policy_steps":policy_steps, "partner_steps":if arena.partner.is_some(){policy_steps}else{0},
        })
        .to_string())
    })
}

#[pymodule]
fn ovo_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecMicroEnv>()?;
    m.add_class::<macro_env::PyVecMacroEnv>()?;
    m.add_function(wrap_pyfunction!(evaluate_pilot_json, m)?)?;
    m.add_function(wrap_pyfunction!(mlp_forward, m)?)?;
    m.add_function(wrap_pyfunction!(run_surrogate_shift_json, m)?)?;
    Ok(())
}
