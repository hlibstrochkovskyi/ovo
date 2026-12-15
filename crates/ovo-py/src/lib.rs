use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods, ndarray::Array2,
};
use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_sim::micro_env::{CurriculumStage, VecMicroEnv};
use ovo_sim::nn::MICRO_OBS_DIM;
use ovo_sim::surrogate::SurrogateEngine;
use ovo_sim::wms::{AbcCongestionSlotter, HeuristicDispatcher};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

fn stage_from_id(stage: u8) -> PyResult<CurriculumStage> {
    match stage {
        0 => Ok(CurriculumStage::StraightInsertion),
        1 => Ok(CurriculumStage::AngledAlignment),
        2 => Ok(CurriculumStage::RightAngleStacking),
        3 => Ok(CurriculumStage::TightAisleRandom),
        _ => Err(PyValueError::new_err("stage must be between 0 and 3")),
    }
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

#[pymodule]
fn ovo_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecMicroEnv>()?;
    m.add_function(wrap_pyfunction!(run_surrogate_shift_json, m)?)?;
    Ok(())
}
