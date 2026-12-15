use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2};
use ovo_schema::compiler::compile_layout;
use ovo_schema::generator::{MegaWarehouseConfig, mega_warehouse_spec};
use ovo_sim::micro_env::{CurriculumStage, VecMicroEnv};
use ovo_sim::nn::MICRO_OBS_DIM;
use ovo_sim::surrogate::SurrogateEngine;
use ovo_sim::wms::{AbcCongestionSlotter, HeuristicDispatcher};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass]
struct PyVecMicroEnv {
    inner: VecMicroEnv,
}

#[pymethods]
impl PyVecMicroEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, stage=0, aisle_width_m=4.2, shield=false))]
    fn new(num_envs: usize, seed: u64, stage: u8, aisle_width_m: f32, shield: bool) -> Self {
        let st = match stage {
            0 => CurriculumStage::StraightInsertion,
            1 => CurriculumStage::AngledAlignment,
            2 => CurriculumStage::RightAngleStacking,
            _ => CurriculumStage::TightAisleRandom,
        };
        Self {
            inner: VecMicroEnv::new(num_envs, seed, st, aisle_width_m, shield),
        }
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        MICRO_OBS_DIM
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    fn set_stage(&mut self, stage: u8) {
        let st = match stage {
            0 => CurriculumStage::StraightInsertion,
            1 => CurriculumStage::AngledAlignment,
            2 => CurriculumStage::RightAngleStacking,
            _ => CurriculumStage::TightAisleRandom,
        };
        self.inner.set_stage(st);
    }

    fn reset_into<'py>(
        &mut self,
        py: Python<'py>,
        mut obs_out: PyReadwriteArray2<'py, f32>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        let shape = obs_out.shape();
        if shape != [n, MICRO_OBS_DIM] {
            return Err(PyValueError::new_err("invalid obs_out shape"));
        }
        let slice = obs_out.as_slice_mut()?;
        py.allow_threads(|| {
            self.inner.reset_all(slice);
        });
        Ok(())
    }

    fn step_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
        mut obs_out: PyReadwriteArray2<'py, f32>,
        mut rewards_out: PyReadwriteArray1<'py, f32>,
        mut terminated_out: PyReadwriteArray1<'py, u8>,
        mut truncated_out: PyReadwriteArray1<'py, u8>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        if actions.shape() != [n, 2] || obs_out.shape() != [n, MICRO_OBS_DIM] {
            return Err(PyValueError::new_err("invalid action or obs shape"));
        }
        let act = actions.as_slice()?;
        let obs = obs_out.as_slice_mut()?;
        let rew = rewards_out.as_slice_mut()?;
        let term = terminated_out.as_slice_mut()?;
        let trunc = truncated_out.as_slice_mut()?;
        py.allow_threads(|| {
            self.inner.step_batch(act, obs, rew, term, trunc);
        });
        Ok(())
    }

    fn record_bc<'py>(
        &mut self,
        py: Python<'py>,
        steps_per_env: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>)> {
        let data = py.allow_threads(|| self.inner.record_bc_dataset(steps_per_env));
        let total = data.len();
        let mut obs = Vec::with_capacity(total * MICRO_OBS_DIM);
        let mut acts = Vec::with_capacity(total * 2);
        let mut rews = Vec::with_capacity(total);
        for t in data {
            obs.extend_from_slice(&t.obs);
            acts.extend_from_slice(&t.action);
            rews.push(t.reward);
        }
        let obs_arr = PyArray2::from_vec2(
            py,
            &obs.chunks(MICRO_OBS_DIM).map(|c| c.to_vec()).collect::<Vec<_>>(),
        )?;
        let act_arr = PyArray2::from_vec2(
            py,
            &acts.chunks(2).map(|c| c.to_vec()).collect::<Vec<_>>(),
        )?;
        let rew_arr = PyArray1::from_vec(py, rews);
        Ok((obs_arr, act_arr, rew_arr))
    }
}

#[pyfunction]
#[pyo3(signature = (hours=8.0, forklift_count=120, orders_per_hour=1800.0, seed=42))]
fn run_surrogate_shift_json(
    py: Python<'_>,
    hours: f64,
    forklift_count: u32,
    orders_per_hour: f64,
    seed: u64,
) -> PyResult<String> {
    let json = py.allow_threads(|| {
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
        let world = Arc::new(compile_layout(&mega_warehouse_spec(&cfg)).unwrap());
        let mut eng = SurrogateEngine::new(world, seed, 0.45, 400);
        let metrics = eng.run_shift(
            hours * 3600.0,
            orders_per_hour,
            400,
            &HeuristicDispatcher,
            &AbcCongestionSlotter,
        );
        serde_json::to_string(&metrics).unwrap_or_default()
    });
    Ok(json)
}

#[pymodule]
fn ovo_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecMicroEnv>()?;
    m.add_function(wrap_pyfunction!(run_surrogate_shift_json, m)?)?;
    Ok(())
}
