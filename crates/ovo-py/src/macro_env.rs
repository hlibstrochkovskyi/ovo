use super::*;
use ovo_schema::world::CompiledWorld;
use ovo_sim::nn::{NeuralDispatcher, NeuralSlotter};
use ovo_sim::traits::{Dispatcher, Slotter};
use rayon::prelude::*;

#[pyclass]
pub struct PyVecMacroEnv {
    world: Arc<CompiledWorld>,
    seconds: f64,
    rate: f64,
    fill: f32,
    skus: u32,
}

fn scorer(
    json: Option<String>,
    check: fn(&MlpModel) -> Result<(), &'static str>,
) -> PyResult<Option<MlpModel>> {
    json.map(|s| {
        let model =
            MlpModel::from_bytes(s.as_bytes()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        check(&model).map_err(PyValueError::new_err)?;
        Ok(model)
    })
    .transpose()
}

#[pymethods]
impl PyVecMacroEnv {
    #[new]
    #[pyo3(signature=(hours=0.5, forklift_count=20, orders_per_hour=720., fill=0.45, skus=200, layout_json=None))]
    fn new(
        hours: f64,
        forklift_count: u32,
        orders_per_hour: f64,
        fill: f32,
        skus: u32,
        layout_json: Option<String>,
    ) -> PyResult<Self> {
        if !(0.0..=72.).contains(&hours)
            || hours == 0.
            || !(0.0..=50000.).contains(&orders_per_hour)
            || !(0.0..=0.95).contains(&fill)
            || skus == 0
            || !(1..=512).contains(&forklift_count)
        {
            return Err(PyValueError::new_err("invalid macro shift parameters"));
        }
        let layout = match layout_json {
            Some(data) => ovo_schema::spec::LayoutSpec::from_json(&data)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => mega_warehouse_spec(&MegaWarehouseConfig {
                forklift_count,
                ..MegaWarehouseConfig::hub()
            }),
        };
        let world = compile_layout(&layout).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if !world.validation.is_valid()
            || world.fleet_spawns.is_empty()
            || world.docks.is_empty()
            || world.pallets.is_empty()
            || world.slots.rack_slot_ids.is_empty()
        {
            return Err(PyValueError::new_err(
                "macro training requires a validated warehouse, docks, racks and fleet",
            ));
        }
        Ok(Self {
            world: Arc::new(world),
            seconds: hours * 3600.,
            rate: orders_per_hour,
            fill,
            skus,
        })
    }

    fn evaluate_json(
        &self,
        py: Python<'_>,
        seeds: Vec<u64>,
        policies: Vec<(Option<String>, Option<String>)>,
    ) -> PyResult<String> {
        let n = seeds.len();
        if n == 0 || policies.is_empty() || n.saturating_mul(policies.len()) > 4096 {
            return Err(PyValueError::new_err(
                "expected 1–4096 policy and seed pairs",
            ));
        }
        let pairs = policies
            .into_iter()
            .map(|(d, s)| {
                let dispatcher: Box<dyn Dispatcher> =
                    match scorer(d, MlpModel::check_dispatcher_shape)? {
                        Some(scorer) => Box::new(NeuralDispatcher { scorer }),
                        None => Box::new(HeuristicDispatcher),
                    };
                let slotter: Box<dyn Slotter> = match scorer(s, MlpModel::check_slotter_shape)? {
                    Some(scorer) => Box::new(NeuralSlotter { scorer }),
                    None => Box::new(AbcCongestionSlotter),
                };
                Ok((dispatcher, slotter))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.allow_threads(|| {
            let results: Vec<_> = (0..n * pairs.len())
                .into_par_iter()
                .map(|i| {
                    let (d, s) = &pairs[i / n];
                    let mut eng = SurrogateEngine::new(
                        self.world.clone(),
                        seeds[i % n],
                        self.fill,
                        self.skus,
                    );
                    eng.run_shift(self.seconds, self.rate, self.skus, d.as_ref(), s.as_ref())
                })
                .collect();
            serde_json::to_string(&results.chunks(n).collect::<Vec<_>>())
                .map_err(|e| PyValueError::new_err(e.to_string()))
        })
    }
}
