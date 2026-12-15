use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchemaError {
    #[error("building polygon must contain at least 3 non-collinear vertices")]
    InvalidBuildingPolygon,
    #[error("polygon '{0}' must contain at least 3 vertices")]
    InvalidPolygon(String),
    #[error("invalid dimension for '{0}': {1}")]
    InvalidDimension(&'static str, f32),
    #[error("duplicate identifier: {0}")]
    DuplicateId(String),
    #[error("unknown reference '{kind}': {id}")]
    UnknownReference { kind: &'static str, id: String },
    #[error("empty vehicle catalog")]
    EmptyVehicleCatalog,
    #[error("empty pallet catalog")]
    EmptyPalletCatalog,
    #[error("sdf grid dimensions ({width}x{height}) exceed limit")]
    SdfGridTooLarge { width: usize, height: usize },
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("yaml error: {0}")]
    Yaml(#[from] serde_yaml::Error),
}
