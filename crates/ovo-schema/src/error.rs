use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchemaError {
    #[error(
        "building polygon must contain at least 3 non-collinear non-self-intersecting vertices"
    )]
    InvalidBuildingPolygon,
    #[error("polygon '{0}' is invalid or self-intersecting")]
    InvalidPolygon(String),
    #[error("invalid dimension for '{0}': {1}")]
    InvalidDimension(&'static str, f32),
    #[error("non-finite numeric value for '{0}'")]
    NonFiniteValue(&'static str),
    #[error("duplicate identifier: {0}")]
    DuplicateId(String),
    #[error("unknown reference '{kind}': {id}")]
    UnknownReference { kind: &'static str, id: String },
    #[error("vehicle '{0}' needs perpendicular model axes")]
    InvalidAssetAxes(String),
    #[error("empty vehicle catalog")]
    EmptyVehicleCatalog,
    #[error("empty pallet catalog")]
    EmptyPalletCatalog,
    #[error("insufficient collision-free spawn capacity for {requested} forklifts")]
    InsufficientSpawnCapacity { requested: usize },
    #[error("sdf grid dimensions ({width}x{height}) exceed limit")]
    SdfGridTooLarge { width: usize, height: usize },
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("yaml error: {0}")]
    Yaml(#[from] serde_yaml::Error),
}
