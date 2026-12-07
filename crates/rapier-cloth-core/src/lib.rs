#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

#[cfg(any(
    all(feature = "f32", feature = "f64"),
    not(any(feature = "f32", feature = "f64"))
))]
compile_error!("rapier-cloth: select exactly one precision feature: f32 or f64");

#[cfg(feature = "nedo")]
pub mod nedo;
#[cfg(feature = "nedo")]
pub use nedo::{NedoModel, NedoSettings};
pub mod math;
pub use math::{Real, Vec3};
pub mod constraints;
pub mod error;
pub mod material;
pub mod mesh;
pub use error::ClothError;
pub use material::ClothMaterial;
pub use mesh::{ClothMesh, GridBuilder};
pub mod garment;
pub use garment::{Garment, GarmentLayers, TShirtPattern};
pub mod cloth;
pub mod collision;
pub use collision::{ClothContactSettings, CollisionBudgetKind, CollisionLimits, CollisionWork};
pub mod contact;
pub mod diagnostics;
#[cfg(feature = "implicit")]
pub mod implicit;
pub mod solver;
#[cfg(feature = "implicit")]
pub use implicit::{
    ImplicitCapPolicy, ImplicitExecution, ImplicitOutcome, ImplicitSettings, ImplicitTermination,
    ShellMaterial,
};
pub mod surface;
pub use cloth::{Cloth, ClothHandle, ClothSet};
pub use constraints::target::SurfaceTarget;
pub use contact::{
    Contact, ContactKey, ContactMotion, ContactSource, ContactStage, NoContacts, SurfaceContact,
    SurfaceContactKey, SurfaceFeature,
};
pub use diagnostics::StepReport;
pub use solver::{Solver, SolverSettings, Target};
pub use surface::{SurfaceHit, SurfacePoint, SurfaceQueryLimits, SurfaceRay, SurfaceView};
