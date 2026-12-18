//! Raon-OrgXSD L2 team protocol primitives.
//!
//! This crate contains the executable reference protocol. Network transport,
//! persistent storage, and hardware key custody are host concerns; the protocol
//! types are deterministic and testable without them.

pub mod coordinator;
pub mod privacy_pass;
pub mod rfa;
pub mod secagg;
pub mod shamir;

pub use coordinator::{CoordinatorConfig, TeamCoordinator};
pub use privacy_pass::{AnonymousToken, BlindedRequest, Issuer};
pub use rfa::{geometric_median, RfaConfig};
pub use secagg::{secure_sum, SecAggConfig, SecAggResult};
pub use shamir::{Share, SECRET_BYTES};