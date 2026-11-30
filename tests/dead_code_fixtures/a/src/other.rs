// Same-name decoy in a different module: must never rescue the
// crate-root `shared_api` and must itself stay dead.
pub fn shared_api() {}
