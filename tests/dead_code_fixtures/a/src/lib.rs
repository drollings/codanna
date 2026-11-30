pub mod inner;
pub mod other;

pub use inner::reexported_api;

// Live: production-called private helper.
fn production_helper() {}

pub fn production_caller() {
    production_helper();
}

// Dead-private: never called anywhere.
fn dead_private_helper() {}

// Unused public API: never called anywhere (including dependents).
pub fn unused_public_api() {}

// Cross-crate API: called by dependent crate B directly.
pub fn shared_api() {}

// Test-only API: called only from tests (inline unit test + integration test).
pub fn test_only_api() {}

// Trait dispatch: only reachable via dynamic dispatch.
pub trait MyTrait {
    fn dispatched_only(&self);
}

pub struct Widget;

impl MyTrait for Widget {
    fn dispatched_only(&self) {}
}

// Exported macro: call sites are not tracked, never a candidate.
#[macro_export]
macro_rules! used_macro {
    () => {};
}

// Entry point control: never a candidate.
pub fn main() {
    production_caller();
}

#[cfg(test)]
mod tests {
    #[test]
    fn harness_check() {
        super::production_caller();
    }

    #[test]
    fn calls_test_only() {
        use super::test_only_api;
        test_only_api();
    }

    // Nested test module: membership is inherited, so the helper below
    // carries no attribute of its own yet must still read as test code.
    #[cfg(test)]
    mod nested {
        fn nested_helper() {
            super::super::production_caller();
        }

        #[test]
        fn nested_check() {
            nested_helper();
            super::calls_test_only();
        }
    }
}
