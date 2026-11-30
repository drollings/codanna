use fixture_a::reexported_api;
use fixture_a::shared_api;

pub fn use_shared() {
    shared_api();
    reexported_api();
}

// Same-name collision with the upstream crate: B's own `shared_api` must
// never confuse the exact-identity join, which reads only B's `use` lines
// and never opens B's index.
fn shared_api() {}
