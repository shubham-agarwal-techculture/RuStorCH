//! Phase 0 umbrella integration smoke test.

#[test]
fn umbrella_integration_target_runs() {
    assert_eq!(rustorch::status(), rustorch::core::Status::Unstable);
}
