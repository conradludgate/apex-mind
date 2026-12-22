// SAFETY: gravity.c defines float apex_free_fall(uint8_t) with the host C ABI.
// On Linux these scalars match f32 and u8. Every tick count is valid. The C
// fixture owns a fresh world per call and destroys its collision resources
// before returning. No pointers, callbacks or exceptions cross this boundary.
unsafe extern "C" {
    safe fn apex_free_fall(ticks: u8) -> f32;
}

#[test]
fn gravity_over_one_reaction_interval() {
    for ticks in 0..=10 {
        let velocity = apex_free_fall(ticks);
        let expected = -9.81 * f32::from(ticks) * 0.010;
        assert!(
            (velocity - expected).abs() < 1e-6,
            "{ticks} ticks: expected {expected} m/s, got {velocity} m/s"
        );
    }
    assert_eq!(apex_free_fall(10).to_bits(), apex_free_fall(10).to_bits());
}
