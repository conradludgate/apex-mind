use std::fs;

#[repr(C)]
struct Lap {
    splits: [u32; 3],
}

// SAFETY: a01.c defines this C symbol with a const uint8_t pointer, size_t
// count and a struct containing three uint32_t values on x86-64 Linux.
unsafe extern "C" {
    fn apex_drive(buttons: *const u8, count: usize) -> Lap;
}

fn drive(buttons: &[u8]) -> [u32; 3] {
    // SAFETY: The single-threaded fixture uses trusted local A01 snapshots.
    // The slice stays live and immutable for the synchronous call. apex_drive
    // reads only indices below count, retains no pointer, and frees its own
    // world before its route and track. It returns all splits initialized
    // by value, with no callbacks or unwinding through the C ABI.
    unsafe { apex_drive(buttons.as_ptr(), buttons.len()).splits }
}

fn triple(line: &str) -> [u32; 3] {
    line.split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

#[test]
fn campaign_ghosts() {
    for index in 0..4 {
        let data = fs::read_to_string(format!("local/a01/ghost-{index}.txt")).unwrap();
        let mut lines = data.lines();
        let expected = triple(lines.next().unwrap());
        assert!(0 < expected[0] && expected[0] < expected[1] && expected[1] < expected[2]);
        // Give every ghost the same 40 seconds, independent of its recorded time.
        let mut buttons = [0u8; 4000];
        for line in lines {
            let [ms, key, down] = triple(line);
            assert!(ms > 0 && matches!(key, 1 | 2 | 4 | 8) && down <= 1);
            // Each tick consumes events in (start, end], including the right endpoint.
            let tick = (ms - 1) as usize / 10;
            for state in &mut buttons[tick..] {
                if down == 1 {
                    *state |= key as u8;
                } else {
                    *state &= !(key as u8);
                }
            }
        }
        let actual = drive(&buttons);
        println!("ghost {index}: {actual:?} ms, expected {expected:?}");
        assert_eq!(actual, expected, "ghost {index}");
        assert_eq!(drive(&buttons), actual, "repeat of ghost {index}");
    }
    // A stationary car cannot reach any of the three triggers.
    assert_eq!(drive(&[0; 300]), [0; 3]);
}
