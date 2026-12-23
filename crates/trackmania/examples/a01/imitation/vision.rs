//! A learned pointwise RGB encoder compiled to a five-bit-per-channel lookup table.
use super::WIDTH;

pub fn blend(base: &[u8; 800], learned: &[u8; 800], percent: u8) -> [u8; 800] {
    let p = u16::from(percent);
    std::array::from_fn(|i| {
        ((u16::from(base[i]) * (100 - p) + u16::from(learned[i]) * p + 50) / 100) as u8
    })
}

fn index(p: &[u8]) -> usize {
    ((p[0] as usize >> 3) << 10) | ((p[1] as usize >> 3) << 5) | (p[2] as usize >> 3)
}

pub fn encode(table: &[u8], pixels: &[u8]) -> [u8; 800] {
    let mut sums = [0u16; 800];
    for (i, p) in pixels
        .as_chunks::<4>()
        .0
        .iter()
        .take(WIDTH as usize * 160)
        .enumerate()
    {
        sums[i / WIDTH as usize / 8 * 40 + i % WIDTH as usize / 8] += table[index(p)] as u16;
    }
    sums.map(|x| ((x + 32) / 64) as u8)
}

// Sample a central strip ahead of the vehicle and equal-size strips at the edges.
pub fn sample(pixels: &[u8], samples: &mut Vec<u16>) {
    for y in (90..130).step_by(2) {
        for x in (0..32).step_by(2) {
            for col in [144 + x, if x < 16 { x } else { 288 + x }] {
                let i = (y * WIDTH as usize + col) * 4;
                samples.push(index(&pixels[i..]) as u16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visual_transition_preserves_scale() {
        let base = [0; 800];
        let learned = [63; 800];
        assert_eq!(blend(&base, &learned, 0), base);
        assert_eq!(blend(&base, &learned, 25), [16; 800]);
        assert_eq!(blend(&base, &learned, 100), learned);
    }

    #[test]
    fn sampling_and_encoding_share_rgb_bins() {
        let mut pixels = vec![0; 320 * 180 * 4];
        for row in pixels.as_chunks_mut::<1280>().0 {
            for p in row[144 * 4..176 * 4].as_chunks_mut::<4>().0 {
                p.copy_from_slice(&[255, 8, 17, 0]);
            }
        }
        let key = 31 * 1024 + 32 + 2;
        let mut table = vec![0; 32768];
        table[key] = 49;
        let mut samples = vec![];
        sample(&pixels, &mut samples);
        assert_eq!(samples.len(), 640);
        assert!(
            samples
                .as_chunks::<2>()
                .0
                .iter()
                .all(|pair| *pair == [key as u16, 0])
        );
        let mask = encode(&table, &pixels);
        assert_eq!(&mask[17..23], &[0, 49, 49, 49, 49, 0]);
    }
}
