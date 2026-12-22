use serde::Deserialize;

#[derive(Deserialize)]
pub struct Track {
    positions: Vec<f32>,
    indices: Vec<usize>,
    groups: Vec<[usize; 3]>,
}

type Vertex = [f32; 4];

impl Track {
    pub fn vertices(&self) -> Result<Vec<Vertex>, &'static str> {
        // One clip-space triangle fills the sky behind world-space geometry.
        let mut out = vec![[-1., -1., 0., -1.], [3., -1., 0., -1.], [-1., 3., 0., -1.]];
        out.reserve(self.indices.len());
        for &[start, count, material] in &self.groups {
            if start != out.len() - 3
                || count % 3 != 0
                || count > self.indices.len() - start
                || material >= 31
            {
                return Err("invalid TMNF-C material group");
            }
            for &i in &self.indices[start..start + count] {
                if i >= self.positions.len() / 3 {
                    return Err("invalid mesh index");
                }
                let p = &self.positions[3 * i..];
                out.push([p[0], p[1], p[2], material as f32]);
            }
        }
        if out.len() != self.indices.len() + 3 || self.indices.is_empty() {
            return Err("incomplete track");
        }
        car(&mut out);
        Ok(out)
    }
}

// Local car geometry uses material IDs 32 and up. The shader applies the replay pose.
fn car(out: &mut Vec<Vertex>) {
    let mut block = |[x, y, z]: [f32; 3], [w, h, d]: [f32; 3], material: f32| {
        for i in [
            0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6,
            4, 1, 5, 7, 1, 7, 3,
        ] {
            let sign = |bit| if i & bit == 0 { -0.5 } else { 0.5 };
            out.push([x + w * sign(1), y + h * sign(2), z + d * sign(4), material]);
        }
    };
    block([0., 0.11, 0.], [1.36, 0.3, 3.4], 32.);
    block([0., 0.34, 0.], [0.76, 0.38, 2.9], 33.);
    block([0., 0.57, 0.24], [0.54, 0.35, 1.24], 34.);
    block([0., 0.46, -1.55], [0.32, 0.66, 0.18], 32.);
    block([0., 0.83, -1.62], [1.98, 0.1, 0.45], 33.);
    block([0., 0.82, -1.86], [1.78, 0.07, 0.05], 32.);
    block([0., 0.24, -1.74], [0.32, 0.13, 0.08], 35.);
    for side in [-1., 1.] {
        block([side * 0.97, 0.83, -1.62], [0.06, 0.36, 0.55], 33.);
        block([side * 0.56, 0.26, -0.2], [0.33, 0.23, 1.6], 33.);
    }
    for side in [-1., 1.] {
        for z in [-1.2, 1.78] {
            let ring = |i: f32, edge: f32| {
                let angle = i * std::f32::consts::TAU / 20.;
                [
                    side * 0.87 + edge,
                    0.155 + 0.36 * angle.cos(),
                    z + 0.36 * angle.sin(),
                    32.,
                ]
            };
            for i in 0..20 {
                let i = i as f32;
                let a = ring(i, -0.21);
                let b = ring(i, 0.21);
                let c = ring(i + 1., 0.21);
                let d = ring(i + 1., -0.21);
                out.extend([a, b, c, a, c, d]);
                for edge in [-0.21, 0.21] {
                    out.extend([
                        ring(i, edge),
                        ring(i + 1., edge),
                        [side * 0.87 + edge, 0.155, z, 32.],
                    ]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_groups_cover_complete_triangles() {
        let mut track = Track {
            positions: vec![0., 0., 0., 1., 0., 0., 0., 1., 0.],
            indices: vec![0, 2, 1],
            groups: vec![[0, 3, 16]],
        };
        let vertices = track.vertices().unwrap();
        assert_eq!(vertices[4], [0., 1., 0., 16.]);
        track.groups[0][1] = 2;
        assert!(track.vertices().is_err());
        track.groups[0] = [0, 3, 16];
        track.indices[1] = 3;
        assert!(track.vertices().is_err());
    }
}
