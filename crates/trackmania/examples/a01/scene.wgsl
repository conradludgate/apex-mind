override pitch: f32 = 0.0;
override elevated: bool = false;
struct Pose {
    position: vec4f,
    rotation: vec4f,
}
@group(0) @binding(0) var<uniform> car: Pose;

fn rotate(p: vec3f) -> vec3f {
    let q = normalize(car.rotation);
    return p + 2.0 * cross(q.xyz, cross(q.xyz, p) + q.w * p);
}

struct Vertex {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) material: i32,
}

@vertex
fn vertex(@location(0) v: vec4f) -> Vertex {
    if v.w < 0.0 {
        return Vertex(vec4f(v.xy, 0.99999, 1.0), v.xyz, -1);
    }
    let forward = normalize(rotate(vec3f(0, 0, 1)) * vec3f(1, 0.55, 1));
    let right = normalize(cross(forward, vec3f(0, 1, 0)));
    let up = cross(right, forward);
    let eye = car.position.xyz - forward * select(6.3, 17.0, elevated) + up * select(2.65, 24.0, elevated);
    let dir = normalize(forward - up * select(0.19, 0.74 + pitch, elevated));
    let p = select(v.xyz, car.position.xyz + rotate(v.xyz), v.w >= 32.0);
    let delta = p - eye;
    let z = dot(delta, dir);
    let xy = vec2f(dot(delta, right), dot(delta, cross(right, dir)));
    // Vertical field of view 55 degrees, near plane 0.15 m, far plane 1 km.
    let clip = vec4f(xy * vec2f(1.08, 1.92), (z - 0.15) * 1.00015, z);
    return Vertex(clip, p, i32(v.w));
}

@fragment
fn fragment(v: Vertex) -> @location(0) vec4f {
    let horizon = vec3f(0.98, 0.89, 0.74);
    let delta = v.world - car.position.xyz;
    let dist = length(delta);
    let n = normalize(cross(dpdx(v.world), dpdy(v.world)));
    if v.material == -1 {
        return vec4f(mix(horizon, vec3f(0.28, 0.62, 0.86), smoothstep(0.26, 1.08, v.world.y)), 1);
    }
    var base = vec3f(0.43, 0.5, 0.56);
    switch v.material {
        case 2, 20: { base = vec3f(0.42, 0.67, 0.31); }
        case 4, 22: { base = vec3f(0.3, 0.4, 0.51); }
        case 9, 10: {
            let stripe = sin(v.world.x * 1.6) * sin(v.world.z * 1.6);
            let amber = vec3f(0.98, 0.68, 0.12);
            base = mix(amber, vec3f(0.95, 0.93, 0.84), step(0.0, stripe) * (1.0 - smoothstep(15., 48., dist)));
        }
        case 16: { base = vec3f(0.32, 0.35, 0.4); }
        case 32: { base = vec3f(0.085, 0.105, 0.15); }
        case 33: { base = vec3f(0.05, 0.85, 0.79); }
        case 34: { base = vec3f(0.16, 0.24, 0.33); }
        case 35: { return vec4f(1.0, 0.19, 0.06, 1.0); }
        default: {}
    }
    let light = 0.55 + 0.5 * abs(dot(n, normalize(vec3f(0.3, 0.9, 0.4))));
    // Fade ground contact shading as the wheels leave the surface.
    if v.material < 31 {
        let local = vec3f(dot(delta, rotate(vec3f(1,0,0))), dot(delta, rotate(vec3f(0,1,0))), dot(delta, rotate(vec3f(0,0,1))));
        let radius = length(local.xz / vec2f(1.5, 2.45));
        base *= 1.0 - 0.68 * (1.0 - smoothstep(0.6, 1.05, radius)) * (1.0 - smoothstep(0.35, 1.5, abs(local.y)));
        let cell = floor(v.world.xz * 12.0);
        let grain = fract(52.982 * fract(dot(cell, vec2f(0.06711, 0.00584))));
        base *= 1.0 + (grain - 0.5) * 0.09 * (1.0 - smoothstep(5., 22., dist));
    }
    let fog = 1.0 - exp(-0.0022 * dist);
    return vec4f(mix(base * light, horizon, fog), 1);
}
