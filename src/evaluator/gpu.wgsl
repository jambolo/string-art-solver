// Must match `Segment` in raster.rs and `Flip` in evaluator/mod.rs.

struct Params {
    width: u32,
    height: u32,
    alpha: f32,
}

struct Segment {
    span: u32,
    start: i32,
    slope: i32,
}

struct Raster {
    first: u32,
    steps: u32,
    major_stride: u32,
    minor_stride: u32,
    minor_max: i32,
}

// The near pixel, the far pixel, and the coverage of the far pixel. The near pixel has the rest.
struct Step {
    near: u32,
    far: u32,
    coverage: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> segments: array<Segment>;
@group(0) @binding(2) var<storage, read_write> residual: array<f32>;
@group(0) @binding(3) var<storage, read> flips: array<u32>;
@group(0) @binding(4) var<storage, read_write> deltas: array<f32>;

fn raster(segment: Segment) -> Raster {
    let first = (segment.span >> 16u) & 0x7fffu;
    let steps = segment.span & 0xffffu;
    if (segment.span >> 31u) != 0u {
        return Raster(first, steps, params.width, 1u, i32(params.width - 1u) << 16u);
    }
    return Raster(first, steps, 1u, params.width, i32(params.height - 1u) << 16u);
}

fn step_at(segment: Segment, r: Raster, i: u32) -> Step {
    let minor = clamp(segment.start + i32(i) * segment.slope, 0, r.minor_max);
    let near = (r.first + i) * r.major_stride + u32(minor >> 16u) * r.minor_stride;
    let fraction = minor & 0xffff;
    // When the coverage is 0, the far pixel might not exist.
    let far = select(near, near + r.minor_stride, fraction != 0);
    return Step(near, far, f32(fraction) / 65536.0);
}

fn sign_of(flip: u32) -> f32 {
    return select(1.0, -1.0, (flip >> 31u) != 0u);
}

@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
    let flip = flips[id.x];
    let segment = segments[flip & 0x7fffffffu];
    let r = raster(segment);
    var dot = 0.0;
    var norm = 0.0;
    for (var i = 0u; i < r.steps; i++) {
        let s = step_at(segment, r, i);
        let rest = 1.0 - s.coverage;
        dot += rest * residual[s.near] + s.coverage * residual[s.far];
        norm += rest * rest + s.coverage * s.coverage;
    }
    deltas[id.x] = params.alpha * (2.0 * sign_of(flip) * dot + params.alpha * norm);
}

// Applies flips[0]. Each step touches different pixels, so the steps are independent.
@compute @workgroup_size(64)
fn apply_flip(@builtin(global_invocation_id) id: vec3<u32>) {
    let flip = flips[0];
    let segment = segments[flip & 0x7fffffffu];
    let r = raster(segment);
    if id.x >= r.steps {
        return;
    }
    let s = step_at(segment, r, id.x);
    let change = sign_of(flip) * params.alpha;
    residual[s.near] += change * (1.0 - s.coverage);
    if s.far != s.near {
        residual[s.far] += change * s.coverage;
    }
}
