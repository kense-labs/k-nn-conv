namespace nn_conv_core;

import std;

inline fn conv_dot(x: const f64[32]&, w: const f64[:], start: i64, k: i64) -> f64 {
    let lim = if k < w.len { k } else { w.len };
    var s = 0.0;
    for j in 0..lim { s += x[(start + j) & 31] * w[j]; }
    return s;
}
