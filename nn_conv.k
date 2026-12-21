namespace nn_conv;

import std;
import .internal.nn_conv_core;

struct Conv1DOut {
    ok:      bool    = false,
    rc:      i64     = 0,
    out_len: i64     = 0,
    data:    f64[32] = [0.0; 32],
}

inline fn conv_diagnostic(rc: i64) -> const u8[:] {
    if rc == 0 { return "ok"; }
    return "invalid input length, kernel size (1..n), or stride";
}

inline fn convolve(x: const f64[:], kernel: const f64[:], stride: i64, bias: f64) -> Conv1DOut {
    let n = x.len;
    let k = kernel.len;
    if n < 1 || k < 1 || k > n || stride < 1 || n > 32 {
        return Conv1DOut { ok: false, rc: 1, .. };
    }
    var lx: f64[32] = [0.0; 32];
    for i in 0..n { lx[i & 31] = x[i]; }
    let out_len = (n - k) / stride + 1;
    var out = Conv1DOut { ok: true, rc: 0, out_len: out_len, .. };
    for i in 0..out_len {
        out.data[i & 31] = nn_conv_core::conv_dot(lx, kernel, i * stride, k) + bias;
    }
    return out;
}
