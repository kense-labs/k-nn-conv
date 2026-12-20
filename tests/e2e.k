import std;
import math;
import nn_conv from "..";

fn main() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let k = [1.0, -1.0];
    let r = nn_conv::convolve(x[..], k[..], 1, 0.5);
    assert(r.ok && r.out_len == 3 && abs(r.data[0] + 0.5) < 1.0e-12 && abs(r.data[2] + 0.5) < 1.0e-12);

    let big_k = [1.0, 1.0, 1.0, 1.0, 1.0];
    let bad = nn_conv::convolve(x[..], big_k[..], 1, 0.0);
    assert(!bad.ok && bad.rc == 1);
    assert(nn_conv::conv_diagnostic(bad.rc) == "invalid input length, kernel size (1..n), or stride");
    print("E2E OK");
}
