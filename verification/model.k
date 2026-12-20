import std;
import math;
import nn_conv from "..";

fn law(index: i64, expected: bool, actual: bool, post: bool) {
    print(index, " ", if expected { 1 } else { 0 }, " ", if actual { 1 } else { 0 }, " ", if post { 1 } else { 0 });
}

fn main() {
    var idx: i64 = 0;
    let x = [1.0, 2.0, 3.0, 4.0];
    for kl in 1..6 {
        var k: f64[>..] = [];
        for i in 0..kl { k.push(1.0); }
        for st in 0..3 {
            let res = nn_conv::convolve(x[..], k[..], st, 0.0);
            let expected = kl <= 4 && st >= 1;
            let post = if expected {
                res.rc == 0 && res.out_len == (4 - kl) / st + 1 && abs(res.data[0] - ((kl * (kl + 1)) * 0.5)) < 1.0e-12
            } else {
                res.rc == 1
            };
            law(idx, expected, res.ok, post);
            idx += 1;
        }
    }
}
