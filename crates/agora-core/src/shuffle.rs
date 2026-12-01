//! The seeded shuffle that hides who wrote which answer.
//!
//! mulberry32 (Tommy Ettinger's 32-bit generator), then Fisher-Yates from the end. The seed is shown to the
//! reader after the vote, so anyone can repeat the shuffle and see that it was not chosen.

/// mulberry32: a small 32-bit generator. Each call returns a number in [0, 1).
#[derive(Clone, Debug)]
pub struct Mulberry32 {
    a: u32,
}

impl Mulberry32 {
    pub fn new(seed: u32) -> Self {
        Self { a: seed }
    }

    pub fn next_f64(&mut self) -> f64 {
        self.a = self.a.wrapping_add(0x6D2B_79F5);
        let mut t = self.a;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

/// A permutation of `0..n`: Fisher-Yates from the last place down, drawing from mulberry32 seeded with `seed`.
pub fn permute(n: usize, seed: u32) -> Vec<usize> {
    let mut r = Mulberry32::new(seed);
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (r.next_f64() * (i as f64 + 1.0)).floor() as usize;
        p.swap(i, j);
    }
    p
}
