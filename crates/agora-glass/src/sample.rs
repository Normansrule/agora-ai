//! Choosing the next token, and reporting the candidates so the app can draw them.

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Candidate {
    pub id: u32,
    pub logit: f32,
    pub prob: f32,
}

/// The first index of the largest logit (NumPy's argmax picks the first on a tie too).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// The k largest logits, largest first; equal logits keep the lower id first.
pub fn top_logits(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.into_iter().take(k).map(|i| (i, logits[i as usize])).collect()
}

/// Probabilities at a temperature (0 means greedy: all the weight on the argmax).
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    if temperature <= 0.0 {
        let mut p = vec![0.0; logits.len()];
        if !p.is_empty() {
            p[argmax(logits) as usize] = 1.0;
        }
        return p;
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = logits.iter().map(|&l| (((l - mx) / temperature) as f64).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|&v| (v / s) as f32).collect()
}

/// The same small generator Agora uses for its shuffle (mulberry32), so a seeded run can be replayed exactly.
#[derive(Debug, Clone)]
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng(seed)
    }
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

#[derive(Debug, Clone)]
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng: Rng,
}

impl Sampler {
    pub fn greedy() -> Self {
        Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, rng: Rng::new(0) }
    }
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u32) -> Self {
        Sampler { temperature, top_k: top_k.max(1), top_p: top_p.clamp(0.0, 1.0), rng: Rng::new(seed) }
    }

    /// Picks a token and returns it with the candidates it was drawn from (after top-k and top-p), most likely first.
    pub fn pick(&mut self, logits: &[f32]) -> (u32, Vec<Candidate>) {
        let probs = softmax(logits, self.temperature);
        let k = if self.temperature <= 0.0 { 1 } else { self.top_k.min(logits.len()) };
        let mut cands: Vec<Candidate> = top_logits(logits, k).into_iter().map(|(id, logit)| Candidate { id, logit, prob: probs[id as usize] }).collect();
        let mut kept = 0f32;
        let mut n = 0;
        for c in &cands {
            n += 1;
            kept += c.prob;
            if kept >= self.top_p {
                break;
            }
        }
        cands.truncate(n.max(1));
        let total: f32 = cands.iter().map(|c| c.prob).sum();
        if self.temperature <= 0.0 || total <= 0.0 {
            return (cands[0].id, cands);
        }
        let mut r = self.rng.next_f64() as f32 * total;
        for c in &cands {
            if r < c.prob {
                return (c.id, cands.clone());
            }
            r -= c.prob;
        }
        (cands[cands.len() - 1].id, cands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(top_logits(&[1.0, 3.0, 3.0, 2.0], 3), vec![(1, 3.0), (2, 3.0), (3, 2.0)]);
    }

    #[test]
    fn rng_matches_the_published_mulberry32() {
        // First three draws for seed 1, from reference/mulberry32.mjs.
        let mut r = Rng::new(1);
        let got: Vec<f64> = (0..3).map(|_| r.next_f64()).collect();
        let want = [0.6270739405881613, 0.002735721180215478, 0.5274470399599522];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-15, "{g} vs {w}");
        }
    }

    #[test]
    fn greedy_sampler_is_argmax() {
        let mut s = Sampler::greedy();
        assert_eq!(s.pick(&[0.1, 0.9, 0.3]).0, 1);
    }
}
