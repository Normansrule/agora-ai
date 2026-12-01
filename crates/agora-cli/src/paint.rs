//! Color in the terminal, only when it is wanted: a terminal on the other end, no NO_COLOR, no --no-color.

#[derive(Clone, Copy)]
pub struct Paint {
    pub on: bool,
}

impl Paint {
    fn wrap(&self, code: &str, s: &str) -> String {
        if self.on {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    pub fn bold(&self, s: &str) -> String {
        self.wrap("1", s)
    }
    pub fn dim(&self, s: &str) -> String {
        self.wrap("2", s)
    }
    pub fn green(&self, s: &str) -> String {
        self.wrap("32", s)
    }
    pub fn red(&self, s: &str) -> String {
        self.wrap("31", s)
    }
    pub fn yellow(&self, s: &str) -> String {
        self.wrap("33", s)
    }
    pub fn cyan(&self, s: &str) -> String {
        self.wrap("36", s)
    }
    pub fn magenta(&self, s: &str) -> String {
        self.wrap("35", s)
    }
    /// A token, shaded by how sure the model was of it: plain when sure, yellow when torn, red when it was a long shot.
    pub fn sure(&self, s: &str, prob: f64) -> String {
        if prob >= 0.6 {
            s.to_string()
        } else if prob >= 0.25 {
            self.yellow(s)
        } else {
            self.red(s)
        }
    }
    /// A bar of `width` cells, `frac` of them full.
    pub fn bar(&self, frac: f64, width: usize) -> String {
        let n = (frac.clamp(0.0, 1.0) * width as f64).round() as usize;
        format!("{}{}", self.cyan(&"█".repeat(n)), self.dim(&"·".repeat(width - n)))
    }
}
