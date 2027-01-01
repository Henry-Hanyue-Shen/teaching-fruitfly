//! Audited local plasticity expressions and box-constrained search primitives.

use crate::nprng::NpRng;
use rayon::prelude::*;
use std::fmt;

pub const WMAX: f32 = 200.0;
pub const MAX_EXPR_LEN: usize = 400;
pub const MAX_CONSTANT_EXPONENT: f32 = 128.0;
pub const BASIS: [&str; 8] = [
    "pre*da",
    "pre*us",
    "pre*post*da",
    "pre*post*us",
    "pre*post",
    "pre",
    "pre*da*w/(w0+1)",
    "pre*(us-post)",
];
pub const DIM: usize = BASIS.len() + 2;
pub const LO: [f64; DIM] = [-1., -1., -1., -1., -1., -1., -1., -1., -2., -6.];
pub const HI: [f64; DIM] = [1., 1., 1., 1., 1., 1., 1., 1., 3., -1.];
pub const HANDWRITTEN_EXPR: &str = "pre*da";
pub const HANDWRITTEN_ETA: f64 = 1.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalityError(pub String);

impl fmt::Display for LocalityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for LocalityError {}

type RuleResult<T> = Result<T, LocalityError>;

#[derive(Debug, Clone, Copy)]
enum Unary {
    Neg,
    Relu,
    Tanh,
    Sign,
    Abs,
    Exp,
    Sqrt,
    Sigmoid,
}

impl Unary {
    #[inline]
    fn eval(self, x: f32) -> f32 {
        match self {
            Self::Neg => -x,
            Self::Relu => {
                if x < 0.0 {
                    0.0
                } else {
                    x
                }
            }
            Self::Tanh => x.tanh(),
            Self::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Self::Abs => x.abs(),
            Self::Exp => (if x > 20.0 { 20.0 } else { x }).exp(),
            Self::Sqrt => (if x < 0.0 { 0.0 } else { x }).sqrt(),
            Self::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Minimum,
    Maximum,
}

impl Binary {
    #[inline]
    fn eval(self, x: f32, y: f32) -> f32 {
        match self {
            Self::Add => x + y,
            Self::Sub => x - y,
            Self::Mul => x * y,
            Self::Div => x / y,
            Self::Pow => x.powf(y),
            Self::Minimum => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    x.min(y)
                }
            }
            Self::Maximum => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    x.max(y)
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum Expr {
    Constant(f32),
    Variable(usize),
    Unary(Unary, Box<Expr>),
    Binary(Binary, Box<Expr>, Box<Expr>),
}

impl Expr {
    fn unary(op: Unary, value: Self) -> Self {
        match value {
            Self::Constant(x) => Self::Constant(op.eval(x)),
            x => Self::Unary(op, Box::new(x)),
        }
    }

    fn binary(op: Binary, left: Self, right: Self) -> RuleResult<Self> {
        if matches!(op, Binary::Pow) {
            if let Self::Constant(exponent) = right {
                if !exponent.is_finite() || exponent.abs() > MAX_CONSTANT_EXPONENT {
                    return Err(LocalityError(
                        "constant exponent must be finite and have magnitude <= 128".into(),
                    ));
                }
                if let Self::Constant(base) = left {
                    let result = base.powf(exponent);
                    if result.is_infinite() && base != 0.0 {
                        return Err(LocalityError("constant power exceeds float32 range".into()));
                    }
                    return Ok(Self::Constant(result));
                }
                if exponent == 0.0 {
                    return Ok(Self::Constant(1.0));
                }
            }
        }
        Ok(match (left, right) {
            (Self::Constant(x), Self::Constant(y)) => Self::Constant(op.eval(x, y)),
            (x, y) => Self::Binary(op, Box::new(x), Box::new(y)),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f32),
    Name(String),
    Plus,
    Minus,
    Star,
    Slash,
    Power,
    Left,
    Right,
    Comma,
    End,
}

fn tokenize(source: &str) -> RuleResult<Vec<Token>> {
    if source.chars().count() > MAX_EXPR_LEN {
        return Err(LocalityError("expression too long".into()));
    }
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        let token = match c {
            b'+' => Token::Plus,
            b'-' => Token::Minus,
            b'/' => Token::Slash,
            b'(' => Token::Left,
            b')' => Token::Right,
            b',' => Token::Comma,
            b'*' => {
                if bytes.get(i + 1) == Some(&b'*') {
                    i += 1;
                    Token::Power
                } else {
                    Token::Star
                }
            }
            b'0'..=b'9' | b'.' => {
                let mut digits = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                    digits += 1;
                }
                if bytes.get(i) == Some(&b'.') {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                        digits += 1;
                    }
                }
                if digits == 0 {
                    return Err(LocalityError(format!("forbidden syntax at byte {start}")));
                }
                if matches!(bytes.get(i), Some(b'e' | b'E')) {
                    i += 1;
                    if matches!(bytes.get(i), Some(b'+' | b'-')) {
                        i += 1;
                    }
                    let exponent_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exponent_start {
                        return Err(LocalityError("malformed scientific notation".into()));
                    }
                }
                let value: f32 = source[start..i]
                    .parse()
                    .map_err(|_| LocalityError("invalid number".into()))?;
                if !value.is_finite() {
                    return Err(LocalityError("numeric constant exceeds float32 range".into()));
                }
                tokens.push(Token::Number(value));
                continue;
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token::Name(source[start..i].into()));
                continue;
            }
            _ => return Err(LocalityError(format!("forbidden syntax at byte {i}"))),
        };
        tokens.push(token);
        i += 1;
    }
    tokens.push(Token::End);
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    dan: bool,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }
    fn take(&mut self, token: &Token) -> bool {
        if self.peek() == token {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, token: Token) -> RuleResult<()> {
        if self.take(&token) {
            Ok(())
        } else {
            Err(LocalityError(format!("expected {token:?}")))
        }
    }
    fn sum(&mut self) -> RuleResult<Expr> {
        let mut x = self.product()?;
        loop {
            let op = if self.take(&Token::Plus) {
                Binary::Add
            } else if self.take(&Token::Minus) {
                Binary::Sub
            } else {
                return Ok(x);
            };
            x = Expr::binary(op, x, self.product()?)?;
        }
    }
    fn product(&mut self) -> RuleResult<Expr> {
        let mut x = self.factor()?;
        loop {
            let op = if self.take(&Token::Star) {
                Binary::Mul
            } else if self.take(&Token::Slash) {
                Binary::Div
            } else {
                return Ok(x);
            };
            x = Expr::binary(op, x, self.factor()?)?;
        }
    }
    fn factor(&mut self) -> RuleResult<Expr> {
        if self.take(&Token::Minus) {
            return Ok(Expr::unary(Unary::Neg, self.factor()?));
        }
        if self.take(&Token::Plus) {
            return self.factor();
        }
        let x = self.atom()?;
        if self.take(&Token::Power) {
            Expr::binary(Binary::Pow, x, self.factor()?)
        } else {
            Ok(x)
        }
    }
    fn atom(&mut self) -> RuleResult<Expr> {
        let token = self.peek().clone();
        match token {
            Token::Number(x) => {
                self.pos += 1;
                Ok(Expr::Constant(x))
            }
            Token::Left => {
                self.pos += 1;
                let x = self.sum()?;
                self.expect(Token::Right)?;
                Ok(x)
            }
            Token::Name(name) => {
                self.pos += 1;
                if let Some(v) = ["pre", "post", "da", "us", "w", "w0"].iter().position(|s| *s == name) {
                    self.dan |= v == 2 || v == 3;
                    return Ok(Expr::Variable(v));
                }
                let unary = match name.as_str() {
                    "relu" => Some(Unary::Relu),
                    "tanh" => Some(Unary::Tanh),
                    "sign" => Some(Unary::Sign),
                    "abs" => Some(Unary::Abs),
                    "exp" => Some(Unary::Exp),
                    "sqrt" => Some(Unary::Sqrt),
                    "sigmoid" => Some(Unary::Sigmoid),
                    "minimum" | "maximum" => None,
                    _ => return Err(LocalityError(format!("forbidden name {name}"))),
                };
                self.expect(Token::Left)?;
                let mut args = Vec::new();
                if !self.take(&Token::Right) {
                    loop {
                        args.push(self.sum()?);
                        if self.take(&Token::Right) {
                            break;
                        }
                        self.expect(Token::Comma)?;
                        if self.take(&Token::Right) {
                            break;
                        }
                    }
                }
                let arity = if unary.is_some() { 1 } else { 2 };
                if args.len() != arity {
                    return Err(LocalityError(format!("{name} expects {arity} argument(s)")));
                }
                let mut args = args.into_iter();
                let x = args.next().unwrap();
                if let Some(op) = unary {
                    Ok(Expr::unary(op, x))
                } else {
                    Expr::binary(
                        if name == "minimum" {
                            Binary::Minimum
                        } else {
                            Binary::Maximum
                        },
                        x,
                        args.next().unwrap(),
                    )
                }
            }
            _ => Err(LocalityError(
                "expected number, local variable, or function call".into(),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Instruction {
    Constant(f32),
    Variable(usize),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
}

/// An expression that has passed the locality audit, compiled once for many batches.
#[derive(Debug, Clone)]
pub struct Rule {
    expression: String,
    code: Vec<Instruction>,
    batch_dependent: Vec<bool>,
}

impl Rule {
    pub fn expression(&self) -> &str {
        &self.expression
    }
    pub fn depends_on_batch(&self) -> bool {
        *self.batch_dependent.last().unwrap()
    }

    /// Evaluate one synapse/sample, retaining non-finite values until batch reduction.
    pub fn eval(&self, pre: f32, post: f32, da: f32, us: f32, w: f32, w0: f32) -> f32 {
        let inputs = [pre, post, da, us, w, w0];
        let mut values = Vec::with_capacity(self.code.len());
        for instruction in &self.code {
            values.push(match *instruction {
                Instruction::Constant(c) => c,
                Instruction::Variable(v) => inputs[v],
                Instruction::Unary(op, a) => op.eval(values[a]),
                Instruction::Binary(op, a, b) => op.eval(values[a], values[b]),
            });
        }
        *values.last().unwrap()
    }
}

pub fn audit(expression: &str) -> RuleResult<Rule> {
    compile_rule(expression)
}

pub fn compile_rule(expression: &str) -> RuleResult<Rule> {
    let mut parser = Parser {
        tokens: tokenize(expression)?,
        pos: 0,
        dan: false,
    };
    let expr = parser.sum()?;
    parser.expect(Token::End)?;
    if !parser.dan {
        return Err(LocalityError("rule must use a DAN signal (da or us)".into()));
    }
    fn emit(expr: Expr, code: &mut Vec<Instruction>, deps: &mut Vec<bool>) -> usize {
        let (instruction, dependent) = match expr {
            Expr::Constant(x) => (Instruction::Constant(x), false),
            Expr::Variable(v) => (Instruction::Variable(v), v < 4),
            Expr::Unary(op, x) => {
                let a = emit(*x, code, deps);
                (Instruction::Unary(op, a), deps[a])
            }
            Expr::Binary(op, x, y) => {
                let a = emit(*x, code, deps);
                let b = emit(*y, code, deps);
                (Instruction::Binary(op, a, b), deps[a] || deps[b])
            }
        };
        let i = code.len();
        code.push(instruction);
        deps.push(dependent);
        i
    }
    let mut rule = Rule {
        expression: expression.into(),
        code: Vec::new(),
        batch_dependent: Vec::new(),
    };
    emit(expr, &mut rule.code, &mut rule.batch_dependent);
    Ok(rule)
}

const LANES: usize = 256;

// Each instruction runs on contiguous edges, allowing vectorization and bounded scratch memory.
fn execute(instruction: Instruction, index: usize, scratch: &mut [f32], inputs: [&[f32]; 6], start: usize, len: usize) {
    let (previous, rest) = scratch.split_at_mut(index * LANES);
    let out = &mut rest[..len];
    match instruction {
        Instruction::Constant(x) => out.fill(x),
        Instruction::Variable(v) => out.copy_from_slice(&inputs[v][start..start + len]),
        Instruction::Unary(op, a) => {
            let a = &previous[a * LANES..a * LANES + len];
            // Match outside the vector loop so simple arithmetic can be vectorized.
            macro_rules! unary {
                ($op:expr) => {
                    for (v, &x) in out.iter_mut().zip(a) {
                        *v = $op.eval(x);
                    }
                };
            }
            match op {
                Unary::Neg => unary!(Unary::Neg),
                Unary::Relu => unary!(Unary::Relu),
                Unary::Tanh => unary!(Unary::Tanh),
                Unary::Sign => unary!(Unary::Sign),
                Unary::Abs => unary!(Unary::Abs),
                Unary::Exp => unary!(Unary::Exp),
                Unary::Sqrt => unary!(Unary::Sqrt),
                Unary::Sigmoid => unary!(Unary::Sigmoid),
            }
        }
        Instruction::Binary(op, a, b) => {
            let a = &previous[a * LANES..a * LANES + len];
            let b = &previous[b * LANES..b * LANES + len];
            macro_rules! binary {
                ($op:expr) => {
                    for ((v, &x), &y) in out.iter_mut().zip(a).zip(b) {
                        *v = $op.eval(x, y);
                    }
                };
            }
            match op {
                Binary::Add => binary!(Binary::Add),
                Binary::Sub => binary!(Binary::Sub),
                Binary::Mul => binary!(Binary::Mul),
                Binary::Div => binary!(Binary::Div),
                Binary::Pow => binary!(Binary::Pow),
                Binary::Minimum => binary!(Binary::Minimum),
                Binary::Maximum => binary!(Binary::Maximum),
            }
        }
    }
}

/// Mean of the per-sample expression, reduced in 64-sample chunks with float32 arithmetic.
/// Non-finite means become zero only after reduction. Matrices are row-major `[b, ep]`.
///
/// Panics if the batch is empty, dimensions overflow, or any input shape is incorrect.
#[allow(clippy::too_many_arguments)]
pub fn apply_rule(
    rule: &Rule,
    w: &[f32],
    w0: &[f32],
    pre: &[f32],
    post: &[f32],
    da: &[f32],
    us: &[f32],
    b: usize,
    ep: usize,
) -> Vec<f32> {
    assert!(b > 0, "batch must be nonempty");
    let size = b.checked_mul(ep).expect("batch dimensions overflow");
    assert_eq!(w.len(), ep, "w shape");
    assert_eq!(w0.len(), ep, "w0 shape");
    for (name, values) in [("pre", pre), ("post", post), ("da", da), ("us", us)] {
        assert_eq!(values.len(), size, "{name} shape");
    }
    let mut result = vec![0.0; ep];
    let dependent: Vec<_> = rule
        .code
        .iter()
        .copied()
        .enumerate()
        .filter(|(i, _)| rule.batch_dependent[*i])
        .collect();
    let independent: Vec<_> = rule
        .code
        .iter()
        .copied()
        .enumerate()
        .filter(|(i, _)| !rule.batch_dependent[*i])
        .collect();
    result.par_chunks_mut(LANES).enumerate().for_each_init(
        || vec![0.0; rule.code.len() * LANES],
        |scratch, (tile, out)| {
            let start = tile * LANES;
            let len = out.len();
            for &(i, instruction) in &independent {
                execute(instruction, i, scratch, [pre, post, da, us, w, w0], start, len);
            }
            let root = (rule.code.len() - 1) * LANES;
            for chunk_start in (0..b).step_by(64) {
                let mut sum = [0.0f32; LANES];
                for sample in chunk_start..(chunk_start + 64).min(b) {
                    let offset = sample * ep;
                    let inputs = [
                        &pre[offset..offset + ep],
                        &post[offset..offset + ep],
                        &da[offset..offset + ep],
                        &us[offset..offset + ep],
                        w,
                        w0,
                    ];
                    for &(i, instruction) in &dependent {
                        execute(instruction, i, scratch, inputs, start, len);
                    }
                    for (s, &v) in sum[..len].iter_mut().zip(&scratch[root..root + len]) {
                        *s += v;
                    }
                }
                for (acc, s) in out.iter_mut().zip(sum) {
                    *acc += s;
                }
            }
            for value in out {
                *value /= b as f32;
                if !value.is_finite() {
                    *value = 0.0;
                }
            }
        },
    );
    result
}

pub fn family_expr(theta: &[f64]) -> String {
    assert!(theta.len() >= BASIS.len());
    let terms: Vec<_> = theta
        .iter()
        .zip(BASIS)
        .filter_map(|(&c, basis)| {
            let c = c.clamp(-1.0, 1.0);
            (c.abs() > 1e-4).then(|| format!("({c:+.4})*({basis})"))
        })
        .collect();
    if terms.is_empty() {
        "0*da".into()
    } else {
        terms.join(" + ")
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamilyParams {
    pub eta: f64,
    pub decay: f64,
}

pub fn family_params(theta: &[f64]) -> FamilyParams {
    assert!(theta.len() >= DIM);
    FamilyParams {
        eta: 10f64.powf(theta[8].clamp(-2.0, 3.0) + 2.0),
        decay: 10f64.powf(theta[9].clamp(-6.0, -1.0)),
    }
}

/// Supply another uniform/normal stream when reproducing an external generator.
pub trait SearchRng {
    fn uniform(&mut self) -> f64;
    fn standard_normal(&mut self) -> f64;
}

/// PCG64 stream shared with the task generators.
pub type DeterministicRng = NpRng;

impl SearchRng for NpRng {
    fn uniform(&mut self) -> f64 {
        self.random()
    }
    fn standard_normal(&mut self) -> f64 {
        NpRng::standard_normal(self)
    }
}

pub type Matrix = [[f64; DIM]; DIM];

fn identity() -> Matrix {
    let mut result = [[0.0; DIM]; DIM];
    for (i, row) in result.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    result
}

/// Symmetric Jacobi decomposition: ascending eigenvalues, eigenvectors in columns.
pub fn symmetric_eigen(mut a: Matrix) -> Result<([f64; DIM], Matrix), String> {
    for (i, row) in a.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if !value.is_finite() || (value - a[j][i]).abs() > 1e-12 * (1.0 + value.abs()) {
                return Err("matrix must be finite and symmetric".into());
            }
        }
    }
    let mut vectors = identity();
    for _ in 0..10_000 {
        let mut largest = 0.0;
        let (mut p, mut q) = (0, 1);
        let scale = (0..DIM).map(|i| a[i][i].abs()).fold(0.0, f64::max);
        for (i, row) in a.iter().enumerate() {
            for (j, &x) in row.iter().enumerate().skip(i + 1) {
                if x.abs() > largest {
                    largest = x.abs();
                    p = i;
                    q = j;
                }
            }
        }
        if largest <= 1e-15 * scale.max(f64::MIN_POSITIVE) {
            let mut order: Vec<_> = (0..DIM).collect();
            order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
            let values = std::array::from_fn(|i| a[order[i]][order[i]]);
            let vectors = std::array::from_fn(|i| std::array::from_fn(|j| vectors[i][order[j]]));
            return Ok((values, vectors));
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 { 1.0 } else { -1.0 } / (tau.abs() + tau.hypot(1.0));
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let off = a[p][q];
        a[p][p] -= t * off;
        a[q][q] += t * off;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..DIM {
            if k != p && k != q {
                let x = a[k][p];
                let y = a[k][q];
                a[k][p] = c * x - s * y;
                a[p][k] = a[k][p];
                a[k][q] = s * x + c * y;
                a[q][k] = a[k][q];
            }
            let x = vectors[k][p];
            let y = vectors[k][q];
            vectors[k][p] = c * x - s * y;
            vectors[k][q] = s * x + c * y;
        }
    }
    Err("Jacobi eigendecomposition did not converge".into())
}

/// Minimal (mu/mu_w, lambda)-CMA-ES, minimizing the objective with box clipping.
pub struct MiniCma<R = DeterministicRng> {
    pub m: [f64; DIM],
    pub sigma: f64,
    pub lam: usize,
    pub generation: usize,
    pub covariance: Matrix,
    pub pc: [f64; DIM],
    pub ps: [f64; DIM],
    rng: R,
    weights: Vec<f64>,
    mueff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damps: f64,
    chi_n: f64,
    eigensystem: Option<([f64; DIM], Matrix)>,
}

pub type MiniCMA = MiniCma<DeterministicRng>;

impl MiniCma<DeterministicRng> {
    pub fn new(x0: [f64; DIM], sigma0: f64, popsize: usize, seed: u64) -> Result<Self, String> {
        Self::with_rng(x0, sigma0, popsize, DeterministicRng::new(seed))
    }
}

impl<R: SearchRng> MiniCma<R> {
    pub fn with_rng(x0: [f64; DIM], sigma0: f64, popsize: usize, rng: R) -> Result<Self, String> {
        if popsize < 2 || !sigma0.is_finite() || sigma0 <= 0.0 || x0.iter().any(|x| !x.is_finite()) {
            return Err("finite mean, positive finite sigma and population >= 2 required".into());
        }
        let mu = popsize / 2;
        let mut weights: Vec<_> = (1..=mu).map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln()).collect();
        let sum: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum;
        }
        let mueff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let n = DIM as f64;
        let cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n);
        let cs = (mueff + 2.0) / (n + mueff + 5.0);
        let c1 = 2.0 / ((n + 1.3).powi(2) + mueff);
        let cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0).powi(2) + mueff));
        Ok(Self {
            m: x0,
            sigma: sigma0,
            lam: popsize,
            generation: 0,
            covariance: identity(),
            pc: [0.0; DIM],
            ps: [0.0; DIM],
            rng,
            weights,
            mueff,
            cc,
            cs,
            c1,
            cmu,
            damps: 1.0 + 2.0 * (((mueff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + cs,
            chi_n: n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)),
            eigensystem: None,
        })
    }

    pub fn ask(&mut self) -> Result<Vec<[f64; DIM]>, String> {
        let (values, vectors) = symmetric_eigen(self.covariance)?;
        let d = values.map(|x| x.max(1e-20).sqrt());
        self.eigensystem = Some((d, vectors));
        let mut result = Vec::with_capacity(self.lam);
        for _ in 0..self.lam {
            let z: [f64; DIM] = std::array::from_fn(|_| self.rng.standard_normal());
            let candidate = std::array::from_fn(|i| {
                let y: f64 = (0..DIM).map(|j| z[j] * d[j] * vectors[i][j]).sum();
                (self.m[i] + self.sigma * y).clamp(LO[i], HI[i])
            });
            result.push(candidate);
        }
        Ok(result)
    }

    /// Adapt only after a complete population; partial final generations are not told.
    pub fn tell(&mut self, x: &[[f64; DIM]], objective: &[f64]) -> Result<(), String> {
        if x.len() != self.lam
            || objective.len() != self.lam
            || objective.iter().any(|x| !x.is_finite())
            || x.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("tell requires a complete finite population and objectives".into());
        }
        let (d, vectors) = self.eigensystem.take().ok_or("ask must precede tell")?;
        let mut order: Vec<_> = (0..self.lam).collect();
        order.sort_by(|&i, &j| objective[i].total_cmp(&objective[j]));
        let y: Vec<[f64; DIM]> = order
            .iter()
            .take(self.weights.len())
            .map(|&k| std::array::from_fn(|i| (x[k][i] - self.m[i]) / self.sigma))
            .collect();
        let yw: [f64; DIM] = std::array::from_fn(|i| self.weights.iter().zip(&y).map(|(w, yi)| w * yi[i]).sum());
        let inverse: Matrix = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..DIM).map(|k| vectors[i][k] * (1.0 / d[k]) * vectors[j][k]).sum())
        });
        for i in 0..DIM {
            self.m[i] += self.sigma * yw[i];
            self.ps[i] = (1.0 - self.cs) * self.ps[i]
                + (self.cs * (2.0 - self.cs) * self.mueff).sqrt()
                    * (0..DIM).map(|j| inverse[i][j] * yw[j]).sum::<f64>();
        }
        self.generation += 1;
        let ps_norm = self.ps.iter().map(|x| x * x).sum::<f64>().sqrt();
        let hs = ps_norm / (1.0 - (1.0 - self.cs).powf(2.0 * self.generation as f64)).sqrt()
            < (1.4 + 2.0 / (DIM as f64 + 1.0)) * self.chi_n;
        for (i, &yi) in yw.iter().enumerate() {
            self.pc[i] = (1.0 - self.cc) * self.pc[i]
                + if hs {
                    (self.cc * (2.0 - self.cc) * self.mueff).sqrt() * yi
                } else {
                    0.0
                };
        }
        for i in 0..DIM {
            for j in 0..DIM {
                self.covariance[i][j] = (1.0 - self.c1 - self.cmu) * self.covariance[i][j]
                    + self.c1 * self.pc[i] * self.pc[j]
                    + self.cmu
                        * self
                            .weights
                            .iter()
                            .zip(&y)
                            .map(|(w, yi)| w * yi[i] * yi[j])
                            .sum::<f64>();
            }
        }
        self.sigma *= ((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)).exp();
        Ok(())
    }
}
