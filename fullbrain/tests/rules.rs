use fruitfly_fullbrain::rules::*;
use serde::Deserialize;
use std::time::Instant;

fn scalar(expr: &str) -> f32 {
    compile_rule(expr).unwrap().eval(2.0, 3.0, -2.0, 0.5, 5.0, 7.0)
}

#[test]
fn precedence_associativity_and_scientific_notation() {
    for (expr, expected) in [
        ("-da**2", -4.0),
        ("(-da)**2", 4.0),
        ("2**-1+da", -1.5),
        ("2**3**2+0*da", 512.0),
        ("da**-2", 0.25),
        ("2**-da", 4.0),
        ("pre+post*da", -4.0),
        ("(pre+post)*da", -10.0),
        ("pre/post/da", -1.0 / 3.0),
        ("pre-post-da", 1.0),
        ("+pre*-da", 4.0),
        ("1e-3*da+2E+1", 19.998),
        (".5*da+1.", 0.0),
        ("--da", -2.0),
        ("minimum(da, pre,)", -2.0),
    ] {
        assert!(
            (scalar(expr) - expected).abs() <= 2e-6,
            "{expr}: {} != {expected}",
            scalar(expr)
        );
    }
}

#[test]
fn scalar_functions_and_clamping() {
    for (expr, expected) in [
        ("relu(da)", 0.0),
        ("sign(da)", -1.0),
        ("sign(0)*da", 0.0),
        ("abs(da)", 2.0),
        ("sqrt(da)", 0.0),
        ("sqrt(4)*da", -4.0),
        ("minimum(pre, 0.5)*da", -1.0),
        ("maximum(da, 0)*pre", 0.0),
        ("relu(1.0)*pre*da", -4.0),
        ("sigmoid(0)*da", -1.0),
    ] {
        assert_eq!(scalar(expr), expected, "{expr}");
    }
    assert_eq!(scalar("exp(100)+0*da"), 20f32.exp());
    assert_eq!(scalar("exp(1)*da"), -2.0 * 1f32.exp());
    assert_eq!(scalar("tanh(da)"), (-2f32).tanh());
}

#[test]
fn red_team_syntax_and_resource_guards() {
    for expr in [
        "__import__('os').system('x')+da",
        "da.__class__",
        "pre[0]*da",
        "labels*da",
        "pre*post",
        "42",
        "exp(1,2)*da",
        "relu() + da",
        "minimum(da)",
        "minimum(da,pre,us)",
        "relu + da",
        "pre(da)",
        "relu(input=da)",
        "da>0",
        "da==us",
        "da and us",
        "[da]",
        "{'da':da}",
        "(da, us)",
        "lambda: da",
        "'da'",
        "True*da",
        "False+da",
        "sum(da)",
        "da//2",
        "da%2",
        "da^2",
        "da if pre else us",
        "da; us",
        "da=us",
        "(da",
        "da)",
        "pre..da",
        "1e*da",
        "1e+*da",
        "1j+da",
        "9**9**9+0*da",
        "1e39*da",
        "1e30**2*da",
        "da**129",
        "da**(1/0)",
    ] {
        assert!(audit(expr).is_err(), "accepted {expr:?}");
    }
    assert!(audit(&format!("{}+da", "9".repeat(390))).is_err());
    assert!(audit(&format!("{}da", "+".repeat(399))).is_err());
    assert!(audit(&format!("{}da", "+".repeat(398))).is_ok());
    assert!(audit("9**9+da").is_ok());
    assert!(audit("da**128").is_ok());
    assert!(audit("da**pre").is_ok());
    assert!(audit("0*da+pre*post").is_ok());
}

#[test]
fn float32_and_nonfinite_semantics() {
    let rule = compile_rule("(16777216+da)-16777216").unwrap();
    assert_eq!(rule.eval(0., 0., 1., 0., 0., 0.), 0.0);
    assert!(scalar("da/0").is_infinite());
    assert!(scalar("da/(da-da)-da/(da-da)").is_nan());
    for expr in ["minimum(da,pre)", "maximum(da,pre)", "relu(da)", "sqrt(da)", "exp(da)"] {
        assert!(
            compile_rule(expr).unwrap().eval(1., 0., f32::NAN, 0., 0., 0.).is_nan(),
            "{expr}"
        );
    }
    assert_eq!(
        compile_rule("sign(da)").unwrap().eval(0., 0., f32::NAN, 0., 0., 0.),
        0.0
    );
}

#[test]
fn reduce_then_sanitize_and_broadcast() {
    let w = [3., 5., 7.];
    let pre = [0., 1., 2., 1., 2., 3.];
    let da = [1., f32::INFINITY, f32::NEG_INFINITY, 2., 3., 4.];
    let result = apply_rule(
        &compile_rule("pre*da/pre").unwrap(),
        &w,
        &w,
        &pre,
        &pre,
        &da,
        &pre,
        2,
        3,
    );
    assert_eq!(result, [0., 0., 0.]);
    let rule = compile_rule("da**0*w").unwrap();
    assert!(!rule.depends_on_batch());
    let nonfinite = vec![f32::NAN; 65 * 3];
    assert_eq!(
        apply_rule(&rule, &w, &w, &nonfinite, &nonfinite, &nonfinite, &nonfinite, 65, 3),
        w
    );
    assert!(apply_rule(&rule, &[], &[], &[], &[], &[], &[], 1, 0).is_empty());
}

#[test]
fn edge_tiles_and_partial_reduction_chunks() {
    let (b, ep) = (129, 513);
    let w: Vec<f32> = (0..ep).map(|e| (e % 23) as f32).collect();
    let pre: Vec<f32> = (0..b * ep).map(|i| (i / ep % 7) as f32).collect();
    let da: Vec<f32> = (0..b * ep).map(|i| (i % ep % 11) as f32 - 5.).collect();
    let out = apply_rule(
        &compile_rule("pre*da+0*w").unwrap(),
        &w,
        &w,
        &pre,
        &pre,
        &da,
        &da,
        b,
        ep,
    );
    let sample_sum: f32 = (0..b).map(|s| (s % 7) as f32).sum();
    for (e, &x) in out.iter().enumerate() {
        assert_eq!(x, sample_sum * ((e % 11) as f32 - 5.) / b as f32);
    }
}

#[test]
#[should_panic(expected = "pre shape")]
fn incorrect_shapes_fail_before_parallel_evaluation() {
    apply_rule(
        &compile_rule("pre*da").unwrap(),
        &[1.],
        &[1.],
        &[],
        &[1.],
        &[1.],
        &[1.],
        1,
        1,
    );
}

#[derive(Deserialize)]
struct RuleFixture {
    b: usize,
    ep: usize,
    w: Vec<f32>,
    w0: Vec<f32>,
    pre: Vec<f32>,
    post: Vec<f32>,
    da: Vec<f32>,
    us: Vec<f32>,
    cases: Vec<RuleCase>,
}
#[derive(Deserialize)]
struct RuleCase {
    expr: String,
    expected: Vec<f32>,
}

#[test]
fn reference_float32_batch_results() {
    let data: RuleFixture = serde_json::from_str(include_str!("fixtures/w3/rules_reference.json")).unwrap();
    let mut max_relative = 0.0f64;
    let mut max_absolute = 0.0f64;
    for case in &data.cases {
        let out = apply_rule(
            &compile_rule(&case.expr).unwrap(),
            &data.w,
            &data.w0,
            &data.pre,
            &data.post,
            &data.da,
            &data.us,
            data.b,
            data.ep,
        );
        for (e, (&actual, &expected)) in out.iter().zip(&case.expected).enumerate() {
            let relative = (f64::from(actual) - f64::from(expected)).abs() / f64::from(expected.abs().max(1e-5));
            max_relative = max_relative.max(relative);
            max_absolute = max_absolute.max((f64::from(actual) - f64::from(expected)).abs());
            assert!(
                (actual - expected).abs() <= 2e-7 + 3e-6 * expected.abs(),
                "{} edge {e}: {actual} != {expected}",
                case.expr
            );
        }
    }
    eprintln!(
        "reference rule cases={}, max_absolute_error={max_absolute:.9e}, max_scaled_relative_error={max_relative:.9e}",
        data.cases.len()
    );
}

#[test]
fn family_formatting_thresholds_and_parameter_bounds() {
    assert_eq!(BASIS.len(), 8);
    assert_eq!(DIM, 10);
    let mut theta = [0.; DIM];
    assert_eq!(family_expr(&theta), "0*da");
    theta[0] = 1.2;
    theta[1] = -1.2;
    theta[2] = 1e-4;
    theta[3] = -1e-4;
    theta[4] = 0.123456;
    assert_eq!(
        family_expr(&theta),
        "(+1.0000)*(pre*da) + (-1.0000)*(pre*us) + (+0.1235)*(pre*post)"
    );
    theta[8] = 9.;
    theta[9] = -20.;
    assert_eq!(
        family_params(&theta),
        FamilyParams {
            eta: 100000.,
            decay: 1e-6
        }
    );
    theta[8] = -9.;
    theta[9] = 20.;
    assert_eq!(family_params(&theta), FamilyParams { eta: 1., decay: 0.1 });
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual:.17e} != {expected:.17e}"
    );
}

#[test]
fn jacobi_reconstructs_and_orthogonalizes() {
    let matrix: Matrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                (i + 1) as f64
            } else {
                ((i + 2) * (j + 2)) as f64 / 100.
            }
        })
    });
    let (values, vectors) = symmetric_eigen(matrix).unwrap();
    assert!(values.windows(2).all(|w| w[0] <= w[1]));
    for i in 0..DIM {
        for j in 0..DIM {
            let reconstructed: f64 = (0..DIM).map(|k| vectors[i][k] * values[k] * vectors[j][k]).sum();
            close(reconstructed, matrix[i][j], 1e-12);
            let gram: f64 = (0..DIM).map(|k| vectors[k][i] * vectors[k][j]).sum();
            close(gram, if i == j { 1. } else { 0. }, 1e-12);
        }
    }
    let mut invalid = matrix;
    invalid[0][1] = 999.;
    assert!(symmetric_eigen(invalid).is_err());
    invalid = matrix;
    invalid[0][0] = f64::NAN;
    assert!(symmetric_eigen(invalid).is_err());
}

#[derive(Deserialize)]
struct CmaFixture {
    rounds: Vec<CmaRound>,
}
#[derive(Deserialize)]
struct CmaRound {
    x: Vec<[f64; DIM]>,
    f: Vec<f64>,
    m: [f64; DIM],
    sigma: f64,
    pc: [f64; DIM],
    ps: [f64; DIM],
    covariance: Matrix,
}

#[test]
fn cma_matches_reference_initial_draws_and_two_updates() {
    let reference: CmaFixture = serde_json::from_str(include_str!("fixtures/w3/cma_reference.json")).unwrap();
    let mut x0 = [0.; DIM];
    x0[0] = 1.;
    x0[8] = 1.;
    x0[9] = -5.;
    let mut cma = MiniCMA::new(x0, 0.4, 6, 0).unwrap();
    for (generation, expected) in reference.rounds.iter().enumerate() {
        let actual = cma.ask().unwrap();
        if generation == 0 {
            for (a, b) in actual.iter().flatten().zip(expected.x.iter().flatten()) {
                close(*a, *b, 2e-15);
            }
        }
        cma.tell(&expected.x, &expected.f).unwrap();
        assert_eq!(cma.generation, generation + 1);
        close(cma.sigma, expected.sigma, 1e-13);
        for i in 0..DIM {
            close(cma.m[i], expected.m[i], 1e-13);
            close(cma.ps[i], expected.ps[i], 1e-12);
            close(cma.pc[i], expected.pc[i], 1e-12);
            for j in 0..DIM {
                close(cma.covariance[i][j], expected.covariance[i][j], 1e-12);
            }
        }
    }
}

#[test]
fn cma_is_deterministic_bounded_and_improves() {
    let mut x0 = [0.; DIM];
    x0[0] = 1.;
    x0[8] = 1.;
    x0[9] = -5.;
    let mut a = MiniCMA::new(x0, 0.4, 6, 23).unwrap();
    let mut b = MiniCMA::new(x0, 0.4, 6, 23).unwrap();
    let mut best = 0.9f64;
    for _ in 0..30 {
        let x = a.ask().unwrap();
        assert_eq!(x, b.ask().unwrap());
        for row in &x {
            for i in 0..DIM {
                assert!(row[i] >= LO[i] && row[i] <= HI[i]);
            }
        }
        let f: Vec<_> = x.iter().map(|r| (r[8] + 2. - 3.9).abs()).collect();
        best = f.iter().copied().fold(best, f64::min);
        a.tell(&x, &f).unwrap();
        b.tell(&x, &f).unwrap();
    }
    assert!(best < 0.01, "best distance {best}");
    assert!(MiniCMA::new(x0, 0., 6, 0).is_err());
    assert!(MiniCMA::new(x0, 0.4, 1, 0).is_err());
    assert!(a.tell(&[], &[]).is_err());
}

#[test]
#[ignore = "manual performance measurement on eight CPU threads"]
fn benchmark_full_batch() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let (b, ep) = (128, 62_261);
    let w = vec![4.; ep];
    let w0 = vec![4.; ep];
    let pre: Vec<_> = (0..b * ep).map(|i| (i % 31) as f32 / 100.).collect();
    let post: Vec<_> = (0..b * ep).map(|i| (i % 17) as f32 / 100.).collect();
    let da: Vec<_> = (0..b * ep).map(|i| (i % 19) as f32 / 50. - 0.2).collect();
    let us: Vec<_> = (0..b * ep).map(|i| (i % 11) as f32 / 50. - 0.1).collect();
    let family = family_expr(&[0.4; DIM]);
    for expr in [
        "pre*da",
        "pre*da/(0.2+pre)",
        "pre*tanh(5*da)*sqrt(w0)/(1+w/20)",
        family.as_str(),
    ] {
        let rule = compile_rule(expr).unwrap();
        let mut elapsed = Vec::new();
        for repeat in 0..6 {
            let start = Instant::now();
            let out = pool.install(|| apply_rule(&rule, &w, &w0, &pre, &post, &da, &us, b, ep));
            std::hint::black_box(out);
            if repeat > 0 {
                elapsed.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        elapsed.sort_by(f64::total_cmp);
        eprintln!(
            "b={b} ep={ep} threads=8 median_ms={:.3} min_ms={:.3} expr={expr}",
            elapsed[2], elapsed[0]
        );
    }
}
