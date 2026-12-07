//! The Math Expression node's evaluator: Python expression syntax for numbers
//! (`+ - * / // % **`, unary signs, calls) with the same functions as the
//! Python backend's `SafeMathEvaluator`.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(&'static str),
    LParen,
    RParen,
    Comma,
}

fn lex(s: &str) -> Result<Vec<Tok>> {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let start = i;
            if ch == '0' && matches!(c.get(i + 1), Some('x' | 'X' | 'o' | 'O' | 'b' | 'B')) {
                let radix = match c[i + 1] {
                    'x' | 'X' => 16,
                    'o' | 'O' => 8,
                    _ => 2,
                };
                i += 2;
                let s0 = i;
                while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '_') {
                    i += 1;
                }
                let digits: String = c[s0..i].iter().filter(|d| **d != '_').collect();
                let v = i64::from_str_radix(&digits, radix).map_err(|_| anyhow!("Invalid expression syntax"))?;
                out.push(Tok::Num(v as f64));
                continue;
            }
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.' || c[i] == '_') {
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let save = i;
                i += 1;
                if i < c.len() && (c[i] == '+' || c[i] == '-') {
                    i += 1;
                }
                if i < c.len() && c[i].is_ascii_digit() {
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    i = save;
                }
            }
            let text: String = c[start..i].iter().filter(|d| **d != '_').collect();
            out.push(Tok::Num(text.parse().map_err(|_| anyhow!("Invalid expression syntax: {text}"))?));
        } else if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Name(c[start..i].iter().collect()));
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let op = match two.as_str() {
                "**" => Some("**"),
                "//" => Some("//"),
                _ => None,
            };
            if let Some(op) = op {
                out.push(Tok::Op(op));
                i += 2;
                continue;
            }
            out.push(match ch {
                '+' => Tok::Op("+"),
                '-' => Tok::Op("-"),
                '*' => Tok::Op("*"),
                '/' => Tok::Op("/"),
                '%' => Tok::Op("%"),
                '(' => Tok::LParen,
                ')' => Tok::RParen,
                ',' => Tok::Comma,
                other => bail!("Invalid expression syntax: unexpected '{other}'"),
            });
            i += 1;
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    vars: &'a HashMap<String, f64>,
}

const PI: f64 = std::f64::consts::PI;
const E: f64 = std::f64::consts::E;

fn domain(v: f64) -> Result<f64> {
    if v.is_nan() { bail!("math domain error") } else { Ok(v) }
}

fn real(v: f64) -> Result<f64> {
    if v.is_nan() { bail!("The result is not a real number") } else { Ok(v) }
}

/// Python's `round` (half to even), with optional digits.
fn py_round(x: f64, digits: Option<f64>) -> f64 {
    let d = digits.unwrap_or(0.0) as i32;
    let f = 10f64.powi(d);
    let y = x * f;
    let r = y.round();
    let r = if (y - y.trunc()).abs() == 0.5 { 2.0 * (y / 2.0).round() } else { r };
    r / f
}

pub fn py_mod(a: f64, b: f64) -> Result<f64> {
    if b == 0.0 {
        bail!("float modulo by zero");
    }
    let r = a % b;
    Ok(if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r })
}

pub fn py_pow(a: f64, b: f64) -> Result<f64> {
    if a == 0.0 && b < 0.0 {
        bail!("0.0 cannot be raised to a negative power");
    }
    real(a.powf(b))
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == Some(t) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    // sum: term (('+'|'-') term)*
    fn sum(&mut self) -> Result<f64> {
        let mut v = self.term()?;
        loop {
            if self.eat(&Tok::Op("+")) {
                v += self.term()?;
            } else if self.eat(&Tok::Op("-")) {
                v -= self.term()?;
            } else {
                return Ok(v);
            }
        }
    }

    // term: factor (('*'|'/'|'//'|'%') factor)*
    fn term(&mut self) -> Result<f64> {
        let mut v = self.factor()?;
        loop {
            if self.eat(&Tok::Op("*")) {
                v *= self.factor()?;
            } else if self.eat(&Tok::Op("/")) {
                let d = self.factor()?;
                if d == 0.0 {
                    bail!("float division by zero");
                }
                v /= d;
            } else if self.eat(&Tok::Op("//")) {
                let d = self.factor()?;
                if d == 0.0 {
                    bail!("float floor division by zero");
                }
                v = (v / d).floor();
            } else if self.eat(&Tok::Op("%")) {
                let d = self.factor()?;
                v = py_mod(v, d)?;
            } else {
                return Ok(v);
            }
        }
    }

    // factor: ('+'|'-') factor | power
    fn factor(&mut self) -> Result<f64> {
        if self.eat(&Tok::Op("-")) {
            return Ok(-self.factor()?);
        }
        if self.eat(&Tok::Op("+")) {
            return self.factor();
        }
        self.power()
    }

    // power: atom ['**' factor]
    fn power(&mut self) -> Result<f64> {
        let base = self.atom()?;
        if self.eat(&Tok::Op("**")) {
            let exp = self.factor()?;
            return py_pow(base, exp);
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<f64> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.sum()?;
                if !self.eat(&Tok::RParen) {
                    bail!("Invalid expression syntax: missing ')'");
                }
                Ok(v)
            }
            Some(Tok::Name(name)) => {
                self.pos += 1;
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    if !self.eat(&Tok::RParen) {
                        loop {
                            args.push(self.sum()?);
                            if self.eat(&Tok::RParen) {
                                break;
                            }
                            if !self.eat(&Tok::Comma) {
                                bail!("Invalid expression syntax");
                            }
                            if self.eat(&Tok::RParen) {
                                break;
                            }
                        }
                    }
                    if self.vars.contains_key(&name) {
                        bail!("Function '{name}' is not supported");
                    }
                    return call(&name, &args);
                }
                if let Some(v) = self.vars.get(&name) {
                    return Ok(*v);
                }
                match name.as_str() {
                    "pi" => Ok(PI),
                    "e" => Ok(E),
                    n if is_function(n) => bail!("Name '{n}' requires arguments"),
                    n => bail!("Name '{n}' is not defined"),
                }
            }
            _ => bail!("Invalid expression syntax"),
        }
    }
}

fn is_function(n: &str) -> bool {
    matches!(
        n,
        "abs" | "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "sinh" | "cosh" | "tanh" | "log"
            | "log10" | "log2" | "exp" | "floor" | "ceil" | "round" | "min" | "max" | "pow" | "radians" | "degrees"
    )
}

fn call(name: &str, a: &[f64]) -> Result<f64> {
    let n = a.len();
    let need = |k: usize| -> Result<()> {
        if n != k {
            bail!("{name}() takes exactly {k} argument{} ({n} given)", if k == 1 { "" } else { "s" });
        }
        Ok(())
    };
    Ok(match name {
        "abs" => {
            need(1)?;
            a[0].abs()
        }
        "sqrt" => {
            need(1)?;
            domain(a[0].sqrt())?
        }
        "sin" => {
            need(1)?;
            domain(a[0].sin())?
        }
        "cos" => {
            need(1)?;
            domain(a[0].cos())?
        }
        "tan" => {
            need(1)?;
            domain(a[0].tan())?
        }
        "asin" => {
            need(1)?;
            domain(a[0].asin())?
        }
        "acos" => {
            need(1)?;
            domain(a[0].acos())?
        }
        "atan" => {
            need(1)?;
            a[0].atan()
        }
        "atan2" => {
            need(2)?;
            a[0].atan2(a[1])
        }
        "sinh" => {
            need(1)?;
            a[0].sinh()
        }
        "cosh" => {
            need(1)?;
            a[0].cosh()
        }
        "tanh" => {
            need(1)?;
            a[0].tanh()
        }
        "log" => match n {
            1 => {
                if a[0] <= 0.0 {
                    bail!("math domain error");
                }
                a[0].ln()
            }
            2 => {
                if a[0] <= 0.0 || a[1] <= 0.0 {
                    bail!("math domain error");
                }
                if a[1] == 1.0 {
                    bail!("float division by zero");
                }
                a[0].ln() / a[1].ln()
            }
            _ => bail!("log expected 1 or 2 arguments, got {n}"),
        },
        "log10" | "log2" => {
            need(1)?;
            if a[0] <= 0.0 {
                bail!("math domain error");
            }
            if name == "log10" { a[0].log10() } else { a[0].log2() }
        }
        "exp" => {
            need(1)?;
            a[0].exp()
        }
        "floor" => {
            need(1)?;
            a[0].floor()
        }
        "ceil" => {
            need(1)?;
            a[0].ceil()
        }
        "round" => match n {
            1 => py_round(a[0], None),
            2 => py_round(a[0], Some(a[1])),
            _ => bail!("round() takes at most 2 arguments ({n} given)"),
        },
        "min" | "max" => {
            if n == 0 {
                bail!("{name} expected at least 1 argument, got 0");
            }
            let mut v = a[0];
            for x in &a[1..] {
                if (name == "min" && *x < v) || (name == "max" && *x > v) {
                    v = *x;
                }
            }
            v
        }
        "pow" => {
            need(2)?;
            py_pow(a[0], a[1])?
        }
        "radians" => {
            need(1)?;
            a[0].to_radians()
        }
        "degrees" => {
            need(1)?;
            a[0].to_degrees()
        }
        "pi" | "e" => bail!("'{name}' is a constant, not a function"),
        other => bail!("Function '{other}' is not supported"),
    })
}

pub fn eval(expr: &str, vars: &HashMap<String, f64>) -> Result<f64> {
    let toks = lex(expr.trim())?;
    let mut p = Parser { toks, pos: 0, vars };
    let v = p.sum()?;
    if p.pos != p.toks.len() {
        bail!("Invalid expression syntax");
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_semantics() {
        let mut v = HashMap::new();
        v.insert("a".to_string(), 3.0);
        v.insert("b".to_string(), 4.0);
        let e = |s: &str| eval(s, &v).unwrap();
        assert_eq!(e("sqrt(a**2 + b**2)"), 5.0);
        assert_eq!(e("-2**2"), -4.0);
        assert_eq!(e("2**-1"), 0.5);
        assert_eq!(e("2**3**2"), 512.0);
        assert_eq!(e("-7 // 2"), -4.0);
        assert_eq!(e("-7 % 3"), 2.0);
        assert_eq!(e("round(2.5)"), 2.0);
        assert_eq!(e("max(1, a, b) + pi*0"), 4.0);
        assert!(eval("1/0", &v).is_err());
        assert!(eval("(-8)**(1/3)", &v).is_err());
        assert!(eval("c", &v).is_err());
    }
}
