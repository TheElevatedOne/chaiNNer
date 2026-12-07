//! Navi parser: a hand-written lexer/recursive-descent parser for the grammar
//! in Navi's `Navi.g4`, producing the same AST as Navi's ANTLR-based `parse.ts`.

use super::expr::*;
use super::types::*;
use std::rc::Rc;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Kw(&'static str),
    IntInterval(String),
    NonIntInterval(String),
    Interval(String),
    Number(String),
    Str(String),
    Ident(String),
    Punct(&'static str),
    Eof,
}

const KEYWORDS: [&str; 14] = [
    "and", "as", "def", "else", "enum", "if", "intrinsic", "let", "match", "not", "or", "struct", "self", "trait",
];

// implicit tokens of the parser rules plus operators, longest first
const PUNCT: [&str; 23] = [
    "...", "**", "==", "!=", ">=", "<=", "=>", "::", "{", "}", ";", "=", ":", ",", "(", ")", ".", "&", "|", "-", "+",
    "*", "/",
];
const PUNCT_SINGLE: [&str; 2] = [">", "<"];

fn m_digits(s: &[u8], i: usize) -> Option<usize> {
    match s.get(i)? {
        b'0' => Some(i + 1),
        b'1'..=b'9' => {
            let mut j = i + 1;
            while s.get(j).is_some_and(u8::is_ascii_digit) {
                j += 1;
            }
            Some(j)
        }
        _ => None,
    }
}

/// Number: '-'? DIGITS ('.' [0-9]+)? ([eE] [+-]? DIGITS)? | 'inf' | '-inf' | 'nan'
fn m_number(s: &[u8], i: usize) -> Option<usize> {
    let mut best = None;
    for lit in ["inf", "-inf", "nan"] {
        if s[i..].starts_with(lit.as_bytes()) {
            best = Some(i + lit.len());
        }
    }
    let mut j = i;
    if s.get(j) == Some(&b'-') {
        j += 1;
    }
    if let Some(mut k) = m_digits(s, j) {
        if s.get(k) == Some(&b'.') && s.get(k + 1).is_some_and(u8::is_ascii_digit) {
            k += 1;
            while s.get(k).is_some_and(u8::is_ascii_digit) {
                k += 1;
            }
        }
        if matches!(s.get(k), Some(b'e' | b'E')) {
            let mut e = k + 1;
            if matches!(s.get(e), Some(b'+' | b'-')) {
                e += 1;
            }
            if let Some(end) = m_digits(s, e) {
                k = end;
            }
        }
        best = Some(best.map_or(k, |b: usize| b.max(k)));
    }
    best
}

/// Number? OP Number? for the four interval operators; returns (end, op).
fn m_interval(s: &[u8], i: usize) -> Option<usize> {
    let after_num = m_number(s, i);
    let mut best = None;
    for start in [Some(i), after_num].into_iter().flatten() {
        for op in ["!..!", "!..", "..!", ".."] {
            if s[start..].starts_with(op.as_bytes()) {
                let e = start + op.len();
                let end = m_number(s, e).unwrap_or(e);
                best = Some(best.map_or(end, |b: usize| b.max(end)));
            }
        }
    }
    best
}

fn skip_space(s: &[u8], mut i: usize) -> usize {
    while s.get(i).is_some_and(|c| matches!(c, b' ' | b'\t' | b'\r' | b'\n')) {
        i += 1;
    }
    i
}

/// 'int' Space? '(' Space? IntervalInclusive Space? ')'
fn m_wrapped_interval(s: &[u8], i: usize, prefix: &str) -> Option<usize> {
    if !s[i..].starts_with(prefix.as_bytes()) {
        return None;
    }
    let mut j = skip_space(s, i + prefix.len());
    if s.get(j) != Some(&b'(') {
        return None;
    }
    j = skip_space(s, j + 1);
    // IntervalInclusive only
    let mut k = m_number(s, j).unwrap_or(j);
    if !s[k..].starts_with(b"..") || s[k..].starts_with(b"..!") {
        return None;
    }
    k += 2;
    k = m_number(s, k).unwrap_or(k);
    k = skip_space(s, k);
    (s.get(k) == Some(&b')')).then_some(k + 1)
}

fn m_string(s: &[u8], i: usize) -> Option<usize> {
    if s.get(i) != Some(&b'"') {
        return None;
    }
    let mut j = i + 1;
    loop {
        match *s.get(j)? {
            b'"' => return Some(j + 1),
            b'\\' => {
                let c = *s.get(j + 1)?;
                if c == b'\r' || c == b'\n' {
                    return None;
                }
                j += 2;
            }
            c if c < 0x20 => return None,
            _ => j += 1,
        }
    }
}

fn m_ident(s: &[u8], i: usize) -> Option<usize> {
    if !s.get(i)?.is_ascii_alphabetic() {
        return None;
    }
    let mut j = i + 1;
    while s.get(j).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_') {
        j += 1;
    }
    Some(j)
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let s = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
            continue;
        }
        if s[i..].starts_with(b"//") {
            while i < s.len() && s[i] != b'\n' && s[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if s[i..].starts_with(b"/*") {
            match src[i + 2..].find("*/") {
                Some(p) => i = i + 2 + p + 2,
                None => return Err("unterminated block comment".into()),
            }
            continue;
        }
        // (length, priority, token) — longest wins, then lowest priority index
        let mut cands: Vec<(usize, usize, Tok)> = Vec::new();
        for (p, kw) in KEYWORDS.iter().enumerate() {
            if s[i..].starts_with(kw.as_bytes()) {
                cands.push((kw.len(), 10 + p, Tok::Kw(kw)));
            }
        }
        if c == b'_' {
            cands.push((1, 30, Tok::Kw("_")));
        }
        if let Some(e) = m_wrapped_interval(s, i, "int") {
            cands.push((e - i, 31, Tok::IntInterval(src[i..e].to_string())));
        }
        if let Some(e) = m_wrapped_interval(s, i, "nonInt") {
            cands.push((e - i, 32, Tok::NonIntInterval(src[i..e].to_string())));
        }
        if let Some(e) = m_interval(s, i) {
            cands.push((e - i, 33, Tok::Interval(src[i..e].to_string())));
        }
        if let Some(e) = m_number(s, i) {
            cands.push((e - i, 37, Tok::Number(src[i..e].to_string())));
        }
        if let Some(e) = m_string(s, i) {
            cands.push((e - i, 38, Tok::Str(src[i..e].to_string())));
        }
        if let Some(e) = m_ident(s, i) {
            cands.push((e - i, 39, Tok::Ident(src[i..e].to_string())));
        }
        // implicit tokens come first in ANTLR's priority
        for p in PUNCT.iter().chain(PUNCT_SINGLE.iter()) {
            if s[i..].starts_with(p.as_bytes()) {
                cands.push((p.len(), 0, Tok::Punct(p)));
            }
        }
        let Some(best) = cands.into_iter().max_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1))) else {
            return Err(format!("unexpected character {:?} at {i}", c as char));
        };
        i += best.0;
        out.push(best.2);
    }
    out.push(Tok::Eof);
    Ok(out)
}

fn parse_number(text: &str) -> f64 {
    match text {
        "nan" => f64::NAN,
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        t => t.parse().unwrap_or(f64::NAN),
    }
}

fn parse_interval_parts(text: &str) -> (f64, f64, bool, bool) {
    let (mut min, mut max) = text.split_once("..").unwrap_or((text, ""));
    let mut min_excl = false;
    let mut max_excl = false;
    if let Some(m) = min.strip_suffix('!') {
        min = m;
        min_excl = true;
    }
    if let Some(m) = max.strip_prefix('!') {
        max = m;
        max_excl = true;
    }
    (
        parse_number(if min.is_empty() { "-inf" } else { min }),
        parse_number(if max.is_empty() { "inf" } else { max }),
        min_excl,
        max_excl,
    )
}

fn inner_interval(text: &str, prefix: &str) -> String {
    let t = text[prefix.len()..].trim();
    t[1..t.len() - 1].trim().to_string()
}

pub struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    no_struct: bool,
}

type R<T> = Result<T, String>;

impl Parser {
    fn new(src: &str) -> R<Self> {
        Ok(Self {
            toks: lex(src)?,
            pos: 0,
            no_struct: false,
        })
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos]
    }
    fn peek_at(&self, n: usize) -> &Tok {
        self.toks.get(self.pos + n).unwrap_or(&Tok::Eof)
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }
    fn is_p(&self, p: &str) -> bool {
        matches!(self.peek(), Tok::Punct(x) if *x == p)
    }
    fn is_kw(&self, k: &str) -> bool {
        matches!(self.peek(), Tok::Kw(x) if *x == k)
    }
    fn eat_p(&mut self, p: &str) -> bool {
        if self.is_p(p) {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect_p(&mut self, p: &str) -> R<()> {
        if self.eat_p(p) {
            Ok(())
        } else {
            Err(format!("expected '{p}', found {:?}", self.peek()))
        }
    }
    fn expect_kw(&mut self, k: &str) -> R<()> {
        if self.is_kw(k) {
            self.next();
            Ok(())
        } else {
            Err(format!("expected '{k}', found {:?}", self.peek()))
        }
    }
    fn ident(&mut self) -> R<String> {
        match self.next() {
            Tok::Ident(s) => Ok(s),
            t => Err(format!("expected identifier, found {t:?}")),
        }
    }

    /// name: Identifier ('::' (Identifier | and | or | not))*
    fn name(&mut self) -> R<String> {
        let mut n = self.ident()?;
        while self.is_p("::") {
            self.next();
            match self.next() {
                Tok::Ident(s) => n = format!("{n}::{s}"),
                Tok::Kw(k @ ("and" | "or" | "not")) => n = format!("{n}::{k}"),
                t => return Err(format!("expected identifier after '::', found {t:?}")),
            }
        }
        Ok(n)
    }

    fn assert_opt(&mut self) -> R<Option<Expr>> {
        if self.eat_p(":") {
            Ok(Some(self.expression()?))
        } else {
            Ok(None)
        }
    }

    // ---------- definitions ----------

    fn is_definition_start(&self) -> bool {
        self.is_kw("struct") || self.is_kw("def") || self.is_kw("let") || self.is_kw("enum")
    }

    fn definition(&mut self) -> R<Vec<Definition>> {
        if self.is_kw("struct") {
            self.next();
            let name = self.name()?;
            if self.eat_p(";") {
                return Ok(vec![Definition::Struct(Rc::new(StructDef { name, fields: vec![] }))]);
            }
            let fields = self.fields()?;
            return Ok(vec![Definition::Struct(Rc::new(StructDef { name, fields }))]);
        }
        if self.is_kw("def") {
            self.next();
            let name = self.name()?;
            let parameters = self.parameters()?;
            let assert = self.assert_opt()?.unwrap_or(Expr::Type(Type::Any));
            let value = if self.eat_p("=") {
                let e = self.expression()?;
                self.expect_p(";")?;
                e
            } else {
                self.scope_expression()?
            };
            return Ok(vec![Definition::Function(Rc::new(FunctionDef { name, parameters, assert, value }))]);
        }
        if self.is_kw("let") {
            self.next();
            let name = self.name()?;
            let assert = self.assert_opt()?.unwrap_or(Expr::Type(Type::Any));
            self.expect_p("=")?;
            let value = self.expression()?;
            self.expect_p(";")?;
            return Ok(vec![Definition::Variable(Rc::new(VariableDef { name, assert, value }))]);
        }
        if self.is_kw("enum") {
            self.next();
            let name = self.name()?;
            self.expect_p("{")?;
            let mut variants = Vec::new();
            while !self.is_p("}") {
                let v = self.ident()?;
                let fields = if self.is_p("{") { self.fields()? } else { vec![] };
                variants.push((v, fields));
                if !self.eat_p(",") {
                    break;
                }
            }
            self.expect_p("}")?;
            let mut defs = vec![Definition::Variable(Rc::new(VariableDef {
                name: name.clone(),
                assert: Expr::Type(Type::Any),
                value: Expr::Union(variants.iter().map(|(v, _)| Expr::Named(format!("{name}::{v}"))).collect()),
            }))];
            for (v, fields) in variants {
                defs.push(Definition::Struct(Rc::new(StructDef { name: format!("{name}::{v}"), fields })));
            }
            return Ok(defs);
        }
        Err(format!("expected definition, found {:?}", self.peek()))
    }

    /// fields: '{' (Identifier ':' expr (',' ...)* ','?)? '}'
    fn fields(&mut self) -> R<Vec<(String, Expr)>> {
        self.expect_p("{")?;
        let mut out = Vec::new();
        while !self.is_p("}") {
            let n = self.ident()?;
            self.expect_p(":")?;
            out.push((n, self.expression()?));
            if !self.eat_p(",") {
                break;
            }
        }
        self.expect_p("}")?;
        Ok(out)
    }

    fn parameters(&mut self) -> R<Vec<(String, Expr)>> {
        self.expect_p("(")?;
        let mut out = Vec::new();
        while !self.is_p(")") {
            let n = self.ident()?;
            self.expect_p(":")?;
            out.push((n, self.expression()?));
            if !self.eat_p(",") {
                break;
            }
        }
        self.expect_p(")")?;
        Ok(out)
    }

    fn intrinsic(&mut self) -> R<IntrinsicDecl> {
        self.expect_kw("intrinsic")?;
        self.expect_kw("def")?;
        let name = self.name()?;
        self.expect_p("(")?;
        let mut parameters = Vec::new();
        let mut var_args = None;
        while !self.is_p(")") {
            if self.eat_p("...") {
                let n = self.ident()?;
                self.expect_p(":")?;
                var_args = Some((n, self.expression()?));
                self.eat_p(",");
                break;
            }
            let n = self.ident()?;
            self.expect_p(":")?;
            parameters.push((n, self.expression()?));
            if !self.eat_p(",") {
                break;
            }
        }
        self.expect_p(")")?;
        let assert = self.assert_opt()?.unwrap_or(Expr::Type(Type::Any));
        self.expect_p(";")?;
        Ok(IntrinsicDecl { name, parameters, var_args, assert })
    }

    // ---------- expressions ----------

    fn scope_expression(&mut self) -> R<Expr> {
        self.expect_p("{")?;
        let saved = std::mem::replace(&mut self.no_struct, false);
        let mut defs = Vec::new();
        while self.is_definition_start() {
            defs.extend(self.definition()?);
        }
        let e = self.expression()?;
        self.no_struct = saved;
        self.expect_p("}")?;
        Ok(if defs.is_empty() { e } else { Expr::Scope(defs, Box::new(e)) })
    }

    pub fn expression(&mut self) -> R<Expr> {
        self.logical_or()
    }

    fn logical_or(&mut self) -> R<Expr> {
        let mut items = vec![self.logical_and()?];
        while self.is_kw("or") {
            self.next();
            items.push(self.logical_and()?);
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Call("bool::or".into(), items) })
    }

    fn logical_and(&mut self) -> R<Expr> {
        let mut items = vec![self.logical_not()?];
        while self.is_kw("and") {
            self.next();
            items.push(self.logical_not()?);
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Call("bool::and".into(), items) })
    }

    fn logical_not(&mut self) -> R<Expr> {
        let mut nots = 0;
        while self.is_kw("not") {
            self.next();
            nots += 1;
        }
        let mut e = self.comparison()?;
        for _ in 0..nots {
            e = Expr::Call("bool::not".into(), vec![e]);
        }
        Ok(e)
    }

    fn comparison(&mut self) -> R<Expr> {
        let lhs = self.union_expr()?;
        let f = match self.peek() {
            Tok::Punct("==") => "any::eq",
            Tok::Punct("!=") => "any::neq",
            Tok::Punct(">") => "number::gt",
            Tok::Punct(">=") => "number::gte",
            Tok::Punct("<") => "number::lt",
            Tok::Punct("<=") => "number::lte",
            _ => return Ok(lhs),
        };
        self.next();
        let rhs = self.union_expr()?;
        Ok(Expr::Call(f.into(), vec![lhs, rhs]))
    }

    fn union_expr(&mut self) -> R<Expr> {
        let mut items = vec![self.intersection_expr()?];
        while self.eat_p("|") {
            items.push(self.intersection_expr()?);
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Union(items) })
    }

    fn intersection_expr(&mut self) -> R<Expr> {
        let mut items = vec![self.additive()?];
        while self.eat_p("&") {
            items.push(self.additive()?);
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Intersection(items) })
    }

    fn additive(&mut self) -> R<Expr> {
        let mut items = vec![self.multiplicative()?];
        loop {
            if self.eat_p("+") {
                items.push(self.multiplicative()?);
            } else if self.eat_p("-") {
                let e = self.multiplicative()?;
                items.push(Expr::Call("number::neg".into(), vec![e]));
            } else {
                break;
            }
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Call("number::add".into(), items) })
    }

    fn multiplicative(&mut self) -> R<Expr> {
        let mut items = vec![self.negate()?];
        loop {
            if self.eat_p("*") {
                items.push(self.negate()?);
            } else if self.eat_p("/") {
                let e = self.negate()?;
                items.push(Expr::Call("number::rec".into(), vec![e]));
            } else {
                break;
            }
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Expr::Call("number::mul".into(), items) })
    }

    fn negate(&mut self) -> R<Expr> {
        let neg = self.eat_p("-");
        let base = self.field_access()?;
        if self.eat_p("**") {
            if neg {
                return Err("Negation cannot be applied to exponentiation. -a**b is not allowed.".into());
            }
            let exp = self.field_access()?;
            return Ok(Expr::Call("number::pow".into(), vec![base, exp]));
        }
        Ok(if neg { Expr::Call("number::neg".into(), vec![base]) } else { base })
    }

    fn field_access(&mut self) -> R<Expr> {
        let mut e = self.primary()?;
        while self.is_p(".") {
            self.next();
            let f = self.ident()?;
            e = Expr::FieldAccess(Box::new(e), f);
        }
        Ok(e)
    }

    fn primary(&mut self) -> R<Expr> {
        match self.peek().clone() {
            Tok::Str(s) => {
                self.next();
                let v: String = serde_json::from_str(&s).map_err(|e| format!("bad string {s}: {e}"))?;
                Ok(Expr::Type(Type::StrLit(Rc::from(v.as_str()))))
            }
            Tok::Number(n) => {
                self.next();
                Ok(Expr::Type(Type::NumLit(parse_number(&n))))
            }
            Tok::Interval(t) => {
                self.next();
                let (min, max, a, b) = parse_interval_parts(&t);
                let bounds = new_bounds(a, b);
                if bounds == EXCLUSIVE && min + 1.0 == max && is_int(min) {
                    return Ok(Expr::Type(Type::NonIntInterval { min, max }));
                }
                if !(min < max) {
                    return Err(format!("invalid interval {t}"));
                }
                Ok(Expr::Type(Type::Interval { min, max, bounds }))
            }
            Tok::IntInterval(t) => {
                self.next();
                let (min, max, ..) = parse_interval_parts(&inner_interval(&t, "int"));
                if !(min < max) {
                    return Err(format!("invalid interval {t}"));
                }
                Ok(Expr::Type(Type::IntInterval { min, max }))
            }
            Tok::NonIntInterval(t) => {
                self.next();
                let (min, max, ..) = parse_interval_parts(&inner_interval(&t, "nonInt"));
                Ok(Expr::Type(Type::NonIntInterval { min, max }))
            }
            Tok::Punct("(") => {
                self.next();
                let saved = std::mem::replace(&mut self.no_struct, false);
                let e = self.expression()?;
                self.no_struct = saved;
                self.expect_p(")")?;
                Ok(e)
            }
            Tok::Punct("{") => self.scope_expression(),
            Tok::Kw("match") => self.match_expression(),
            Tok::Kw("if") => self.if_expression(),
            Tok::Ident(_) => {
                let name = self.name()?;
                if self.is_p("(") {
                    self.next();
                    let saved = std::mem::replace(&mut self.no_struct, false);
                    let mut args = Vec::new();
                    while !self.is_p(")") {
                        args.push(self.expression()?);
                        if !self.eat_p(",") {
                            break;
                        }
                    }
                    self.no_struct = saved;
                    self.expect_p(")")?;
                    return Ok(Expr::Call(name, args));
                }
                if self.is_p("{") && !self.no_struct {
                    let save = self.pos;
                    match self.struct_body(&name) {
                        Ok(e) => return Ok(e),
                        Err(_) => self.pos = save,
                    }
                }
                Ok(match name.as_str() {
                    "any" => Expr::Type(Type::Any),
                    "never" => Expr::Type(Type::Never),
                    "number" => Expr::Type(Type::Number),
                    "string" => Expr::Type(Type::String),
                    _ => Expr::Named(name),
                })
            }
            t => Err(format!("unexpected token {t:?}")),
        }
    }

    fn struct_body(&mut self, name: &str) -> R<Expr> {
        self.expect_p("{")?;
        let saved = std::mem::replace(&mut self.no_struct, false);
        let mut spread = Vec::new();
        let mut fields = Vec::new();
        while self.is_p("...") {
            self.next();
            spread.push(self.expression()?);
            if !self.eat_p(",") {
                break;
            }
        }
        while let Tok::Ident(_) = self.peek() {
            let n = self.ident()?;
            let e = if self.eat_p(":") { self.expression()? } else { Expr::Named(n.clone()) };
            fields.push((n, e));
            if !self.eat_p(",") {
                break;
            }
        }
        self.no_struct = saved;
        self.expect_p("}")?;
        Ok(Expr::Struct { name: name.to_string(), spread, fields })
    }

    /// The head of `match`/`if`: struct expressions are tried first, like ANTLR's
    /// adaptive prediction, but only kept if a `{` follows.
    fn head_expression(&mut self) -> R<Expr> {
        let save = self.pos;
        if let Ok(e) = self.expression()
            && self.is_p("{")
        {
            return Ok(e);
        }
        self.pos = save;
        let saved = std::mem::replace(&mut self.no_struct, true);
        let e = self.expression();
        self.no_struct = saved;
        e
    }

    fn match_expression(&mut self) -> R<Expr> {
        self.expect_kw("match")?;
        let of = self.head_expression()?;
        self.expect_p("{")?;
        let saved = std::mem::replace(&mut self.no_struct, false);
        let mut arms = Vec::new();
        while !self.is_p("}") {
            let pattern = if self.is_kw("_") {
                self.next();
                Expr::Type(Type::Any)
            } else {
                self.expression()?
            };
            let binding = if self.is_kw("as") {
                self.next();
                Some(self.ident()?)
            } else {
                None
            };
            self.expect_p("=>")?;
            let to = self.expression()?;
            arms.push(MatchArm { pattern, binding, to });
            if !self.eat_p(",") {
                break;
            }
        }
        self.no_struct = saved;
        self.expect_p("}")?;

        // implicit narrowing of a matched variable
        if let Expr::Named(name) = &of {
            let is_ident = !name.contains("::");
            for arm in arms.iter_mut() {
                if arm.binding.as_deref() == Some(name.as_str()) {
                    continue;
                }
                if arm.binding.is_none() && is_ident {
                    arm.binding = Some(name.clone());
                } else {
                    let temp = "__temp".to_string();
                    let mut defs = vec![Definition::variable(name, Expr::Named(temp.clone()))];
                    if let Some(b) = &arm.binding {
                        defs.push(Definition::variable(b, Expr::Named(temp.clone())));
                    }
                    let to = std::mem::replace(&mut arm.to, Expr::Type(Type::Never));
                    arm.to = Expr::Scope(defs, Box::new(to));
                    arm.binding = Some(temp);
                }
            }
        }
        Ok(Expr::Match(Box::new(of), arms))
    }

    fn if_expression(&mut self) -> R<Expr> {
        self.expect_kw("if")?;
        let cond = self.head_expression()?;
        let t = self.scope_expression()?;
        self.expect_kw("else")?;
        let f = if self.is_kw("if") { self.if_expression()? } else { self.scope_expression()? };
        let (tt, ff) = super::bool_types();
        Ok(Expr::Match(
            Box::new(cond),
            vec![
                MatchArm { pattern: Expr::Type(tt), binding: None, to: t },
                MatchArm { pattern: Expr::Type(ff), binding: None, to: f },
            ],
        ))
    }
}

/// expressionDocument: definition* expression EOF
pub fn parse_expression(src: &str) -> R<Expr> {
    let mut p = Parser::new(src)?;
    let mut defs = Vec::new();
    while p.is_definition_start() {
        defs.extend(p.definition()?);
    }
    let e = p.expression()?;
    if *p.peek() != Tok::Eof {
        return Err(format!("unexpected {:?} after expression in {src:?}", p.peek()));
    }
    Ok(if defs.is_empty() { e } else { Expr::Scope(defs, Box::new(e)) })
}

/// definitionDocument: (definition | declaration)* EOF
pub fn parse_definitions(src: &str) -> R<Vec<TopLevel>> {
    let mut p = Parser::new(src)?;
    let mut out = Vec::new();
    loop {
        if *p.peek() == Tok::Eof {
            break;
        }
        if p.is_kw("intrinsic") {
            out.push(TopLevel::Intrinsic(p.intrinsic()?));
        } else {
            out.extend(p.definition()?.into_iter().map(TopLevel::Definition));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_intervals_and_numbers() {
        let t = lex("0..1 int(0..) -inf..0 1.5 a - 1 ...x").unwrap();
        assert_eq!(t[0], Tok::Interval("0..1".into()));
        assert_eq!(t[1], Tok::IntInterval("int(0..)".into()));
        assert_eq!(t[2], Tok::Interval("-inf..0".into()));
        assert_eq!(t[3], Tok::Number("1.5".into()));
        assert_eq!(t[5], Tok::Punct("-"));
        assert_eq!(t[7], Tok::Punct("..."));
    }

    #[test]
    fn parses_match_and_struct() {
        let e = parse_expression("match a { Image { width: 1.. } => 1, _ => 2 }").unwrap();
        assert!(matches!(e, Expr::Match(..)));
        let e = parse_expression("if x { 1 } else { 2 }").unwrap();
        assert!(matches!(e, Expr::Match(..)));
    }
}
