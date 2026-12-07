//! Navi expressions and definitions (port of `expression.ts`, `declaration.ts`).

use super::types::Type;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub enum Expr {
    Type(Type),
    Union(Vec<Expr>),
    Intersection(Vec<Expr>),
    Named(String),
    Struct {
        name: String,
        spread: Vec<Expr>,
        fields: Vec<(String, Expr)>,
    },
    FieldAccess(Box<Expr>, String),
    Call(String, Vec<Expr>),
    Match(Box<Expr>, Vec<MatchArm>),
    Scope(Vec<Definition>, Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct MatchArm {
    pub pattern: Expr,
    pub binding: Option<String>,
    pub to: Expr,
}

#[derive(Debug)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<(String, Expr)>,
}

#[derive(Debug)]
pub struct FunctionDef {
    pub name: String,
    pub parameters: Vec<(String, Expr)>,
    pub assert: Expr,
    pub value: Expr,
}

#[derive(Debug)]
pub struct VariableDef {
    pub name: String,
    pub assert: Expr,
    pub value: Expr,
}

#[derive(Debug)]
pub struct IntrinsicDecl {
    pub name: String,
    pub parameters: Vec<(String, Expr)>,
    pub var_args: Option<(String, Expr)>,
    pub assert: Expr,
}

#[derive(Debug, Clone)]
pub enum Definition {
    Struct(Rc<StructDef>),
    Function(Rc<FunctionDef>),
    Variable(Rc<VariableDef>),
}

impl Definition {
    pub fn name(&self) -> &str {
        match self {
            Definition::Struct(d) => &d.name,
            Definition::Function(d) => &d.name,
            Definition::Variable(d) => &d.name,
        }
    }
    pub fn variable(name: &str, value: Expr) -> Self {
        Definition::Variable(Rc::new(VariableDef {
            name: name.to_string(),
            assert: Expr::Type(Type::Any),
            value,
        }))
    }
}

pub enum TopLevel {
    Definition(Definition),
    Intrinsic(IntrinsicDecl),
}

fn bracket(e: &Expr) -> String {
    match e {
        Expr::Union(_) | Expr::Intersection(_) => format!("({e})"),
        _ => e.to_string(),
    }
}

impl std::fmt::Display for Expr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Expr::Type(t) => write!(f, "{t}"),
            Expr::Union(items) => {
                let v: Vec<String> = items.iter().map(bracket).collect();
                write!(f, "{}", v.join(" | "))
            }
            Expr::Intersection(items) => {
                let v: Vec<String> = items.iter().map(bracket).collect();
                write!(f, "{}", v.join(" & "))
            }
            Expr::Named(n) => write!(f, "{n}"),
            Expr::Struct { name, spread, fields } => {
                let mut parts: Vec<String> = spread.iter().map(|s| format!("...{s}")).collect();
                parts.extend(fields.iter().map(|(n, e)| format!("{n}: {e}")));
                write!(f, "{name} {{ {} }}", parts.join(", "))
            }
            Expr::FieldAccess(of, field) => write!(f, "{}.{field}", bracket(of)),
            Expr::Call(name, args) => {
                let v: Vec<String> = args.iter().map(|a| a.to_string()).collect();
                write!(f, "{name}({})", v.join(", "))
            }
            Expr::Match(of, arms) => {
                let v: Vec<String> = arms
                    .iter()
                    .map(|a| {
                        let p = if matches!(a.pattern, Expr::Type(Type::Any)) { "_".to_string() } else { a.pattern.to_string() };
                        match &a.binding {
                            Some(b) => format!("{p} as {b} => {}", a.to),
                            None => format!("{p} => {}", a.to),
                        }
                    })
                    .collect();
                write!(f, "match {of} {{ {} }}", v.join(", "))
            }
            Expr::Scope(_, e) => write!(f, "{{ ... {e} }}"),
        }
    }
}
