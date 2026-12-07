//! Navi, chaiNNer's type system: a Rust port of chaiNNer-org/Navi.

pub mod builtin;
pub mod chainner;
pub mod expr;
pub mod intersection;
pub mod parse;
pub mod scope;
pub mod types;
pub mod union;
pub mod without;

pub use expr::Expr;
pub use intersection::{intersect, intersect2, is_disjoint_with};
pub use scope::{Scope, ScopeBuilder, evaluate};
pub use types::Type;
pub use union::{union, union2};
pub use without::{is_subset_of, without};

use std::rc::Rc;
use types::StructDescriptor;

const GLOBAL_NAVI: &str = include_str!("global.navi");

thread_local! {
    static BOOL_DESCS: (Rc<StructDescriptor>, Rc<StructDescriptor>) =
        (StructDescriptor::new("true", vec![]), StructDescriptor::new("false", vec![]));
    static GLOBAL: Rc<Scope> = create_global_scope();
}

/// The `true` and `false` struct instances.
pub fn bool_types() -> (Type, Type) {
    BOOL_DESCS.with(|(t, f)| (t.default_instance(), f.default_instance()))
}

pub fn bool_type() -> Type {
    let (t, f) = bool_types();
    union(&[t, f])
}

fn create_global_scope() -> Rc<Scope> {
    let mut b = ScopeBuilder::new("Global scope", None);
    b.add_variable("any", Type::Any).unwrap();
    b.add_variable("never", Type::Never).unwrap();
    b.add_variable("number", Type::Number).unwrap();
    b.add_variable("string", Type::String).unwrap();
    b.add_variable("anyStruct", Type::Struct).unwrap();
    for item in parse::parse_definitions(GLOBAL_NAVI).expect("global.navi") {
        match item {
            expr::TopLevel::Definition(d) => b.add(d).unwrap(),
            expr::TopLevel::Intrinsic(decl) => {
                let f = builtin::intrinsic(&decl.name).unwrap_or_else(|| panic!("unknown intrinsic {}", decl.name));
                b.add_intrinsic(decl, f).unwrap();
            }
        }
    }
    BOOL_DESCS.with(|(t, f)| {
        b.add_descriptor(t.clone());
        b.add_descriptor(f.clone());
    });
    b.create()
}

pub fn global_scope() -> Rc<Scope> {
    GLOBAL.with(Rc::clone)
}

/// Parses and evaluates Navi source in the given scope.
pub fn eval_str(src: &str, scope: &Rc<Scope>) -> Result<Type, String> {
    evaluate(&parse::parse_expression(src)?, scope)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> String {
        eval_str(s, &chainner::chainner_scope()).unwrap().to_string()
    }

    #[test]
    fn arithmetic() {
        assert_eq!(ev("1 + 2"), "3");
        assert_eq!(ev("int(1..) * 2"), "int(2..inf)");
        assert_eq!(ev("0.1 + 0.2"), "0.3");
        assert_eq!(ev("min(3, 5)"), "3");
        assert_eq!(ev("uint + 1"), "int(1..inf)");
        assert_eq!(ev("round(2.5)"), "3");
        assert_eq!(ev("10 / 4"), "2.5");
        assert_eq!(ev("number::mod(7, 3)"), "1");
        assert_eq!(ev("number::mod(int(0..), 4)"), "int(0..3)");
    }

    #[test]
    fn sets() {
        assert_eq!(ev("1 | 2 | 3"), "int(1..3)");
        assert_eq!(ev("string & \"a\""), "\"a\"");
        assert_eq!(ev("number & 0..1"), "0..1");
        assert_eq!(ev("bool"), "false | true");
        assert_eq!(ev("not true"), "false");
        assert_eq!(ev("1 == 1"), "true");
        assert_eq!(ev("int(1..3) > 2"), "false | true");
    }

    #[test]
    fn structs_and_match() {
        assert_eq!(ev("Image { width: 4 }.width"), "4");
        assert_eq!(
            ev("convenientUpscale(PyTorchModel { scale: 4, inputChannels: 3, outputChannels: 3 }, Image { width: 10, height: 20, channels: 3 })"),
            "Image { width: 40, height: 80, channels: 3 }"
        );
        assert_eq!(ev("match 5 { int(0..3) => \"low\", _ => \"high\" }"), "\"high\"");
        assert_eq!(ev("string::concat(\"a\", toString(5))"), "\"a5\"");
        assert_eq!(ev("padStart(\"7\", 3, \"0\")"), "\"007\"");
        assert_eq!(ev("splitFilePath(\"/a/b.png\").ext"), "\".png\"");
        assert_eq!(ev("regexReplace(\"abc\", \"b\", \"x\", inf)"), "\"axc\"");
        assert_eq!(ev("formatPattern(\"{1}-{2}\", \"a\", \"b\")"), "\"a-b\"");
    }
}
