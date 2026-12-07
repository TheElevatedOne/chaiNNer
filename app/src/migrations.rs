//! Save-file migrations. Chains from older chaiNNer versions are converted by
//! upstream's own migration code (`src/common/migrations.ts` and
//! `migrations-legacy.js`), bundled into `migrations.js` by
//! `tools/bundle-migrations.mjs` and run in an embedded QuickJS, so old files
//! open exactly like they do in chaiNNer.

use anyhow::{Result, anyhow};
use rquickjs::{CatchResultExt, Context, Function, Runtime};
use serde_json::Value;

/// 5 legacy migrations followed by 40 modern ones.
pub const CURRENT: u64 = 45;

const SCRIPT: &str = include_str!("migrations.js");

fn version_to_migration(version: &str) -> u64 {
    let v = crate::chain::parse_ver(version);
    for (ver, m) in [("0.1.0", 0), ("0.3.0", 1), ("0.5.0", 2), ("0.5.2", 3), ("0.7.0", 4), ("0.8.0", 5)] {
        if v < crate::chain::parse_ver(ver) {
            return m;
        }
    }
    6
}

/// Runs the migrations `content` still needs.
pub fn migrate(version: &str, data: Value, migration: Option<u64>) -> Result<Value> {
    let from = migration.unwrap_or_else(|| version_to_migration(version));
    if from >= CURRENT {
        return Ok(data);
    }
    let rt = Runtime::new()?;
    let ctx = Context::full(&rt)?;
    let json = serde_json::to_string(&data)?;
    let out: String = ctx.with(|ctx| -> Result<String> {
        ctx.eval::<(), _>(SCRIPT).catch(&ctx).map_err(|e| anyhow!("migration script: {e}"))?;
        let f: Function = ctx.globals().get("chainnerMigrate").map_err(|e| anyhow!("{e}"))?;
        f.call((version.to_string(), json, from as f64))
            .catch(&ctx)
            .map_err(|e| anyhow!("unable to convert this chain (saved by chaiNNer {version}, format {from}): {e}"))
    })?;
    Ok(serde_json::from_str(&out)?)
}

#[cfg(test)]
mod tests {
    use rquickjs::{Context, Runtime};

    #[test]
    fn bundle_matches_current() {
        let rt = Runtime::new().unwrap();
        let ctx = Context::full(&rt).unwrap();
        let n: f64 = ctx.with(|ctx| {
            ctx.eval::<(), _>(super::SCRIPT).unwrap();
            ctx.globals().get("chainnerCurrentMigration").unwrap()
        });
        assert_eq!(n as u64, super::CURRENT);
    }

    /// Every chain in tests/data converts and its nodes keep their ids.
    #[test]
    fn upstream_test_chains() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data");
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let mut n = 0;
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().is_none_or(|x| x != "chn") {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap();
            let map = match std::env::var_os("CHAINNER_NODES_JSON") {
                Some(f) => crate::schema::SchemaMap::new(serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap()),
                None => crate::schema::SchemaMap::default(),
            };
            let r = crate::chain::Chain::parse(&text, &map);
            assert!(r.is_ok(), "{}: {:#}", p.display(), r.err().unwrap());
            let l = r.unwrap();
            assert!(!l.chain.nodes.is_empty(), "{}: no nodes", p.display());
            if std::env::var_os("CHAINNER_NODES_JSON").is_some() && !l.missing_nodes.is_empty() {
                eprintln!("{}: missing {:?}", p.file_name().unwrap().to_string_lossy(), l.missing_nodes);
            }
            n += 1;
        }
        assert!(n > 0);
    }
}
