//! GPU memory for `/system-usage` (AMD/Intel via sysfs on Linux).

/// (used, total) bytes per GPU that reports VRAM.
pub fn vram_usage() -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    #[cfg(target_os = "linux")]
    {
        let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<u64>().ok());
        let mut seen = std::collections::HashSet::new();
        if let Ok(dir) = std::fs::read_dir("/sys/class/drm") {
            let mut cards: Vec<_> = dir.flatten().map(|e| e.path()).collect();
            cards.sort();
            for card in cards {
                let name = card.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let dev = card.join("device");
                let Ok(real) = std::fs::canonicalize(&dev) else { continue };
                if !seen.insert(real) {
                    continue;
                }
                if let (Some(total), Some(used)) = (read(dev.join("mem_info_vram_total")), read(dev.join("mem_info_vram_used"))) {
                    if total > 0 {
                        out.push((used, total));
                    }
                }
            }
        }
    }
    out
}
