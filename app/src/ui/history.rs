//! Undo/redo of chain snapshots (`HistoryProvider.tsx`).

use crate::chain::Chain;
use std::time::Instant;

const LIMIT: usize = 100;

#[derive(Default)]
pub struct History {
    past: Vec<Chain>,
    current: Option<Chain>,
    future: Vec<Chain>,
    /// Edits of the same input within a short time merge into one step.
    merge: Option<(String, Instant)>,
}

impl History {
    pub fn reset(&mut self, c: &Chain) {
        self.past.clear();
        self.future.clear();
        self.current = Some(c.clone());
        self.merge = None;
    }

    pub fn push(&mut self, c: &Chain) {
        self.push_keyed(c, None);
    }

    pub fn push_keyed(&mut self, c: &Chain, key: Option<String>) {
        let now = Instant::now();
        let merge = matches!((&key, &self.merge), (Some(k), Some((m, t))) if k == m && now.duration_since(*t).as_millis() < 1500);
        if !merge && let Some(cur) = self.current.take() {
            self.past.push(cur);
            if self.past.len() > LIMIT {
                self.past.remove(0);
            }
        }
        self.current = Some(c.clone());
        self.future.clear();
        self.merge = key.map(|k| (k, now));
    }

    pub fn undo(&mut self) -> Option<Chain> {
        let prev = self.past.pop()?;
        if let Some(cur) = self.current.replace(prev.clone()) {
            self.future.push(cur);
        }
        self.merge = None;
        Some(prev)
    }

    pub fn redo(&mut self) -> Option<Chain> {
        let next = self.future.pop()?;
        if let Some(cur) = self.current.replace(next.clone()) {
            self.past.push(cur);
        }
        self.merge = None;
        Some(next)
    }
}
