//! The rows of the tables as they stand after the search, the kind shown
//! and the order (TSC-8), and what the catalog says of each model's fit
//! (TSC-11).

use super::{Sort, State, StoredModel, View};

/// What the state column of the models table says (TSC-4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowState {
    NotLoaded,
    Answering(u64),
    Pinned,
    /// Loaded and idle for this many seconds.
    Idle(u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRow {
    pub name: String,
    pub kind: String,
    pub bytes: u64,
    pub state: RowState,
}

/// Whether a catalog model fits this machine (TSC-11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogFit {
    /// The store holds it already.
    Here,
    Now,
    /// Once these loaded models are unloaded.
    AfterAnUnload(Vec<String>),
    No,
    /// A site exists and its service does not say what its memory is.
    NotJudged,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogRow {
    pub name: String,
    pub store_name: String,
    pub bytes: u64,
    /// What a load takes: measured for a model that is here; for one that
    /// is not, its size, which it takes at the least. Its pull judges it
    /// from its header before a weight is fetched (specs/0191).
    pub needs_bytes: u64,
    pub fit: CatalogFit,
}

impl State {
    fn matches_search(&self, name: &str, kind: &str) -> bool {
        let wanted = self.search.to_lowercase();
        wanted.is_empty()
            || name.to_lowercase().contains(&wanted)
            || kind.to_lowercase().contains(&wanted)
    }

    /// The kinds of the models in the store, in order, for `f`.
    pub fn kinds(&self) -> Vec<String> {
        let mut kinds: Vec<String> = self.models.iter().map(|model| model.kind.clone()).collect();
        kinds.sort();
        kinds.dedup();
        kinds
    }

    fn row_of(&self, model: &StoredModel) -> ModelRow {
        let state = match self.loaded(&model.name) {
            None => RowState::NotLoaded,
            Some(loaded) if loaded.in_flight > 0 => RowState::Answering(loaded.in_flight),
            Some(loaded) if loaded.pinned => RowState::Pinned,
            Some(loaded) => RowState::Idle(loaded.idle_seconds),
        };
        ModelRow {
            name: model.name.clone(),
            kind: model.kind.clone(),
            bytes: model.bytes,
            state,
        }
    }

    pub fn model_rows(&self) -> Vec<ModelRow> {
        let mut rows: Vec<ModelRow> = self
            .models
            .iter()
            .filter(|model| {
                self.kind_shown
                    .as_ref()
                    .is_none_or(|kind| *kind == model.kind)
                    && self.matches_search(&model.name, &model.kind)
            })
            .map(|model| self.row_of(model))
            .collect();
        match self.sort {
            Sort::Name => rows.sort_by(|a, b| a.name.cmp(&b.name)),
            Sort::Size => rows.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.name.cmp(&b.name))),
            Sort::LastUsed => rows.sort_by(|a, b| {
                last_used_rank(&a.state)
                    .cmp(&last_used_rank(&b.state))
                    .then(a.name.cmp(&b.name))
            }),
        }
        rows
    }

    pub fn catalog_rows(&self) -> Vec<CatalogRow> {
        self.catalog
            .iter()
            .filter(|model| self.matches_search(&model.name, ""))
            .map(|model| {
                let stored = self.stored(&model.store_name);
                let needs_bytes = stored
                    .and_then(|stored| stored.needs_bytes)
                    .unwrap_or(model.bytes);
                let fit = match stored {
                    Some(_) => CatalogFit::Here,
                    None => self.fit_of(needs_bytes),
                };
                CatalogRow {
                    name: model.name.clone(),
                    store_name: model.store_name.clone(),
                    bytes: model.bytes,
                    needs_bytes,
                    fit,
                }
            })
            .collect()
    }

    /// Whether a load of `needs_bytes` fits: now, or once idle models that
    /// are not pinned are unloaded, the largest first, or not at all.
    fn fit_of(&self, needs_bytes: u64) -> CatalogFit {
        let Some((budget, mut free)) = self.memory_for_loads() else {
            return CatalogFit::NotJudged;
        };
        if needs_bytes > budget {
            return CatalogFit::No;
        }
        if needs_bytes <= free {
            return CatalogFit::Now;
        }
        let mut idle: Vec<_> = self
            .status
            .loaded
            .iter()
            .filter(|model| model.in_flight == 0 && !model.pinned)
            .collect();
        idle.sort_by_key(|model| std::cmp::Reverse(model.reserved_bytes));
        let mut unloaded = Vec::new();
        for model in idle {
            free = free.saturating_add(model.reserved_bytes);
            unloaded.push(model.name.clone());
            if needs_bytes <= free {
                return CatalogFit::AfterAnUnload(unloaded);
            }
        }
        CatalogFit::No
    }

    /// How many rows the table in view has.
    pub fn row_count(&self) -> usize {
        match self.view {
            View::Models => self.model_rows().len(),
            View::Catalog => self.catalog_rows().len(),
            View::Connections => self.connections.len(),
        }
    }

    pub fn selected_model(&self) -> Option<ModelRow> {
        match self.view {
            View::Models => self.model_rows().into_iter().nth(self.selected),
            View::Catalog | View::Connections => None,
        }
    }

    pub fn selected_catalog(&self) -> Option<CatalogRow> {
        match self.view {
            View::Catalog => self.catalog_rows().into_iter().nth(self.selected),
            View::Models | View::Connections => None,
        }
    }
}

/// Models in use first, then the one used last, and those not loaded at
/// the end.
fn last_used_rank(state: &RowState) -> (u8, u64) {
    match state {
        RowState::Answering(_) => (0, 0),
        RowState::Idle(seconds) => (1, *seconds),
        RowState::Pinned => (2, 0),
        RowState::NotLoaded => (3, 0),
    }
}
