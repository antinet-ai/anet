//! Where a model keeps its drafter: planned from its header with the model,
//! loaded once the model's context and prefix store exist, and freed or
//! left out without stopping the model (specs/0174, DRM-23 to DRM-25).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anet_lm::context::LmContext;
use anet_trust::{Sha256Digest, VerifiedDrafter};
use tracing::{info, warn};

use crate::drafter::{DrafterModel, RunningDrafter};
use crate::drafter_fit::{drafter_kind, kind_by_name, DrafterKind};
use crate::drafter_plan::{DrafterLeftOut, DrafterSetting, PlannedDrafter};
use crate::errors::{InitWorkerError, LoadModelError};
use crate::llm::{self, Model, ModelFiles};
use crate::measure::MeasureError;

/// Why a drafter that was loaded is there no longer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DrafterFreed {
    #[error("it made nobody's answers faster")]
    HelpedNobody,
    #[error("it failed for several answers in a row")]
    FailedRepeatedly,
    #[error("another model needed its memory")]
    RoomForAnotherModel,
}

impl DrafterFreed {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HelpedNobody => "helped_nobody",
            Self::FailedRepeatedly => "failed_repeatedly",
            Self::RoomForAnotherModel => "room_for_another_model",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrafterState {
    /// It is loaded with the model's first chat context.
    Waiting,
    Loaded,
    LeftOut(DrafterLeftOut),
    Freed(DrafterFreed),
}

impl DrafterState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Waiting => "waits_for_a_context",
            Self::Loaded => "loaded",
            Self::LeftOut(_) => "left_out",
            Self::Freed(_) => "freed",
        }
    }
}

/// The drafter of a model's bundle and what became of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterReport {
    pub digest: Sha256Digest,
    /// As [`crate::drafter_fit::DrafterKind::as_str`] names it.
    pub kind: &'static str,
    /// The tokens of a block, for a drafter that drafts blocks.
    pub block_size: Option<u32>,
    pub state: DrafterState,
}

impl DrafterReport {
    fn of(digest: Sha256Digest, kind: &DrafterKind, state: DrafterState) -> Self {
        Self {
            digest,
            kind: kind.as_str(),
            block_size: kind.block_size(),
            state,
        }
    }

    /// Of a drafter that could not be measured, as its header names it.
    fn of_unmeasured(file: &VerifiedDrafter, state: DrafterState) -> Result<Self, LoadModelError> {
        let header = llm::read_drafter_header(file)?;
        let (kind, block_size) = kind_by_name(&header)?;
        Ok(Self {
            digest: file.digest(),
            kind,
            block_size,
            state,
        })
    }

    /// The report for a model whose drafter is never read here, for
    /// `reason`; `None` for a bundle without one. A drafter that cannot
    /// draft for the model is refused all the same.
    pub fn left_out_of(
        files: &dyn ModelFiles,
        reason: DrafterLeftOut,
    ) -> Result<Option<Self>, LoadModelError> {
        let Some(file) = files.drafter() else {
            return Ok(None);
        };
        let state = DrafterState::LeftOut(reason);
        let kind = drafter_kind(&llm::read_header(files)?, &llm::read_drafter_header(file)?)
            .map_err(LoadModelError::from);
        match kind {
            Ok(kind) => Ok(Some(Self::of(file.digest(), &kind, state))),
            Err(error) if error.not_measured().is_some() => {
                Self::of_unmeasured(file, state).map(Some)
            }
            Err(error) => Err(error),
        }
    }
}

#[derive(Debug, Default)]
enum Held {
    #[default]
    Nothing,
    Planned(PlannedDrafter),
    Loaded(Arc<DrafterModel>),
}

#[derive(Debug, Default)]
struct Slot {
    held: Held,
    report: Option<DrafterReport>,
}

impl Slot {
    fn set_state(&mut self, state: DrafterState) {
        if let Some(report) = &mut self.report {
            report.state = state;
        }
    }

    fn leave_out(&mut self, reason: DrafterLeftOut) {
        info!("The model goes on without its drafter: {reason}");
        self.held = Held::Nothing;
        self.set_state(DrafterState::LeftOut(reason));
    }
}

#[derive(Debug, Default)]
struct SharedSlot {
    slot: Mutex<Slot>,
    /// What the budget gets back once a loaded drafter is freed. It stands
    /// beside the lock, which is held while a drafter loads.
    held_bytes: AtomicU64,
}

/// The clones share one slot, so whoever frees the drafter frees its
/// weights.
#[derive(Debug, Clone, Default)]
pub(crate) struct DrafterSlot(Arc<SharedSlot>);

impl DrafterSlot {
    /// For the drafter in `file`, which could not be measured for `error`.
    /// The model goes on without it.
    pub(crate) fn without_measurement(
        file: &VerifiedDrafter,
        error: &MeasureError,
    ) -> Result<Self, LoadModelError> {
        info!("The model goes on without its drafter: {error}");
        let reason = DrafterLeftOut::NotStarted(error.to_string());
        let report = DrafterReport::of_unmeasured(file, DrafterState::LeftOut(reason))?;
        Ok(Self(Arc::new(SharedSlot {
            slot: Mutex::new(Slot {
                held: Held::Nothing,
                report: Some(report),
            }),
            held_bytes: AtomicU64::new(0),
        })))
    }

    pub(crate) fn holding(drafter: PlannedDrafter) -> Self {
        let digest = drafter.file.digest();
        let report = DrafterReport::of(digest, &drafter.plan.kind, DrafterState::Waiting);
        Self(Arc::new(SharedSlot {
            slot: Mutex::new(Slot {
                held: Held::Planned(drafter),
                report: Some(report),
            }),
            held_bytes: AtomicU64::new(0),
        }))
    }

    pub(crate) fn loaded(&self) -> Option<Arc<DrafterModel>> {
        match &self.lock().held {
            Held::Loaded(drafter) => Some(Arc::clone(drafter)),
            Held::Nothing | Held::Planned(_) => None,
        }
    }

    /// What a loaded drafter holds of the budget with its context; 0 once
    /// it is free. It never waits.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.0.held_bytes.load(Ordering::Acquire)
    }

    pub(crate) fn report(&self) -> Option<DrafterReport> {
        self.lock().report.clone()
    }

    /// The tokens a target must be able to take back for a block of the
    /// drafter that is or will be loaded.
    pub(crate) fn block_size(&self) -> Option<u32> {
        match &self.lock().held {
            Held::Planned(drafter) => drafter.plan.kind.block_size(),
            Held::Loaded(drafter) => drafter.block_size(),
            Held::Nothing => None,
        }
    }

    /// Leaves out a drafter that is not wanted, or does not fit beside the
    /// target's context and prefix store, which are not made yet and
    /// reserve `not_yet_reserved` bytes.
    pub(crate) fn decide(&self, setting: &DrafterSetting, free_bytes: u64, not_yet_reserved: u64) {
        let mut slot = self.lock();
        if let Held::Planned(drafter) = &slot.held {
            let has_room = drafter
                .plan
                .check_room(setting, free_bytes, not_yet_reserved);
            if let Err(reason) = has_room {
                slot.leave_out(reason);
            }
        }
    }

    /// Leaves out the drafter for `reason`, unless it is loaded already.
    pub(crate) fn leave_out(&self, reason: DrafterLeftOut) {
        let mut slot = self.lock();
        if matches!(slot.held, Held::Planned(_)) {
            slot.leave_out(reason);
        }
    }

    /// The drafter running beside the target's context, its weights loaded
    /// now where they were not. `None` where there is none or it could not
    /// be started, which never stops the target. A file that changed since
    /// it was verified does (specs/0137, CVL-3).
    pub(crate) fn start(
        &self,
        target: &Model,
        context: &LmContext<'_>,
        setting: &DrafterSetting,
    ) -> Result<Option<RunningDrafter>, InitWorkerError> {
        if let Some(reason) = setting.rules_out_a_drafter() {
            self.leave_out(reason);
            return Ok(None);
        }
        let mut slot = self.lock();
        let drafter = match std::mem::take(&mut slot.held) {
            Held::Nothing => return Ok(None),
            Held::Loaded(drafter) => drafter,
            Held::Planned(planned) => {
                let loaded = match planned.plan.check_card(setting) {
                    Ok(()) => {
                        DrafterModel::load(planned, target.budget()).map_err(DrafterLoadError::from)
                    }
                    Err(reason) => Err(DrafterLoadError::LeftOut(reason)),
                };
                match loaded {
                    Ok(drafter) => Arc::new(drafter),
                    Err(DrafterLoadError::LeftOut(reason)) => {
                        slot.leave_out(reason);
                        return Ok(None);
                    }
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    Err(DrafterLoadError::Refused(refusal)) => {
                        return Err(InitWorkerError::DrafterRefused(Box::new(refusal)));
                    }
                }
            }
        };
        match drafter.start(context, target, setting) {
            Ok(running) => {
                slot.held = Held::Loaded(drafter);
                self.0
                    .held_bytes
                    .store(running.held_bytes(), Ordering::Release);
                slot.set_state(DrafterState::Loaded);
                Ok(Some(running))
            }
            Err(error) => {
                warn!("The drafter could not start: {error}");
                drop(drafter);
                slot.leave_out(error.into());
                Ok(None)
            }
        }
    }

    pub(crate) fn free(&self, reason: DrafterFreed) {
        let freed = {
            let mut slot = self.lock();
            if !matches!(slot.held, Held::Loaded(_)) {
                return;
            }
            slot.set_state(DrafterState::Freed(reason));
            std::mem::take(&mut slot.held)
        };
        // Letting go of the weights can take long on a busy machine, and a
        // status request that waited for it would hold up every new answer.
        drop(freed);
        self.0.held_bytes.store(0, Ordering::Release);
    }

    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.0.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Why the weights of a drafter were not loaded.
#[derive(Debug)]
pub(crate) enum DrafterLoadError {
    LeftOut(DrafterLeftOut),
    /// Its file is not what was verified. Only a file read in checked chunks
    /// can be found changed.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    Refused(LoadModelError),
}

impl From<LoadModelError> for DrafterLoadError {
    fn from(error: LoadModelError) -> Self {
        match error {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            LoadModelError::DrafterChangedAfterVerification(_) => Self::Refused(error),
            other => Self::LeftOut(other.into()),
        }
    }
}
