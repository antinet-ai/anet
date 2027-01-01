//! What a language model needs of the engine's memory on this site, judged
//! from its header in one place for the listing, the load and the check of a
//! model that is pulled or was (specs/0160, POL-6; specs/0191, MSR-13).

use anet_catalog::MachineKind;
use anet_explain::CacheReport;
use anet_explain::cache_decision::{CacheNeeds, CacheRequest, decide_on_cpu, needs_on_cpu};
pub use anet_explain::drafter_plan::DrafterLeftOut;
use anet_explain::drafter_plan::{DraftedModel, DrafterPlace, no_drafter_beside};
use anet_explain::errors::{LoadModelError, MemoryError};
use anet_explain::llm::verified_chunk_stream_bytes_for;
use anet_explain::measure::WeightsPlace;
use anet_explain::memory::precision::{
    CPU_BACKEND, CachePrecision, ModelKind, may_be_eight_bit, need_for_full_precision,
};
use anet_explain::memory::{
    CacheChoice, ContextUse, CpuLoad, CpuWeights, GpuTraits, HeaderFacts, LoadReservation,
    ModelShape, PrecisionReason, RepackCpu, ServingContext, WeightFiles, gpu_model_reservation,
    gpu_traits, plan_serving_contexts, whole_card,
};
use anet_gguf::GgufHeader;
use anet_trust::{CachePrecisionSetting, ServeDevice, ServeSettings};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;

use crate::worker::protocol::prefix_store_megabytes_for;

mod context_size;
pub use context_size::{ContextRoom, ServedAs};

/// How a load on the CPU reads the stored weight files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightReading {
    #[default]
    InPlace,
    SealedCopies,
    /// specs/0137, CVL-2.
    VerifiedChunks,
}

impl WeightReading {
    pub fn of_runtime(reads_verified_chunks: bool) -> Self {
        if reads_verified_chunks {
            Self::VerifiedChunks
        } else if anet_trust::MODEL_FILES_ARE_SEALED_COPIES {
            Self::SealedCopies
        } else {
            Self::InPlace
        }
    }

    fn of_files(self, bytes: u64) -> WeightFiles {
        match self {
            Self::InPlace => WeightFiles::InPlace,
            Self::SealedCopies => WeightFiles::SealedCopies { bytes },
            Self::VerifiedChunks => WeightFiles::VerifiedChunks {
                stream_bytes: verified_chunk_stream_bytes_for(bytes),
            },
        }
    }
}

/// The site's settings a model's memory follows from, as the status answer
/// states them. An older service's answer lacks the fields with a default.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadSettings {
    pub context_tokens: u32,
    /// Whether the site left the context open, so that each model has one of
    /// its own of at least `context_tokens` (specs/0182).
    #[serde(default)]
    pub context_follows_the_machine: bool,
    pub sequences_per_model: u32,
    pub device: ServeDevice,
    pub repack: bool,
    /// What the service's runtime was built for, by which a command of an
    /// earlier release judges a model itself.
    pub cpu: RepackCpu,
    #[serde(default)]
    pub cache_precision: CachePrecisionSetting,
    #[serde(default)]
    pub draft_tokens: u32,
    /// The memory for stored prefixes where the site set it.
    #[serde(default)]
    pub site_prefix_store_bytes: u64,
    #[serde(default)]
    pub weight_reading: WeightReading,
    /// The card the site's models go to: not every backend takes eight-bit
    /// cells (specs/0173, KVC-18), and a card that shares the host's memory
    /// holds the weights there a second time. None on a site that uses no
    /// card, or whose card was not found.
    #[serde(default)]
    pub gpu: Option<GpuTraits>,
    /// What models run on here, where drafters are measured on it
    /// (specs/0174, DRM-19). A kind this release does not know has none.
    #[serde(default, deserialize_with = "known_machine")]
    pub machine: Option<MachineKind>,
    /// Whether the store of finished prompts takes what one context of the
    /// model needs, because the site set no size for it (specs/0077).
    #[serde(default)]
    pub prefix_store_follows_the_model: bool,
}

fn known_machine<'de, D>(stated: D) -> Result<Option<MachineKind>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let kind = Option::<String>::deserialize(stated)?;
    Ok(kind.and_then(|kind| serde_json::from_value(kind.into()).ok()))
}

/// What a model's bundle holds beside its weight files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Companions {
    /// What the projector reserves beside the model (specs/0205).
    pub projector_bytes: Option<u64>,
}

/// What a drafter would find beside a stored chat model (specs/0174, DRM-22
/// and DRM-24).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomForDrafter {
    #[serde(flatten)]
    pub model: DraftedModel,
    /// What the model with its prefix store leaves of the whole budget.
    pub free_bytes: u64,
}

/// How the cache of a chat model is kept, or would be (specs/0173,
/// KVC-11).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheOutlook {
    pub setting: CachePrecisionSetting,
    pub context_tokens: u32,
    pub needs: CacheNeeds,
    /// What a load with eight-bit cells reserves, the store of finished
    /// prompts it is given included; none where it cannot have them.
    pub eight_bit_load_bytes: Option<u64>,
    /// What a load is given; none where only the load can decide it, since
    /// only it sees the card.
    pub choice: Option<CacheChoice>,
    /// What a loaded model has.
    pub loaded: Option<CacheReport>,
}

impl CacheOutlook {
    pub fn asks_for_eight_bits(&self) -> bool {
        self.setting == CachePrecisionSetting::EightBit
    }

    /// The precision the figures of a listing are for.
    pub fn listed_precision(&self) -> CachePrecision {
        match (self.loaded, self.choice) {
            (Some(report), _) => report.precision,
            (None, Some(choice)) => choice.precision,
            (None, None) if self.asks_for_eight_bits() && self.needs.eight_bit_bytes.is_some() => {
                CachePrecision::EightBit
            }
            (None, None) => CachePrecision::Full,
        }
    }

    /// What a refusal for memory says about the two precisions.
    pub fn needs_sentence(&self, eight_bit_would_load: bool) -> String {
        let mut sentence = format!(
            "At a {}-token context the model needs {} MiB with its cache in full precision",
            self.context_tokens,
            self.needs.full_bytes >> 20
        );
        if let Some(bytes) = self.needs.eight_bit_bytes {
            sentence.push_str(&format!(" and {} MiB in eight bits", bytes >> 20));
        }
        if eight_bit_would_load {
            sentence.push_str(
                "; the setting serve.cache_precision = eight_bit would let it load, with answers \
                 that may differ slightly",
            );
        }
        sentence
    }
}

impl LoadSettings {
    pub fn of(settings: &ServeSettings, weight_reading: WeightReading) -> Self {
        let keeps_prefixes = settings.cached_prefixes_per_model > 0;
        let site_prefix_store_bytes = if keeps_prefixes {
            u64::from(settings.prefix_store_megabytes.unwrap_or(0)) << 20
        } else {
            0
        };
        let gpu = match settings.device {
            ServeDevice::Cpu | ServeDevice::Npu => None,
            ServeDevice::Gpu => gpu_traits().cloned(),
        };
        Self {
            context_tokens: settings.context_tokens,
            context_follows_the_machine: settings.context_follows_the_machine(),
            sequences_per_model: settings.sequences_per_model,
            device: settings.device,
            repack: settings.repack,
            cpu: RepackCpu::of_build(),
            cache_precision: settings.cache_precision,
            draft_tokens: settings.draft_tokens,
            site_prefix_store_bytes,
            weight_reading,
            machine: machine_of(settings.device, gpu.as_ref()),
            gpu,
            prefix_store_follows_the_model: keeps_prefixes
                && settings.prefix_store_megabytes.is_none(),
        }
    }

    fn backend(&self) -> Option<&str> {
        match self.device {
            ServeDevice::Cpu => Some(CPU_BACKEND),
            ServeDevice::Gpu => self.gpu.as_ref().map(|gpu| gpu.backend.as_str()),
            ServeDevice::Npu => None,
        }
    }

    fn sequences(&self) -> NonZeroU32 {
        NonZeroU32::new(self.sequences_per_model).unwrap_or(NonZeroU32::MIN)
    }

    /// The context a model is served with, in full precision. An embedding
    /// model's or a reranker's has a count of sequences of its own.
    pub fn serving_context(&self, pooled: bool) -> ServingContext {
        ServingContext {
            tokens: self.context_tokens,
            context_use: if pooled {
                ContextUse::Embedding
            } else {
                ContextUse::Chat {
                    sequences: self.sequences(),
                    precision: CachePrecision::Full,
                    draft_tokens: self.draft_tokens,
                }
            },
        }
    }

    /// What decides the precision of a chat model's cache.
    pub fn cache_request(&self, budget_bytes: u64) -> CacheRequest {
        CacheRequest {
            setting: self.cache_precision,
            context_tokens: self.context_tokens,
            sequences: self.sequences(),
            draft_tokens: self.draft_tokens,
            site_prefix_store_bytes: self.site_prefix_store_bytes,
            budget_bytes,
        }
    }

    fn is_on_cpu(&self) -> bool {
        matches!(self.device, ServeDevice::Cpu)
    }

    /// Where the site's models go. A site whose card was not found lists
    /// its models with the processor's figures; a load there is refused.
    fn place(&self) -> WeightsPlace {
        let on_a_card = match self.device {
            ServeDevice::Gpu => whole_card().ok(),
            ServeDevice::Cpu | ServeDevice::Npu => None,
        };
        on_a_card.unwrap_or(WeightsPlace::Cpu {
            repack: self.is_on_cpu() && self.repack,
        })
    }

    fn shape(&self, header: &GgufHeader) -> Result<ModelShape, MemoryError> {
        ModelShape::of(header, self.place())
    }

    /// The load of a model on the CPU, as the load itself plans it from the
    /// verified files.
    fn cpu_load(
        &self,
        header: &GgufHeader,
        companions: Companions,
    ) -> Result<CpuLoad, MemoryError> {
        let shape = self.shape(header)?;
        let file_bytes = file_bytes_of(header);
        Ok(CpuLoad {
            has_experts: anet_gguf::experts::expert_layout(header)?.is_some(),
            weights: CpuWeights::of(
                &shape.model_memory(),
                self.weight_reading.of_files(file_bytes),
            ),
            shape,
            projector_bytes: companions.projector_bytes,
        })
    }

    /// What loads of the model with these contexts reserve, measured
    /// together.
    fn reservations(
        &self,
        header: &GgufHeader,
        companions: Companions,
        servings: &[ServingContext],
    ) -> Result<Vec<LoadReservation>, MemoryError> {
        if self.is_on_cpu() {
            return self.cpu_load(header, companions)?.reservations(servings);
        }
        let shares_host_memory = self.gpu.as_ref().is_some_and(|gpu| gpu.shares_host_memory);
        let model_bytes = gpu_model_reservation(file_bytes_of(header), shares_host_memory)
            .saturating_add(companions.projector_bytes.unwrap_or(0));
        Ok(plan_serving_contexts(&self.shape(header)?, servings)?
            .iter()
            .map(|context| LoadReservation::of(model_bytes, model_bytes, context))
            .collect())
    }

    /// What the load of an embedding model or a reranker reserves.
    pub fn pooled_reservation(&self, header: &GgufHeader) -> Result<LoadReservation, MemoryError> {
        let serving = self.serving_context(true);
        Ok(self.reservations(header, Companions::default(), &[serving])?[0])
    }

    /// What a chat model needs at each precision, and which one its load is
    /// given where that can be known before.
    pub fn outlook(
        &self,
        header: &GgufHeader,
        companions: Companions,
        budget_bytes: u64,
    ) -> Result<CacheOutlook, MemoryError> {
        let request = self.cache_request(budget_bytes);
        let (needs, choice) = if self.is_on_cpu() {
            let load = self.cpu_load(header, companions)?;
            (
                needs_on_cpu(&load, &request)?,
                Some(decide_on_cpu(&load, &request)?),
            )
        } else {
            let decided = matches!(self.cache_precision, CachePrecisionSetting::Full)
                .then_some(CacheChoice::FULL);
            (self.needs_on_gpu(header, companions, &request)?, decided)
        };
        Ok(CacheOutlook {
            setting: self.cache_precision,
            context_tokens: self.context_tokens,
            needs,
            eight_bit_load_bytes: None,
            choice,
            loaded: None,
        })
    }

    /// What a chat model reserves at `precision` once it is loaded, for the
    /// listing's figure.
    pub fn chat_reservation(
        &self,
        header: &GgufHeader,
        companions: Companions,
        precision: CachePrecision,
    ) -> Result<LoadReservation, MemoryError> {
        let serving = self.cache_request(0).serving_context(precision);
        Ok(self.reservations(header, companions, &[serving])?[0])
    }

    /// What a drafter would find beside the model once its cache is kept at
    /// `precision`.
    pub fn room_for_drafter(
        &self,
        header: &GgufHeader,
        companions: Companions,
        precision: CachePrecision,
        budget_bytes: u64,
    ) -> Result<RoomForDrafter, MemoryError> {
        let reservation = self.chat_reservation(header, companions, precision)?;
        let store_bytes = if self.prefix_store_follows_the_model {
            let megabytes = prefix_store_megabytes_for(
                None,
                reservation.state_bytes,
                budget_bytes,
                reservation.kept(),
            );
            u64::from(megabytes) << 20
        } else {
            self.site_prefix_store_bytes
        };
        let serving = self.cache_request(0).serving_context(precision);
        Ok(RoomForDrafter {
            model: DraftedModel::of(&self.shape(header)?, serving)?,
            free_bytes: budget_bytes
                .saturating_sub(reservation.kept())
                .saturating_sub(store_bytes),
        })
    }

    /// What a drafter would find beside the model once it is loaded with
    /// these settings.
    pub fn room_in_the_next_load(
        &self,
        header: &GgufHeader,
        companions: Companions,
        budget_bytes: u64,
    ) -> Result<RoomForDrafter, MemoryError> {
        let precision = self
            .outlook(header, companions, budget_bytes)?
            .listed_precision();
        self.room_for_drafter(header, companions, precision, budget_bytes)
    }

    /// Why the site would load no drafter for the model, whichever it is
    /// (specs/0174, DRM-46).
    pub fn rules_out_a_drafter(&self, room: &RoomForDrafter) -> Option<DrafterLeftOut> {
        no_drafter_beside(&room.model, self.draft_tokens)
    }

    /// Whether the drafter with `header` and a file of `file_bytes` would be
    /// loaded in `room` beside the model with `target` (specs/0174, DRM-24;
    /// specs/0191, MSR-7).
    pub fn check_drafter(
        &self,
        target: &GgufHeader,
        room: &RoomForDrafter,
        header: &GgufHeader,
        file_bytes: u64,
    ) -> Result<(), DrafterLeftOut> {
        if let Some(reason) = self.rules_out_a_drafter(room) {
            return Err(reason);
        }
        let shape = self
            .shape(target)
            .map_err(|error| DrafterLeftOut::NotStarted(error.to_string()))?;
        self.drafter_place(&shape, room).check(
            header,
            file_bytes,
            self.weight_reading.of_files(file_bytes),
        )
    }

    /// Has what [`Self::check_drafter`] and a load need measured.
    pub fn measure_drafter(
        &self,
        target: &GgufHeader,
        room: &RoomForDrafter,
        header: &GgufHeader,
    ) -> Result<(), LoadModelError> {
        if self.rules_out_a_drafter(room).is_some() {
            return Ok(());
        }
        let shape = self.shape(target)?;
        self.drafter_place(&shape, room).measure(header)
    }

    fn drafter_place<'model>(
        &self,
        target: &'model ModelShape,
        room: &RoomForDrafter,
    ) -> DrafterPlace<'model> {
        DrafterPlace {
            target,
            serving: self
                .cache_request(0)
                .serving_context(room.model.cache_precision),
            longest_draft: self.draft_tokens,
            shares_host_memory: self.gpu.as_ref().map(|gpu| gpu.shares_host_memory),
            free_bytes: room.free_bytes,
        }
    }

    fn needs_on_gpu(
        &self,
        header: &GgufHeader,
        companions: Companions,
        request: &CacheRequest,
    ) -> Result<CacheNeeds, MemoryError> {
        let need_for_full = need_for_full_precision(&self.shape(header)?, self.backend())?;
        let mut servings = vec![request.serving_context(CachePrecision::Full)];
        if need_for_full.is_none() {
            servings.push(request.serving_context(CachePrecision::EightBit));
        }
        let peaks: Vec<u64> = self
            .reservations(header, companions, &servings)?
            .into_iter()
            .map(|reservation| request.peak(reservation))
            .collect();
        Ok(CacheNeeds {
            full_bytes: peaks[0],
            eight_bit_bytes: peaks.get(1).copied(),
        })
    }

    /// Refuses a model that the runtime cannot set up from its header,
    /// whatever it takes (specs/0192, FAM-11). One that cannot be measured
    /// beside the models in use is not judged now.
    pub fn check_set_up(&self, header: &GgufHeader) -> Result<(), Unfit> {
        let set_up = HeaderFacts::of(header)
            .and_then(|facts| facts.check_served())
            .and_then(|()| self.shape(header));
        match set_up {
            Ok(_) => Ok(()),
            Err(error) if error.lacks_room_to_measure().is_some() => {
                Err(Unfit::NotJudgedNow(error.to_string()))
            }
            Err(error) => Err(Unfit::Refused(error.to_string())),
        }
    }

    /// Refuses a model the engine cannot serve, or that needs more than
    /// `budget_bytes`, naming both figures. `header` is the whole model's,
    /// every part of a split one included.
    pub fn check_fit(
        &self,
        header: &GgufHeader,
        companions: Companions,
        pooled: bool,
        budget_bytes: u64,
    ) -> Result<(), Unfit> {
        let unreadable = |error: MemoryError| {
            if error.lacks_room_to_measure().is_none() {
                return Unfit::Refused(error.to_string());
            }
            // The weights alone tell of a model that is far too large.
            let weights_bytes = file_bytes_of(header);
            if weights_bytes > budget_bytes {
                return Unfit::Refused(format!(
                    "the engine's memory budget is {} MiB, and the model's weights alone take {} MiB",
                    budget_bytes >> 20,
                    weights_bytes.div_ceil(1 << 20)
                ));
            }
            Unfit::NotJudgedNow(error.to_string())
        };
        HeaderFacts::of(header)
            .and_then(|facts| facts.check_served())
            .map_err(unreadable)?;
        if pooled {
            let needed = self.pooled_reservation(header).map_err(unreadable)?.peak(0);
            if needed <= budget_bytes {
                return Ok(());
            }
            return Err(Unfit::Refused(format!(
                "the engine's memory budget is {} MiB. At a {}-token context the model needs {} MiB",
                budget_bytes >> 20,
                self.context_tokens,
                needed >> 20
            )));
        }
        let outlook = self
            .outlook(header, companions, budget_bytes)
            .map_err(unreadable)?;
        let needed = match outlook.choice {
            Some(choice) => outlook.needs.at(choice.precision),
            // The load decides, so only what fits in no precision it may
            // choose is refused here.
            None if self
                .may_be_eight_bit(self.cache_precision, header)
                .map_err(unreadable)? =>
            {
                Some(outlook.needs.least())
            }
            None => Some(outlook.needs.full_bytes),
        }
        .unwrap_or(outlook.needs.full_bytes);
        if needed <= budget_bytes {
            return Ok(());
        }
        let eight_bit_would_load = !outlook.asks_for_eight_bits()
            && outlook
                .needs
                .eight_bit_bytes
                .is_some_and(|bytes| bytes <= budget_bytes);
        Err(Unfit::Refused(format!(
            "the model does not fit the engine's memory budget of {} MiB. {}",
            budget_bytes >> 20,
            outlook.needs_sentence(eight_bit_would_load)
        )))
    }

    /// Whether a load under `setting` could be given eight-bit cells.
    fn may_be_eight_bit(
        &self,
        setting: CachePrecisionSetting,
        header: &GgufHeader,
    ) -> Result<bool, MemoryError> {
        let shape = self.shape(header)?;
        let has_experts = anet_gguf::experts::expert_layout(header)?.is_some();
        let need_for_full = need_for_full_precision(&shape, self.backend())?;
        Ok(may_be_eight_bit(
            setting,
            ModelKind::of(&shape, has_experts),
            need_for_full,
        ))
    }
}

/// Why a model is not known to fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unfit {
    Refused(String),
    /// The models that are loaded leave no room to measure it. Its load makes
    /// that room and judges it then.
    NotJudgedNow(String),
}

/// The size of the model's weight files as its headers give it.
fn file_bytes_of(header: &GgufHeader) -> u64 {
    header.data_offset.saturating_add(header.data_size)
}

fn machine_of(device: ServeDevice, gpu: Option<&GpuTraits>) -> Option<MachineKind> {
    match device {
        ServeDevice::Cpu if cfg!(target_arch = "x86_64") => Some(MachineKind::X86_64Cpu),
        ServeDevice::Cpu if cfg!(target_arch = "aarch64") => Some(MachineKind::Arm64Cpu),
        ServeDevice::Cpu | ServeDevice::Npu => None,
        ServeDevice::Gpu => match gpu?.backend.as_str() {
            "CUDA" => Some(MachineKind::Cuda),
            "Vulkan" => Some(MachineKind::Vulkan),
            "MTL" => Some(MachineKind::Metal),
            _ => None,
        },
    }
}

/// The one sentence a person is told about a model that was loaded with
/// eight-bit cells (KVC-11).
pub fn eight_bit_notice(reason: PrecisionReason) -> String {
    format!(
        "this model's cache is kept in eight bits, because {}; answers may differ slightly from \
         full precision (setting serve.cache_precision)",
        reason.sentence()
    )
}

#[cfg(test)]
mod tests;
