//! The memory and CPU the vendor's product lets the engine use (specs/0004).
//! Every model and every context takes its memory from one shared budget,
//! and the chat worker runs in the idle scheduling class so that inference
//! gives way to other software on its core.

use crate::completions::OpenCompletions;
use crate::cores::{cores_of_this_process, most_threads_of};
use crate::errors::BudgetError;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// The scheduling class the engine computes in (specs/0065, PRI-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputePriority {
    /// The idle class, in which inference gives way to other software on its
    /// core and in its control group (measured in specs/0194).
    #[default]
    Idle,
    /// The class the process already runs in.
    Normal,
}

/// Something that holds memory it can do without, such as the drafter of a
/// language model (specs/0174, DRM-24).
pub trait SpareMemory: Send + Sync {
    /// What the budget would get back now. It never waits.
    fn spare_bytes(&self) -> u64;

    /// Gives the memory back to the budget and answers whether it is free,
    /// whoever freed it: two loads may ask for the same memory. It may wait
    /// for a running step of a model.
    fn give_back(&self) -> bool;
}

/// A handle on the engine's budget. Every handle of one budget reserves
/// from the same memory; what is reserved to last through a handle is also
/// counted on that handle, its account, so that the engine can say what each
/// loaded model holds (specs/0199, TSC-20).
#[derive(Debug)]
pub struct EngineBudget {
    whole: Arc<WholeBudget>,
    /// The bytes reserved to last through this handle.
    account: AtomicU64,
}

#[derive(Debug)]
struct WholeBudget {
    memory_bytes: u64,
    threads: NonZeroU32,
    cores: NonZeroU32,
    reserved: Mutex<Reserved>,
    /// Told whenever something of the budget comes back.
    has_more_room: Condvar,
    computes_at_normal_priority: AtomicBool,
    open_completions: OpenCompletions,
    spare: SpareHolders,
}

/// The guarded values are only ever added to and subtracted from, so a
/// thread that panicked while holding the lock left them consistent.
#[derive(Debug, Default)]
struct Reserved {
    lasting: u64,
    /// For work of a moment, which whoever needs the room waits out.
    passing: u64,
    /// The lasting reservations that wait for passing ones to end. No new
    /// passing one starts before them.
    waiting: u32,
}

impl Reserved {
    fn with(&self, bytes: u64) -> Option<u64> {
        self.lasting.checked_add(self.passing)?.checked_add(bytes)
    }
}

/// Who holds memory they can do without, longest first.
#[derive(Default)]
struct SpareHolders(Mutex<Vec<Weak<dyn SpareMemory>>>);

impl std::fmt::Debug for SpareHolders {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SpareHolders")
    }
}

/// A core stays free for other software wherever there is more than one
/// (specs/0194, OCS-1).
fn check_thread_count(threads: NonZeroU32, cores: NonZeroU32) -> Result<(), BudgetError> {
    let most = most_threads_of(cores);
    if threads > most {
        return Err(BudgetError::TooManyThreads {
            threads: threads.get(),
            cores: cores.get(),
            most: most.get(),
        });
    }
    Ok(())
}

impl EngineBudget {
    pub fn new(memory_bytes: u64, threads: NonZeroU32) -> Result<Arc<Self>, BudgetError> {
        if memory_bytes == 0 {
            return Err(BudgetError::ZeroMemory);
        }
        let cores = cores_of_this_process().map_err(BudgetError::CoreCountUnavailable)?;
        check_thread_count(threads, cores)?;
        Ok(Arc::new(Self {
            whole: Arc::new(WholeBudget {
                memory_bytes,
                threads,
                cores,
                reserved: Mutex::default(),
                has_more_room: Condvar::new(),
                computes_at_normal_priority: AtomicBool::new(false),
                open_completions: OpenCompletions::default(),
                spare: SpareHolders::default(),
            }),
            account: AtomicU64::new(0),
        }))
    }

    /// Another handle on this budget with an account of its own, for one
    /// holder such as a model about to be loaded. What is reserved through
    /// it is refused, waited for and given back exactly as through any
    /// other handle.
    pub fn account(&self) -> Arc<Self> {
        Arc::new(Self {
            whole: Arc::clone(&self.whole),
            account: AtomicU64::new(0),
        })
    }

    /// What is reserved to last through this handle now.
    pub fn account_bytes(&self) -> u64 {
        self.account.load(Ordering::SeqCst)
    }

    pub fn compute_priority(&self) -> ComputePriority {
        if self
            .whole
            .computes_at_normal_priority
            .load(Ordering::SeqCst)
        {
            ComputePriority::Normal
        } else {
            ComputePriority::Idle
        }
    }

    /// Governs the workers that start after the call (specs/0065, PRI-4).
    pub fn set_compute_priority(&self, priority: ComputePriority) {
        self.whole
            .computes_at_normal_priority
            .store(priority == ComputePriority::Normal, Ordering::SeqCst);
    }

    /// Puts the calling worker thread in the budget's scheduling class
    /// before it computes: the idle class, or no change at normal priority
    /// (specs/0065, PRI-2 and PRI-3).
    pub fn enter_compute_class(&self) -> std::io::Result<()> {
        match self.compute_priority() {
            ComputePriority::Idle => enter_idle_class(),
            ComputePriority::Normal => Ok(()),
        }
    }

    pub(crate) fn open_completions(&self) -> &OpenCompletions {
        &self.whole.open_completions
    }

    pub fn memory_bytes(&self) -> u64 {
        self.whole.memory_bytes
    }

    pub fn threads(&self) -> NonZeroU32 {
        self.whole.threads
    }

    /// The cores the thread count was checked against.
    pub fn cores(&self) -> NonZeroU32 {
        self.whole.cores
    }

    pub fn leaves_a_core_free(&self) -> bool {
        self.whole.threads < self.whole.cores
    }

    fn lock_reserved(&self) -> MutexGuard<'_, Reserved> {
        self.whole
            .reserved
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// What is reserved to last. What is held in passing is not counted,
    /// since it is back before anyone could act on the figure.
    pub fn reserved_bytes(&self) -> u64 {
        self.lock_reserved().lasting
    }

    /// What of the budget no lasting reservation holds.
    pub fn free_bytes(&self) -> u64 {
        self.whole.memory_bytes - self.reserved_bytes()
    }

    pub fn check_threads(&self, requested: NonZeroU32) -> Result<(), BudgetError> {
        if requested > self.whole.threads {
            return Err(BudgetError::ThreadsExceeded {
                requested: requested.get(),
                allowed: self.whole.threads.get(),
            });
        }
        Ok(())
    }

    /// Lets loads that need room ask `holder` for its memory while it lives.
    pub fn add_spare(&self, holder: &Arc<dyn SpareMemory>) {
        let mut holders = self
            .whole
            .spare
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        holders.retain(|holder| holder.strong_count() > 0);
        holders.push(Arc::downgrade(holder));
    }

    /// The holders that live. One reserves and frees by itself, so the list
    /// is not locked while one is asked.
    fn spare_holders(&self) -> Vec<Arc<dyn SpareMemory>> {
        self.whole
            .spare
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
            .collect()
    }

    /// What the budget would have back if every holder gave its memory.
    pub fn spare_bytes(&self) -> u64 {
        self.spare_holders()
            .iter()
            .fold(0, |sum, holder| sum.saturating_add(holder.spare_bytes()))
    }

    /// Frees what one holder can do without, and answers whether any had
    /// something left. It may wait for a running step, so no thread that
    /// runs the steps of a model may call it.
    pub fn free_spare(&self) -> bool {
        self.spare_holders()
            .iter()
            .any(|holder| holder.spare_bytes() > 0 && holder.give_back())
    }

    /// Frees all that others can do without, under the same rule, and
    /// answers whether there was any.
    pub fn free_every_spare(&self) -> bool {
        let mut has_freed = false;
        while self.free_spare() {
            has_freed = true;
        }
        has_freed
    }

    /// As [`Self::reserve`], and frees what others can do without, one
    /// after the other, while the reservation lacks it. Where all of it
    /// would not be enough, nothing is freed. Under the same rule as
    /// [`Self::free_spare`].
    pub fn reserve_making_room(
        self: &Arc<Self>,
        bytes: u64,
        purpose: &'static str,
    ) -> Result<MemoryReservation, BudgetError> {
        loop {
            let refusal = match self.reserve(bytes, purpose) {
                Ok(reservation) => return Ok(reservation),
                Err(refusal) => refusal,
            };
            // Read in this order, memory that is freed in between counts
            // twice and never not at all.
            let spare_bytes = self.spare_bytes();
            if bytes > self.free_bytes().saturating_add(spare_bytes) {
                return Err(refusal);
            }
            if !self.free_spare() {
                // Another load may have had it freed since the refusal.
                return self.reserve(bytes, purpose);
            }
        }
    }

    /// The only way to take memory from the budget to keep it. The bytes
    /// come back when the returned guard is dropped. Where only memory held
    /// in passing is in the way, this waits until it is back.
    pub fn reserve(
        self: &Arc<Self>,
        bytes: u64,
        purpose: &'static str,
    ) -> Result<MemoryReservation, BudgetError> {
        let mut reserved = self.lock_reserved();
        loop {
            let refusal = BudgetError::MemoryExceeded {
                purpose,
                requested: bytes,
                reserved: reserved.lasting,
                limit: self.whole.memory_bytes,
            };
            if reserved
                .lasting
                .checked_add(bytes)
                .is_none_or(|after| after > self.whole.memory_bytes)
            {
                return Err(refusal);
            }
            if reserved
                .with(bytes)
                .is_some_and(|after| after <= self.whole.memory_bytes)
            {
                reserved.lasting += bytes;
                self.account.fetch_add(bytes, Ordering::SeqCst);
                return Ok(MemoryReservation {
                    budget: Arc::clone(self),
                    bytes,
                });
            }
            reserved.waiting += 1;
            reserved = self
                .whole
                .has_more_room
                .wait(reserved)
                .unwrap_or_else(PoisonError::into_inner);
            reserved.waiting -= 1;
            // Whoever asks in passing lets a waiting one go first, and may
            // have woken before this one.
            if reserved.waiting == 0 {
                self.whole.has_more_room.notify_all();
            }
        }
    }

    /// Takes memory for work that ends by itself within a moment, such as
    /// measuring a model (specs/0191, MSR-9). It waits up to `patience` for
    /// others that hold some in passing. Where memory held to last is in the
    /// way it is refused at once and has nobody give up theirs. Whoever holds
    /// it must not reserve anything to last meanwhile.
    pub fn reserve_in_passing(
        self: &Arc<Self>,
        bytes: u64,
        purpose: &'static str,
        patience: Duration,
    ) -> Result<PassingReservation, BudgetError> {
        let until = Instant::now() + patience;
        let mut reserved = self.lock_reserved();
        loop {
            let has_room = reserved
                .with(bytes)
                .is_some_and(|after| after <= self.whole.memory_bytes);
            if has_room && reserved.waiting == 0 {
                reserved.passing += bytes;
                return Ok(PassingReservation {
                    budget: Arc::clone(self),
                    bytes,
                });
            }
            let left = until.saturating_duration_since(Instant::now());
            let is_beside_what_lasts = reserved
                .lasting
                .checked_add(bytes)
                .is_some_and(|after| after <= self.whole.memory_bytes);
            if left.is_zero() || !is_beside_what_lasts {
                return Err(BudgetError::MemoryExceeded {
                    purpose,
                    requested: bytes,
                    reserved: reserved.lasting,
                    limit: self.whole.memory_bytes,
                });
            }
            reserved = self
                .whole
                .has_more_room
                .wait_timeout(reserved, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

impl EngineBudget {
    /// Waits until what is reserved to last leaves `bytes`, at most for
    /// `longest`, and answers whether it does.
    pub fn wait_for_room(&self, bytes: u64, longest: Duration) -> bool {
        let lacks_room = |reserved: &mut Reserved| {
            reserved
                .lasting
                .checked_add(bytes)
                .is_none_or(|after| after > self.whole.memory_bytes)
        };
        let (reserved, waited) = self
            .whole
            .has_more_room
            .wait_timeout_while(self.lock_reserved(), longest, lacks_room)
            .unwrap_or_else(PoisonError::into_inner);
        drop(reserved);
        !waited.timed_out()
    }
}

/// Memory held for work of a moment.
#[derive(Debug)]
pub struct PassingReservation {
    budget: Arc<EngineBudget>,
    bytes: u64,
}

impl Drop for PassingReservation {
    fn drop(&mut self) {
        self.budget.lock_reserved().passing -= self.bytes;
        self.budget.whole.has_more_room.notify_all();
    }
}

#[derive(Debug)]
pub struct MemoryReservation {
    budget: Arc<EngineBudget>,
    bytes: u64,
}

impl MemoryReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Gives back all but `bytes` of the reservation. A reservation never
    /// grows: more memory is a new reservation, which the budget may
    /// refuse.
    pub fn shrink_to(&mut self, bytes: u64) -> Result<(), BudgetError> {
        if bytes > self.bytes {
            return Err(BudgetError::ReservationCannotGrow {
                held: self.bytes,
                asked: bytes,
            });
        }
        let given_back = self.bytes - bytes;
        self.budget.lock_reserved().lasting -= given_back;
        self.budget.account.fetch_sub(given_back, Ordering::SeqCst);
        self.budget.whole.has_more_room.notify_all();
        self.bytes = bytes;
        Ok(())
    }
}

impl MemoryReservation {
    /// Counts the reservation on `account` from now on, as when a model
    /// that is loaded again takes back the prefixes parked for it
    /// (specs/0199, TSC-20). The budget's total does not change.
    pub fn move_to(&mut self, account: &Arc<EngineBudget>) -> Result<(), BudgetError> {
        if !Arc::ptr_eq(&self.budget.whole, &account.whole) {
            return Err(BudgetError::AccountOfAnotherBudget);
        }
        self.budget.account.fetch_sub(self.bytes, Ordering::SeqCst);
        account.account.fetch_add(self.bytes, Ordering::SeqCst);
        self.budget = Arc::clone(account);
        Ok(())
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.budget.lock_reserved().lasting -= self.bytes;
        self.budget.account.fetch_sub(self.bytes, Ordering::SeqCst);
        self.budget.whole.has_more_room.notify_all();
    }
}

/// Puts the calling thread in the idle scheduling class (CAP-6). anet
/// creates its compute threads from the thread that computes the graph with
/// inherited scheduling, so on Linux and Android they land in the same
/// class (CAP-7).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn enter_idle_class() -> std::io::Result<()> {
    let parameters = libc::sched_param { sched_priority: 0 };
    // A pid of 0 names the calling thread.
    if unsafe { libc::sched_setscheduler(0, libc::SCHED_IDLE, &parameters) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn enter_idle_class() -> std::io::Result<()> {
    let errno =
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_BACKGROUND, 0) };
    if errno != 0 {
        return Err(std::io::Error::from_raw_os_error(errno));
    }
    Ok(())
}

#[cfg(windows)]
pub fn enter_idle_class() -> std::io::Result<()> {
    use windows_sys::Win32::Foundation::ERROR_THREAD_MODE_ALREADY_BACKGROUND;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN,
    };
    if unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) } == 0 {
        let error = std::io::Error::last_os_error();
        // A thread that starts a second worker is already in background
        // mode, which is the class asked for; Linux and macOS accept the
        // repeated call the same way.
        if error.raw_os_error() == i32::try_from(ERROR_THREAD_MODE_ALREADY_BACKGROUND).ok() {
            return Ok(());
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
pub fn enter_idle_class() -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "the engine has no idle scheduling class for {}, so it refuses to run inference there",
            std::env::consts::OS
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Holds a reservation until it is asked for it.
    struct Spare(Mutex<Option<MemoryReservation>>);

    impl SpareMemory for Spare {
        fn spare_bytes(&self) -> u64 {
            let held = self.0.lock().unwrap();
            held.as_ref().map_or(0, MemoryReservation::bytes)
        }

        fn give_back(&self) -> bool {
            self.0.lock().unwrap().take();
            true
        }
    }

    /// Its memory is freed by somebody else just before it is asked for it.
    struct FreedByAnother(Spare);

    impl SpareMemory for FreedByAnother {
        fn spare_bytes(&self) -> u64 {
            let bytes = self.0.spare_bytes();
            self.0.give_back();
            bytes
        }

        fn give_back(&self) -> bool {
            self.0.give_back()
        }
    }

    fn spare(budget: &Arc<EngineBudget>, bytes: u64) -> Arc<dyn SpareMemory> {
        let held = budget.reserve(bytes, "spare").unwrap();
        let holder: Arc<dyn SpareMemory> = Arc::new(Spare(Mutex::new(Some(held))));
        budget.add_spare(&holder);
        holder
    }

    /// DRM-24 (specs/0174)
    #[test]
    fn a_load_that_needs_room_gets_as_much_spare_memory_as_it_lacks() {
        let budget = EngineBudget::new(100, threads(1)).unwrap();
        let _model = budget.reserve(40, "a model").unwrap();
        let first = spare(&budget, 20);
        let second = spare(&budget, 20);

        assert!(budget.reserve(30, "a step's memory").is_err());
        assert_eq!(budget.free_bytes(), 20, "a plain reservation frees nothing");
        assert!(budget.reserve_making_room(101, "too large").is_err());
        assert_eq!(budget.free_bytes(), 20, "no room would be enough");

        let load = budget.reserve_making_room(30, "a load").unwrap();
        assert_eq!(budget.free_bytes(), 10, "one of the two was enough");
        assert_eq!((first.spare_bytes(), second.spare_bytes()), (0, 20));
        assert!(budget.reserve_making_room(40, "another load").is_err());
        assert_eq!(second.spare_bytes(), 20, "it would not have been enough");
        drop(load);
        assert!(budget.free_spare());
        assert!(!budget.free_spare());
    }

    /// DRM-24 (specs/0174): of two loads that ask for the same memory, the
    /// second finds it free already.
    #[test]
    fn memory_another_load_had_freed_is_enough() {
        let budget = EngineBudget::new(100, threads(1)).unwrap();
        let held = budget.reserve(60, "spare").unwrap();
        let holder: Arc<dyn SpareMemory> = Arc::new(FreedByAnother(Spare(Mutex::new(Some(held)))));
        budget.add_spare(&holder);
        assert!(budget.reserve_making_room(50, "the second load").is_ok());
    }

    /// specs/0191, MSR-9: work of a moment is refused at once where memory
    /// held to last is in the way, and a lasting reservation waits for it to
    /// end instead of being refused.
    #[test]
    fn memory_held_in_passing_is_waited_for_on_both_sides() {
        const MOMENT: Duration = Duration::from_millis(50);
        const LONG: Duration = Duration::from_secs(20);
        let budget = EngineBudget::new(100, threads(1)).unwrap();
        let model = budget.reserve(60, "a model").unwrap();
        let asked = Instant::now();
        assert!(
            budget.reserve_in_passing(50, "measuring", LONG).is_err(),
            "nobody gives up memory for it"
        );
        assert!(asked.elapsed() < LONG);
        assert!(!budget.wait_for_room(50, MOMENT));
        let waiting = {
            let budget = Arc::clone(&budget);
            std::thread::spawn(move || budget.wait_for_room(50, LONG))
        };
        drop(model);
        assert!(waiting.join().unwrap());
        let measuring = budget.reserve_in_passing(50, "measuring", LONG).unwrap();
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.free_bytes(), 100);
        assert!(budget.reserve(101, "too large").is_err(), "nothing helps");

        let load = {
            let budget = Arc::clone(&budget);
            std::thread::spawn(move || budget.reserve(80, "a load"))
        };
        while budget.lock_reserved().waiting == 0 {
            std::thread::yield_now();
        }
        assert!(
            budget.reserve_in_passing(10, "measuring", MOMENT).is_err(),
            "a waiting load comes first"
        );
        // It has room beside the load, and is told once nobody waits.
        let next = {
            let budget = Arc::clone(&budget);
            std::thread::spawn(move || budget.reserve_in_passing(10, "measuring", LONG))
        };
        let asked = Instant::now();
        drop(measuring);
        let load = load.join().unwrap().unwrap();
        assert_eq!(budget.reserved_bytes(), 80);
        drop(next.join().unwrap().unwrap());
        assert!(asked.elapsed() < LONG);
        drop(load);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    fn threads(count: u32) -> NonZeroU32 {
        NonZeroU32::new(count).unwrap()
    }

    /// OCS-1, OCS-2
    #[test]
    fn threads_above_the_most_are_refused_naming_the_counts() {
        for (cores, most) in [(1, 1), (2, 1), (8, 7)] {
            for accepted in 1..=most {
                assert!(check_thread_count(threads(accepted), threads(cores)).is_ok());
            }
            for refused in [most + 1, most + 2] {
                let error = check_thread_count(threads(refused), threads(cores)).unwrap_err();
                assert_eq!(
                    error.to_string(),
                    format!(
                        "The engine budget asks for {refused} threads, but of the cores it may run on ({cores}) it uses at most {most}: one core stays free for other software wherever there is more than one"
                    )
                );
            }
        }
    }

    /// OCS-1
    #[test]
    fn a_budget_takes_the_most_threads_of_this_machine_and_some_memory() {
        let cores = cores_of_this_process().unwrap();
        let most = most_threads_of(cores);
        assert!(matches!(
            EngineBudget::new(1, threads(most.get() + 1)),
            Err(BudgetError::TooManyThreads { .. })
        ));
        assert!(matches!(
            EngineBudget::new(0, threads(1)),
            Err(BudgetError::ZeroMemory)
        ));
        let budget = EngineBudget::new(1, most).unwrap();
        assert_eq!(budget.threads(), most);
        assert_eq!(budget.cores(), cores);
        assert_eq!(budget.leaves_a_core_free(), cores.get() > 1);
        assert_eq!(budget.memory_bytes(), 1);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// CAP-2
    #[cfg(target_os = "macos")]
    fn scheduling_class_of_this_thread() -> i64 {
        let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut relative_priority = 0;
        let errno = unsafe {
            libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut relative_priority)
        };
        assert_eq!(errno, 0);
        class as i64
    }

    #[cfg(target_os = "macos")]
    const IDLE_CLASS: i64 = libc::qos_class_t::QOS_CLASS_BACKGROUND as i64;

    #[cfg(target_os = "linux")]
    fn scheduling_class_of_this_thread() -> i64 {
        i64::from(unsafe { libc::sched_getscheduler(0) })
    }

    #[cfg(target_os = "linux")]
    const IDLE_CLASS: i64 = libc::SCHED_IDLE as i64;

    /// specs/0065, PRI-1 to PRI-3: a new budget is at idle priority; a
    /// worker of a budget at normal priority keeps its class, and one at
    /// idle priority enters the idle class.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn a_worker_enters_the_idle_class_only_at_idle_priority() {
        let budget = EngineBudget::new(1, threads(1)).unwrap();
        assert_eq!(budget.compute_priority(), ComputePriority::Idle);

        let (before, at_normal, at_idle) = std::thread::spawn(move || {
            let before = scheduling_class_of_this_thread();
            budget.set_compute_priority(ComputePriority::Normal);
            budget.enter_compute_class().unwrap();
            let at_normal = scheduling_class_of_this_thread();
            budget.set_compute_priority(ComputePriority::Idle);
            budget.enter_compute_class().unwrap();
            (before, at_normal, scheduling_class_of_this_thread())
        })
        .join()
        .unwrap();

        assert_eq!(at_normal, before);
        assert_ne!(before, IDLE_CLASS);
        assert_eq!(at_idle, IDLE_CLASS);
    }

    #[test]
    fn more_threads_than_the_budget_are_refused() {
        let budget = EngineBudget::new(1, threads(1)).unwrap();
        budget.check_threads(threads(1)).unwrap();
        assert!(matches!(
            budget.check_threads(threads(2)),
            Err(BudgetError::ThreadsExceeded {
                requested: 2,
                allowed: 1
            })
        ));
    }

    /// specs/0028, WRK-4: a reservation gives back what a load turned
    /// out not to need, and never grows.
    /// specs/0199, TSC-20.
    #[test]
    fn an_account_counts_what_was_reserved_through_it_and_shares_the_one_budget() {
        let budget = EngineBudget::new(1000, threads(1)).unwrap();
        let first = budget.account();
        let second = budget.account();
        let weights = first.reserve(300, "weights").unwrap();
        let mut context = first.reserve(200, "context").unwrap();
        let other = second.reserve(400, "another model").unwrap();
        assert_eq!(first.account_bytes(), 500);
        assert_eq!(second.account_bytes(), 400);
        assert_eq!(
            budget.account_bytes(),
            0,
            "nothing came through the first handle"
        );
        assert_eq!(budget.reserved_bytes(), 900);
        assert_eq!(
            first.reserved_bytes(),
            900,
            "every handle sees the whole budget"
        );
        assert!(second.reserve(200, "too much").is_err());

        context.shrink_to(50).unwrap();
        assert_eq!(first.account_bytes(), 350);
        drop(weights);
        assert_eq!(first.account_bytes(), 50);
        drop(other);
        assert_eq!(second.account_bytes(), 0);
        assert_eq!(budget.reserved_bytes(), 50);
        let passing = first
            .reserve_in_passing(100, "a measurement", Duration::ZERO)
            .unwrap();
        assert_eq!(
            first.account_bytes(),
            50,
            "memory held in passing is not counted"
        );
        drop(passing);

        context.move_to(&second).unwrap();
        assert_eq!((first.account_bytes(), second.account_bytes()), (0, 50));
        assert_eq!(budget.reserved_bytes(), 50);
        drop(context);
        assert_eq!(second.account_bytes(), 0);
        let another = EngineBudget::new(1000, threads(1)).unwrap();
        let mut held = budget.reserve(10, "held").unwrap();
        assert!(matches!(
            held.move_to(&another),
            Err(BudgetError::AccountOfAnotherBudget)
        ));
    }

    #[test]
    fn a_reservation_shrinks_and_never_grows() {
        let budget = EngineBudget::new(100, threads(1)).unwrap();
        let mut reservation = budget.reserve(80, "planned").unwrap();
        reservation.shrink_to(50).unwrap();
        assert_eq!(reservation.bytes(), 50);
        assert_eq!(budget.reserved_bytes(), 50);
        assert!(matches!(
            reservation.shrink_to(51),
            Err(BudgetError::ReservationCannotGrow {
                held: 50,
                asked: 51
            })
        ));
        assert_eq!(budget.reserved_bytes(), 50);
        reservation.shrink_to(50).unwrap();
        drop(reservation);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// CAP-3 and CAP-4 accounting: reservations add up, refuse past the
    /// limit with the three sizes, and come back when dropped.
    #[test]
    fn reservations_are_counted_refused_and_returned() {
        let budget = EngineBudget::new(100, threads(1)).unwrap();
        let first = budget.reserve(60, "first").unwrap();
        assert_eq!(budget.reserved_bytes(), 60);
        let refused = budget.reserve(41, "second");
        assert!(matches!(
            refused,
            Err(BudgetError::MemoryExceeded {
                purpose: "second",
                requested: 41,
                reserved: 60,
                limit: 100
            })
        ));
        let second = budget.reserve(40, "second").unwrap();
        assert_eq!(budget.reserved_bytes(), 100);
        drop(first);
        assert_eq!(budget.reserved_bytes(), 40);
        drop(second);
        assert_eq!(budget.reserved_bytes(), 0);
        assert!(matches!(
            budget.reserve(u64::MAX, "overflow"),
            Err(BudgetError::MemoryExceeded { .. })
        ));
    }
}
