//! Rust allocator selection and optional process-wide allocation counters.
//! The benchmark feature wraps the backing allocator to count requests,
//! including alloc_zeroed and realloc. Timing builds use the backing allocator
//! directly. Python and Torch manage their own allocations.

use std::{
    alloc::{GlobalAlloc, Layout},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

#[cfg(feature = "mimalloc")]
use mimalloc::MiMalloc as Backing;
#[cfg(not(feature = "mimalloc"))]
use std::alloc::System as Backing;

pub const NAME: &str = if cfg!(feature = "mimalloc") {
    "mimalloc"
} else {
    "system"
};
/// Whether the library installed the counting wrapper, even outside a measurement.
pub const COUNTING: bool = cfg!(feature = "benchmark");

/// Runs `f`, keeping what it allocates on this thread apart from ordinary objects.
///
/// Wrap the initializer of a process-wide table in this. mimalloc keeps an
/// emptied page for reuse only while it is the sole page of its size class, so
/// one partly filled page of immortal objects in the ordinary heap makes a hot
/// size class allocate and free a page on every step. Which classes suffer
/// depends on the table's exact size.
#[cfg(feature = "mimalloc")]
pub(crate) fn immortal<T>(f: impl FnOnce() -> T) -> T {
    let _scope = immortal::Scope::enter();
    f()
}

#[cfg(not(feature = "mimalloc"))]
pub(crate) fn immortal<T>(f: impl FnOnce() -> T) -> T {
    f()
}

#[cfg(feature = "mimalloc")]
mod immortal {
    use std::{ffi::c_void, sync::OnceLock};

    // A mimalloc 3 heap holds one `theap` per thread, and each thread allocates
    // from its default theap. `mi_free` and `mi_realloc` accept pointers from any
    // heap. The setter is mimalloc's own but not in its public header.
    extern "C" {
        fn mi_heap_new() -> *mut c_void;
        fn mi_heap_theap(heap: *mut c_void) -> *mut c_void;
        fn mi_theap_get_default() -> *mut c_void;
        fn _mi_theap_default_set(theap: *mut c_void);
        #[cfg(test)]
        pub(super) fn mi_heap_of(ptr: *const c_void) -> *mut c_void;
    }

    /// Points this thread's allocations at the immortal heap until dropped.
    pub(super) struct Scope {
        outer: *mut c_void,
    }

    impl Scope {
        pub(super) fn enter() -> Self {
            /// Never destroyed; zero if mimalloc could not create it.
            static HEAP: OnceLock<usize> = OnceLock::new();
            // SAFETY: the heap is never destroyed, both theaps belong to this
            // thread, and the raw pointer keeps the scope from leaving it.
            unsafe {
                let heap = *HEAP.get_or_init(|| mi_heap_new() as usize) as *mut c_void;
                let outer = mi_theap_get_default();
                if !heap.is_null() {
                    _mi_theap_default_set(mi_heap_theap(heap));
                }
                Self { outer }
            }
        }
    }

    impl Drop for Scope {
        fn drop(&mut self) {
            // SAFETY: `outer` was this thread's default when the scope opened.
            unsafe { _mi_theap_default_set(self.outer) }
        }
    }
}

/// Counts allocation requests passed to the selected backing allocator.
///
/// Each instance owns its counters, so a binary that installs its own counting
/// wrapper reads the instance it installed; nothing else can report a zero
/// count on its behalf.
pub struct CountingAllocator {
    recording: AtomicBool,
    allocations: AtomicU64,
    bytes: AtomicU64,
}

impl CountingAllocator {
    pub const fn new() -> Self {
        Self {
            recording: AtomicBool::new(false),
            allocations: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    /// Clears the counters and starts recording requests from every thread.
    pub fn start(&self) {
        self.allocations.store(0, Ordering::Relaxed);
        self.bytes.store(0, Ordering::Relaxed);
        self.recording.store(true, Ordering::Relaxed);
    }

    /// Stops recording and returns `(allocations, requested bytes)`.
    pub fn stop(&self) -> (u64, u64) {
        self.recording.store(false, Ordering::Relaxed);
        self.snapshot()
    }

    pub fn snapshot(&self) -> (u64, u64) {
        (
            self.allocations.load(Ordering::Relaxed),
            self.bytes.load(Ordering::Relaxed),
        )
    }

    fn record(&self, size: usize) {
        if self.recording.load(Ordering::Relaxed) {
            self.allocations.fetch_add(1, Ordering::Relaxed);
            self.bytes.fetch_add(size as u64, Ordering::Relaxed);
        }
    }
}

impl Default for CountingAllocator {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.record(layout.size());
        unsafe { Backing.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        self.record(layout.size());
        unsafe { Backing.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { Backing.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        self.record(size);
        unsafe { Backing.realloc(ptr, layout, size) }
    }
}

#[cfg(all(feature = "mimalloc", not(feature = "benchmark")))]
#[global_allocator]
static ALLOCATOR: Backing = Backing;

#[cfg(feature = "benchmark")]
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator::new();

// The process-wide counters exist only where the library installed them.

#[cfg(feature = "benchmark")]
pub fn start() {
    ALLOCATOR.start();
}

#[cfg(feature = "benchmark")]
pub fn stop() -> (u64, u64) {
    ALLOCATOR.stop()
}

#[cfg(feature = "benchmark")]
pub fn snapshot() -> (u64, u64) {
    ALLOCATOR.snapshot()
}

#[cfg(all(test, feature = "mimalloc"))]
mod tests {
    use super::immortal;

    fn heap(value: &u64) -> usize {
        unsafe { super::immortal::mi_heap_of(std::ptr::from_ref(value).cast()) as usize }
    }

    fn current_heap() -> usize {
        heap(&Box::new(0))
    }

    #[test]
    fn only_allocations_inside_the_scope_are_immortal() {
        let ordinary = current_heap();
        let kept = immortal(|| {
            let outer = Box::new(1);
            assert_eq!(immortal(current_heap), heap(&outer));
            assert_eq!(current_heap(), heap(&outer), "still inside the outer scope");
            let other_thread = std::thread::spawn(current_heap).join().unwrap();
            assert_eq!(other_thread, ordinary);
            outer
        });
        assert_ne!(heap(&kept), ordinary);
        assert_eq!(current_heap(), ordinary);

        let panicked = std::panic::catch_unwind(|| immortal(|| panic!("initializer failed")));
        assert!(panicked.is_err());
        assert_eq!(current_heap(), ordinary);
    }

    #[test]
    fn buffers_grow_and_drop_across_scopes_and_threads() {
        let mut grown = immortal(|| vec![7u64; 8]);
        grown.resize(4096, 7);
        immortal(|| grown.resize(65_536, 7));
        // A different thread may open the scope on the same heap and free into it.
        std::thread::spawn(move || {
            let tail = immortal(|| vec![7u64; 8]);
            assert!(grown.iter().chain(&tail).all(|&value| value == 7));
        })
        .join()
        .unwrap();
    }
}
