//! Scoped slot work on an environment's persistent threads.

use crate::agent::action::AgentError;
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::thread::{self, JoinHandle};

#[derive(Debug, Default)]
pub(super) struct SlotWorkers {
    pool: Option<ThreadPool>,
    siblings: Vec<JoinHandle<()>>,
}

impl SlotWorkers {
    pub(super) fn new(threads: usize) -> Result<Self, AgentError> {
        let mut workers = Self::default();
        if threads > 1 {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads - 1)
                .spawn_handler(|worker| {
                    let thread =
                        thread::Builder::new().name(format!("managym-slot-{}", worker.index()));
                    workers.siblings.push(thread.spawn(|| worker.run())?);
                    Ok(())
                })
                .build()
                .map_err(|error| AgentError(format!("could not start vector workers: {error}")))?;
            workers.pool = Some(pool);
        }
        Ok(workers)
    }

    pub(super) fn thread_count(&self) -> usize {
        self.siblings.len() + 1
    }

    /// The caller runs the first active range. Siblings borrow disjoint ranges
    /// until the scope rejoins, and results return in range order.
    pub(super) fn map_chunks<I: Send, T: Send>(
        &self,
        chunks: impl Iterator<Item = I>,
        run: impl Fn(I) -> T + Sync,
    ) -> Vec<T> {
        let mut chunks = chunks.peekable();
        let Some(first) = chunks.next() else {
            return Vec::new();
        };
        let Some(pool) = self.pool.as_ref().filter(|_| chunks.peek().is_some()) else {
            return std::iter::once(first).chain(chunks).map(run).collect();
        };
        let mut results: Vec<_> = chunks.map(|chunk| (Some(chunk), None)).collect();
        let head = pool.in_place_scope(|scope| {
            let run = &run;
            for (chunk, result) in &mut results {
                let chunk = chunk.take().unwrap();
                scope.spawn(move |_| *result = Some(run(chunk)));
            }
            run(first)
        });
        std::iter::once(head)
            .chain(results.into_iter().map(|(_, result)| result.unwrap()))
            .collect()
    }
}

impl Drop for SlotWorkers {
    fn drop(&mut self) {
        // Closing the Rayon pool wakes its parked workers so they can exit.
        drop(self.pool.take());
        for sibling in self.siblings.drain(..) {
            let _ = sibling.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SlotWorkers;
    use std::thread;

    #[test]
    fn parallel_dispatch_reuses_workers_and_keeps_range_order() {
        let workers = SlotWorkers::new(2).unwrap();
        let caller = thread::current().id();
        let dispatch = || {
            let results =
                workers.map_chunks([0, 2].into_iter(), |range| (range, thread::current().id()));
            assert_eq!(results[0], (0, caller));
            assert_eq!(results[1].0, 2);
            results[1].1
        };
        let first = dispatch();
        assert_ne!(first, caller);
        assert_eq!(first, dispatch());
        assert_eq!(
            workers.map_chunks(std::iter::once(3), |range| (range, thread::current().id())),
            [(3, caller)]
        );
    }
}
