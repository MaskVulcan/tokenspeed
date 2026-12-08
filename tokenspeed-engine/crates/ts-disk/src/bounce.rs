// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Bounded NUMA-local worker pool offloading fault-safe bounce copies off the
//! `io_uring` submission/reap thread.

use std::{
    fs, io,
    panic::{self, AssertUnwindSafe},
    sync::{mpsc, Arc},
    thread,
};

use crate::{
    dispatch::{self, Shared},
    executor::{Direction, StartError},
    memory::BounceMemory,
};

const DEFAULT_BOUNCE_WORKERS: usize = 4;
const MAX_BOUNCE_WORKERS: usize = 32;

pub(crate) fn worker_count() -> Result<usize, StartError> {
    parse_worker_count(std::env::var_os("TOKENSPEED_DISK_BOUNCE_WORKERS").as_deref())
}

fn parse_worker_count(raw: Option<&std::ffi::OsStr>) -> Result<usize, StartError> {
    let Some(value) = raw else {
        return Ok(DEFAULT_BOUNCE_WORKERS);
    };
    value
        .to_str()
        .and_then(|text| text.parse().ok())
        .filter(|count| (1..=MAX_BOUNCE_WORKERS).contains(count))
        .ok_or(StartError::Config(
            "TOKENSPEED_DISK_BOUNCE_WORKERS must be in [1, 32]",
        ))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CopyTask {
    pub slot: usize,
    pub direction: Direction,
    pub offset: usize,
    pub caller_address: usize,
    pub len: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CopyDone {
    pub slot: usize,
    pub len: usize,
    pub outcome: Result<(), i32>,
}

pub(crate) struct CopyPool {
    send: Vec<mpsc::SyncSender<CopyTask>>,
    completed: mpsc::Receiver<CopyDone>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl CopyPool {
    pub(crate) fn start(
        bounce: Arc<BounceMemory>,
        shared: Arc<Shared>,
        count: usize,
        depth: usize,
        #[cfg(test)] bounce_copies: Arc<std::sync::atomic::AtomicUsize>,
    ) -> io::Result<Self> {
        let worker_count = count.clamp(1, depth.max(1));
        let (done_tx, completed) = mpsc::channel();
        let affinity = local_affinity();
        let mut pool = Self {
            send: Vec::with_capacity(worker_count),
            completed,
            workers: Vec::with_capacity(worker_count),
        };
        // Each slot has at most one active bounce copy; size each shard to
        // `depth` so `try_send` never blocks regardless of slot distribution.
        let shard_capacity = depth.max(1);
        for index in 0..worker_count {
            let (send, tasks) = mpsc::sync_channel::<CopyTask>(shard_capacity);
            pool.send.push(send);
            let done_tx = done_tx.clone();
            let shared = shared.clone();
            let bounce = bounce.clone();
            #[cfg(test)]
            let bounce_copies = bounce_copies.clone();
            let worker_name = format!("ts-disk-copy-{index}");
            #[cfg(test)]
            crate::executor::check_fail_spawn(&worker_name)?;
            let handle = thread::Builder::new().name(worker_name).spawn(move || {
                if let Some(mask) = affinity {
                    // SAFETY: `mask` is an initialized Linux `cpu_set_t`.
                    let rc = unsafe {
                        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mask)
                    };
                    if rc != 0 {
                        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                            tracing::warn!(
                                error = %io::Error::last_os_error(),
                                "retaining inherited disk bounce worker affinity"
                            );
                        }));
                    }
                }
                while let Ok(task) = tasks.recv() {
                    let copied = panic::catch_unwind(AssertUnwindSafe(|| match task.direction {
                        Direction::Write => {
                            bounce.copy_from_caller(task.offset, task.caller_address, task.len)
                        }
                        Direction::Read => {
                            bounce.copy_to_caller(task.offset, task.caller_address, task.len)
                        }
                    }));
                    let outcome = match copied {
                        Ok(result) => result,
                        Err(payload) => {
                            let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                                tracing::error!(
                                    panic = dispatch::panic_message(payload.as_ref()),
                                    "disk bounce copy worker caught panic"
                                );
                            }));
                            dispatch::discard_panic(payload);
                            Err(libc::EIO)
                        }
                    };
                    #[cfg(test)]
                    if outcome.is_ok() {
                        bounce_copies.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if done_tx
                        .send(CopyDone {
                            slot: task.slot,
                            len: task.len,
                            outcome,
                        })
                        .is_err()
                    {
                        break;
                    }
                    shared.wake();
                }
            })?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    pub(crate) fn submit(&self, task: CopyTask) -> Result<(), CopyTask> {
        self.send[task.slot % self.send.len()]
            .try_send(task)
            .map_err(|err| match err {
                mpsc::TrySendError::Full(task) | mpsc::TrySendError::Disconnected(task) => task,
            })
    }

    pub(crate) fn completed(&self) -> Option<CopyDone> {
        self.completed.try_recv().ok()
    }

    pub(crate) fn wait_completed(&self) -> Option<CopyDone> {
        self.completed.recv().ok()
    }
}

impl Drop for CopyPool {
    fn drop(&mut self) {
        self.send.clear();
        for worker in self.workers.drain(..) {
            let name = worker.thread().name().unwrap_or("<unnamed>").to_owned();
            if let Err(payload) = worker.join() {
                let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                    tracing::error!(
                        worker = name.as_str(),
                        panic = dispatch::panic_message(payload.as_ref()),
                        "disk bounce worker panicked during join"
                    );
                }));
                dispatch::discard_panic(payload);
            }
        }
    }
}

/// Intersect the caller's allowed CPU mask with its current NUMA node's CPUs.
/// Returns `None` when NUMA sysfs topology is unavailable or disjoint, keeping
/// the inherited affinity unchanged.
fn local_affinity() -> Option<libc::cpu_set_t> {
    // SAFETY: zero is a valid empty `cpu_set_t`, filled by `sched_getaffinity`.
    let mut inherited: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut inherited) }
        != 0
    {
        return None;
    }
    // SAFETY: `sched_getcpu` takes no pointers.
    let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).ok()?;
    let node_dir = fs::read_dir(format!("/sys/devices/system/cpu/cpu{cpu}"))
        .ok()?
        .filter_map(Result::ok)
        .find(|entry| {
            entry.file_name().to_str().is_some_and(|name| {
                name.strip_prefix("node")
                    .is_some_and(|suffix| suffix.parse::<usize>().is_ok())
            })
        })?
        .file_name();
    let cpulist = fs::read_to_string(
        std::path::Path::new("/sys/devices/system/node")
            .join(node_dir)
            .join("cpulist"),
    )
    .ok()?;
    parse_numa_cpulist(&cpulist, &inherited)
}

fn parse_numa_cpulist(cpulist: &str, inherited: &libc::cpu_set_t) -> Option<libc::cpu_set_t> {
    let mut local = *inherited;
    // SAFETY: CPU indices are clamped to `CPU_SETSIZE - 1` on initialized masks.
    unsafe {
        libc::CPU_ZERO(&mut local);
        for range in cpulist.trim().split(',').filter(|part| !part.is_empty()) {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let first: usize = first.parse().ok()?;
            let last = last
                .parse::<usize>()
                .ok()?
                .min(libc::CPU_SETSIZE as usize - 1);
            if first > last {
                continue;
            }
            for index in first..=last {
                if libc::CPU_ISSET(index, inherited) {
                    libc::CPU_SET(index, &mut local);
                }
            }
        }
        (libc::CPU_COUNT(&local) != 0).then_some(local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dispatch::Limits, executor::new_eventfd, file::ALIGNMENT, memory::Memory};

    #[test]
    fn worker_count_validates_bounds() {
        assert_eq!(parse_worker_count(None).unwrap(), DEFAULT_BOUNCE_WORKERS);
        assert_eq!(
            parse_worker_count(Some(std::ffi::OsStr::new("1"))).unwrap(),
            1
        );
        assert_eq!(
            parse_worker_count(Some(std::ffi::OsStr::new("32"))).unwrap(),
            32
        );
        assert!(parse_worker_count(Some(std::ffi::OsStr::new("0"))).is_err());
        assert!(parse_worker_count(Some(std::ffi::OsStr::new("33"))).is_err());
        assert!(parse_worker_count(Some(std::ffi::OsStr::new("abc"))).is_err());
    }

    #[test]
    fn numa_cpulist_intersects_with_inherited_mask() {
        // SAFETY: zero is a valid empty mask and indices 2, 5 are within CPU_SETSIZE.
        let mut inherited: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_SET(2, &mut inherited);
            libc::CPU_SET(5, &mut inherited);
        }
        let local = parse_numa_cpulist("0-3,8-11", &inherited).expect("non-empty intersection");
        unsafe {
            assert!(libc::CPU_ISSET(2, &local));
            assert!(!libc::CPU_ISSET(5, &local));
            assert_eq!(libc::CPU_COUNT(&local), 1);
        }
        assert!(parse_numa_cpulist("8-11", &inherited).is_none());
    }

    #[test]
    fn copy_pool_moves_bytes_in_parallel_and_reports_faults() {
        let depth = 8;
        let bounce = Arc::new(BounceMemory::map(depth * ALIGNMENT).unwrap());
        let mut src = Memory::map(depth * ALIGNMENT).unwrap();
        let dst = Memory::map(depth * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth,
                write_depth: depth,
            },
            Some(new_eventfd().unwrap()),
        ));
        let copies = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pool = CopyPool::start(bounce, shared, 4, depth, copies.clone()).unwrap();

        for slot in 0..depth {
            src.write_at(slot * ALIGNMENT, &vec![(slot as u8) + 17; ALIGNMENT]);
        }
        // Phase 1 writes, then Phase 2 reads on the shared completion channel.
        for (direction, base) in [
            (Direction::Write, src.address()),
            (Direction::Read, dst.address()),
        ] {
            for slot in 0..depth {
                pool.submit(CopyTask {
                    slot,
                    direction,
                    offset: slot * ALIGNMENT,
                    caller_address: base + slot * ALIGNMENT,
                    len: ALIGNMENT,
                })
                .unwrap();
            }
            let mut seen = vec![false; depth];
            for _ in 0..depth {
                let done = pool.wait_completed().unwrap();
                assert_eq!(done.outcome, Ok(()));
                assert!(!std::mem::replace(&mut seen[done.slot], true));
            }
        }
        let mut buf = vec![0u8; ALIGNMENT];
        for slot in 0..depth {
            dst.read_at(slot * ALIGNMENT, &mut buf);
            assert_eq!(buf, vec![(slot as u8) + 17; ALIGNMENT]);
        }
        assert_eq!(copies.load(std::sync::atomic::Ordering::Relaxed), 2 * depth);

        // Unmapped caller address returns EFAULT without crashing the worker.
        pool.submit(CopyTask {
            slot: 0,
            direction: Direction::Read,
            offset: 0,
            caller_address: 0,
            len: ALIGNMENT,
        })
        .unwrap();
        assert_eq!(pool.wait_completed().unwrap().outcome, Err(libc::EFAULT));
    }
}
