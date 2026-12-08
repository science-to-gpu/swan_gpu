// Ready-queue protocol of executor (4), design §4.5 "Queue admission"; argument and proofs:
// docs/adr/ADR-0001-ready-queue.md. SINGLE SOURCE: the step function below is the protocol. It runs
//   * in the CUDA queue kernel (atomics = device-scope built-ins with explicit memory orders),
//   * in the exhaustive model checker tests/exec/test_queue_model.cpp, which enumerates every
//     interleaving of rq_step calls on small graphs (each call makes at most ONE shared access), and
//   * in the host-thread stress test tests/exec/test_queue_threads.cpp under ThreadSanitizer.
//
// Shared state of one sweep (N = tasks per case x active cases; every word int32):
//   ctl[kRqHead]  tickets handed out. A worker owns the ticket its fetch-add returned.
//   ctl[kRqTail]  queue slots reserved. A reservation is NOT a publication.
//   slot[N]       ticket → task instance; kRqEmpty until the instance is published. Append only: one
//                 enqueue per task per sweep, so there is no wrap, no reuse and no ABA.
//   indeg[N]      predecessors of an instance that have not arrived yet.
//   ctl[kRqDone]  completed instances (evidence; termination does not depend on it).
//   ctl[kRqError] sticky failure code; a nonzero value fails the sweep (fail closed, never repaired).
// Seeding (one thread per word, before any worker runs): head = 0, tail = number of roots, slot[i] =
// i-th root for i < tail and kRqEmpty above, indeg = initial indegree, done = error = 0.
//
// Worker loop (pc):
//   TAKE     t = fetch_add(head). t >= N: all N tickets belong to other workers → EXIT. No decision is
//            ever taken from "the queue looks empty": empty and in-flight are indistinguishable, a
//            ticket number is not.
//   POLL     h = load_relaxed(slot[t]) — a hint; empty → poll again (the instance for this ticket is
//            reserved later or published later; the DAG guarantees it comes).
//   ACQUIRE  v = load_acquire(slot[t]) once the hint is non-empty. The worker RUNS v: the caller
//            executes the task with every lane and joins all lanes before the next step.
//   ARRIVE   for each successor s: old = fetch_sub_acq_rel(indeg[s]). The acquire/release chain on
//            indeg[s] carries EVERY predecessor to the last arrival; old == 1 is the last arrival.
//   RESERVE  i = fetch_add(tail)       (only the last arrival of s gets here: exactly one enqueue of s)
//   PUBLISH  store_release(slot[i], s) (a ticket holder can consume s only after this store)
//   DONE     fetch_add(done); back to TAKE.
// Memory orders are the minimum each step needs; ADR-0001 derives them.
#pragma once
#include "core/fn.h"

namespace swg {

constexpr int32_t kRqEmpty = -1;
enum : int32_t { kRqHead = 0, kRqTail = 1, kRqDone = 2, kRqError = 3, kRqCtlWords = 4 };
enum : int32_t {
  kRqOk = 0,
  kRqErrSlotValue = 1,     // a published slot holds something that is not an instance
  kRqErrUnderflow = 2,     // a dependency counter was decremented below zero (more arrivals than edges)
  kRqErrTailOverflow = 3,  // more enqueues than instances
  kRqErrStall = 4,         // a ticket was not served within the poll limit
};
// Test-only protocol mutants (never set by an executor; the proofs must reject each of them).
enum : int32_t {
  kRqMutEarlyPublish = 1,     // enqueue a successor at its FIRST arrival instead of the last
  kRqMutUnpublishedRead = 2,  // treat a reserved slot as published (reservation = publication)
  kRqMutEmptyExit = 4,        // a worker that finds its slot empty exits (empty = done)
};

struct RqShared {
  int32_t* ctl;
  int32_t* slot;
  int32_t* indeg;
  const int32_t* indeg0;    // per task: initial indegree (immutable)
  const int32_t* succ_ptr;  // explicit successors: CSR over the tasks of one case; nullptr = fixed form
  const int32_t* succ;      // explicit: CSR targets; fixed form: [task][2], -1 = no successor
  int32_t ntasks;           // tasks per case
  int32_t n;                // instances of this sweep (ntasks x active cases)
  int32_t poll_check_mask;  // an idle worker reads the error word every (mask + 1) empty polls
  int32_t poll_limit;       // > 0: empty polls of one ticket before the worker reports a stall
  int32_t mutant;
};

enum : int32_t { kRqPcTake = 0, kRqPcPoll, kRqPcAcquire, kRqPcCheck, kRqPcArrive, kRqPcReserve, kRqPcPublish, kRqPcDone, kRqPcFail, kRqPcExit };
// Result of one step: Again = call again; Idle = the step found nothing to do (empty poll);
// Run = execute instance w.inst now, join all lanes, then call again; Exit = this worker is finished.
enum : int32_t { kRqStepAgain = 0, kRqStepIdle = 1, kRqStepRun = 2, kRqStepExit = 3 };

struct RqWorker {
  int32_t pc = kRqPcTake;
  int32_t ticket = 0, inst = 0, base = 0, cur = 0, end = 0, ready = 0, pub = 0, polls = 0, err = 0;
  uint32_t empty_polls = 0, atomics = 0;  // statistics (local)
};

// A = atomics policy: fetch_add_relaxed, fetch_sub_acq_rel, load_acquire, load_relaxed, store_release,
// store_relaxed on int32 words.
template <class A>
SWG_FN int32_t rq_step(RqWorker& w, const RqShared& q) {
  switch (w.pc) {
    case kRqPcTake: {
      const int32_t t = A::fetch_add_relaxed(&q.ctl[kRqHead], 1);
      ++w.atomics;
      w.ticket = t;
      if (t < 0 || t >= q.n) {
        w.pc = kRqPcExit;
        return kRqStepExit;
      }
      w.polls = 0;
      w.pc = kRqPcPoll;
      return kRqStepAgain;
    }
    case kRqPcPoll: {
      // HINT only (relaxed): "empty" means look again later; anything else means take the acquire
      // load. The value of this load is never used as an instance.
      const int32_t h = A::load_relaxed(&q.slot[w.ticket]);
      ++w.atomics;
      if (h == kRqEmpty && !(q.mutant & kRqMutUnpublishedRead)) {
        if (q.mutant & kRqMutEmptyExit) {
          w.pc = kRqPcExit;
          return kRqStepExit;
        }
        ++w.empty_polls;
        if (q.poll_limit > 0 && ++w.polls > q.poll_limit) {
          w.err = kRqErrStall;
          w.pc = kRqPcFail;
          return kRqStepAgain;
        }
        if ((w.empty_polls & static_cast<uint32_t>(q.poll_check_mask)) == 0u) w.pc = kRqPcCheck;
        return kRqStepIdle;
      }
      w.pc = kRqPcAcquire;
      return kRqStepAgain;
    }
    case kRqPcAcquire: {
      // The acquire load that reads the published value synchronises with the publisher's release store.
      const int32_t v = A::load_acquire(&q.slot[w.ticket]);
      ++w.atomics;
      if (v == kRqEmpty && !(q.mutant & kRqMutUnpublishedRead)) {  // not reachable after a non-empty hint (the slot is written once); handled anyway
        w.pc = kRqPcPoll;
        return kRqStepIdle;
      }
      if (v < 0 || v >= q.n) {  // bounded, checked index: never used unchecked
        w.err = kRqErrSlotValue;
        w.pc = kRqPcFail;
        return kRqStepAgain;
      }
      w.inst = v;
      const int32_t task = v % q.ntasks;
      w.base = v - task;
      if (q.succ_ptr) {
        w.cur = q.succ_ptr[task];
        w.end = q.succ_ptr[task + 1];
      } else {
        w.cur = 2 * task;
        w.end = 2 * task + 2;
      }
      w.pc = kRqPcArrive;
      return kRqStepRun;
    }
    case kRqPcCheck: {
      const int32_t e = A::load_relaxed(&q.ctl[kRqError]);
      ++w.atomics;
      if (e != kRqOk) {
        w.pc = kRqPcExit;
        return kRqStepExit;
      }
      w.pc = kRqPcPoll;
      return kRqStepIdle;
    }
    case kRqPcArrive: {
      while (w.cur < w.end && q.succ[w.cur] < 0) ++w.cur;  // unused entries of the fixed form
      if (w.cur == w.end) {
        w.pc = kRqPcDone;
        return kRqStepAgain;
      }
      const int32_t stask = q.succ[w.cur];
      const int32_t s = w.base + stask;
      ++w.cur;
      const int32_t old = A::fetch_sub_acq_rel(&q.indeg[s], 1);
      ++w.atomics;
      if (old < 1) {
        w.err = kRqErrUnderflow;
        w.pc = kRqPcFail;
        return kRqStepAgain;
      }
      const bool last = (q.mutant & kRqMutEarlyPublish) ? old == q.indeg0[stask] : old == 1;
      if (last) {
        w.ready = s;
        w.pc = kRqPcReserve;
      }
      return kRqStepAgain;
    }
    case kRqPcReserve: {
      const int32_t i = A::fetch_add_relaxed(&q.ctl[kRqTail], 1);
      ++w.atomics;
      if (i < 0 || i >= q.n) {
        w.err = kRqErrTailOverflow;
        w.pc = kRqPcFail;
        return kRqStepAgain;
      }
      w.pub = i;
      w.pc = kRqPcPublish;
      return kRqStepAgain;
    }
    case kRqPcPublish: {
      A::store_release(&q.slot[w.pub], w.ready);
      ++w.atomics;
      w.pc = kRqPcArrive;
      return kRqStepAgain;
    }
    case kRqPcDone: {
      A::fetch_add_relaxed(&q.ctl[kRqDone], 1);
      ++w.atomics;
      w.pc = kRqPcTake;
      return kRqStepAgain;
    }
    case kRqPcFail: {
      A::store_relaxed(&q.ctl[kRqError], w.err);
      ++w.atomics;
      w.pc = kRqPcExit;
      return kRqStepExit;
    }
    default:
      return kRqStepExit;
  }
}

// Cardinality (fail closed, checked on the host before anything is allocated or launched —
// src/backend/exec_limits.h plan_resident / exec_shape): every index of the protocol is an int32, so
//   N = tasks per case x active cases        <= INT32_MAX
//   N + workers (final value of ctl[kRqHead]) <= INT32_MAX   (each worker takes one ticket >= N and leaves)
//   successor entries (CSR targets, or 2 x tasks + 2 in the fixed form) <= INT32_MAX
// The helpers below nevertheless compute in 64 bits: they stay correct at the limits.

// Seed value of queue slot i for `nactive` active cases: the roots of case slot c occupy
// [c*nroots, (c+1)*nroots). Shared by the device seed kernel, the model checker and the host test.
SWG_FN int32_t rq_seed_slot(int32_t i, const int32_t* roots, int32_t nroots, int32_t ntasks, int32_t nactive) {
  if (nroots <= 0 || i < 0 || static_cast<int64_t>(i) >= static_cast<int64_t>(nroots) * nactive) return kRqEmpty;
  return static_cast<int32_t>(static_cast<int64_t>(i / nroots) * ntasks + roots[i % nroots]);
}

// End-of-sweep invariant of a correct run with `workers` workers: every instance enqueued, dequeued and
// completed exactly once, every worker left on its first ticket >= n, no failure recorded.
SWG_FN bool rq_final_ok(const int32_t* ctl, int32_t n, int32_t workers) {
  return static_cast<int64_t>(ctl[kRqHead]) == static_cast<int64_t>(n) + workers && ctl[kRqTail] == n && ctl[kRqDone] == n && ctl[kRqError] == kRqOk;
}

}  // namespace swg
