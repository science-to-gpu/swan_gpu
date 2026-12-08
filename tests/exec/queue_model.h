// Explicit-state model checker of the ready-queue protocol (ADR-0001 §5). It executes the REAL
// protocol code — swg::rq_step from src/sched/ready_queue.h — and enumerates every interleaving of
// its steps for W workers on a given DAG. A step makes at most one shared access (asserted), so the
// interleavings of steps are exactly the sequentially consistent executions of the atomics; the
// weak-memory side (which accesses must be atomic, release/acquire) is argued in the ADR.
//
// The task body is modelled with L lanes per worker: after rq_step says Run, each lane "accesses"
// (reads the task's inputs and writes its output) as a separate transition, in any order; the worker
// may take its next protocol step only after the join of all lanes. Checked in every reachable state:
//   I1  order      a lane of task v accesses only when EVERY lane of EVERY predecessor of v is done
//                  (RAW: no partially written input; WAR/WAW: no write under a running predecessor)
//   I2  once       every instance is run at most once; at the end exactly once
//   I3  bounds     no failure code is ever recorded (slot values, counters and the tail stay in range)
//   I4  progress   every state that is not final can make a non-idle step (no deadlock, no livelock:
//                  non-idle steps strictly advance a bounded measure, so every fair run terminates)
//   I5  final      in every final state all workers have exited and rq_final_ok() holds, every counter
//                  is zero and the slots are a permutation of the instances
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include "sched/ready_queue.h"

namespace qm {

constexpr int kMaxN = 12, kMaxW = 4;

struct ModelAtomics {
  static int& accesses() {
    static int n = 0;
    return n;
  }
  static int32_t fetch_add_relaxed(int32_t* p, int32_t v) { ++accesses(); const int32_t o = *p; *p = o + v; return o; }
  static int32_t fetch_sub_acq_rel(int32_t* p, int32_t v) { ++accesses(); const int32_t o = *p; *p = o - v; return o; }
  static int32_t load_acquire(const int32_t* p) { ++accesses(); return *p; }
  static int32_t load_relaxed(const int32_t* p) { ++accesses(); return *p; }
  static void store_release(int32_t* p, int32_t v) { ++accesses(); *p = v; }
  static void store_relaxed(int32_t* p, int32_t v) { ++accesses(); *p = v; }
};

struct Graph {
  int32_t ntasks = 0;                 // tasks of one case
  int32_t ncase = 1;                  // active cases (instances = ntasks * ncase)
  std::vector<std::vector<int32_t>> succ;  // per task, ascending
  bool fixed_form = false;            // successors as [task][2] with -1 padding (needs outdegree <= 2)
};

struct Options {
  int workers = 2, lanes = 2;
  int32_t mutant = 0;       // kRqMut*
  bool drop_join = false;   // wrapper mutant: the leader takes its next step after its own lane only
  uint64_t max_states = 20000000;
};

struct Result {
  bool ok = false;
  uint64_t states = 0, transitions = 0, finals = 0;
  std::string violation;    // first violation; empty when ok
};

struct State {
  int32_t ctl[swg::kRqCtlWords];
  int32_t slot[kMaxN], indeg[kMaxN];
  int8_t pc[kMaxW];
  int32_t ticket[kMaxW], inst[kMaxW], base[kMaxW], cur[kMaxW], end[kMaxW], ready[kMaxW], pub[kMaxW], err[kMaxW];
  uint8_t running[kMaxW];   // the worker waits for the join of its task's lanes
  uint8_t started[kMaxN], lanes_done[kMaxN], runs[kMaxN];
};

class Model {
 public:
  Model(const Graph& g, const Options& o) : g_(g), o_(o) {
    n_ = g.ntasks * g.ncase;
    indeg0_.assign(static_cast<size_t>(g.ntasks), 0);
    pred_.assign(static_cast<size_t>(g.ntasks), {});
    for (int32_t t = 0; t < g.ntasks; ++t)
      for (int32_t s : g.succ[static_cast<size_t>(t)]) {
        ++indeg0_[static_cast<size_t>(s)];
        pred_[static_cast<size_t>(s)].push_back(t);
      }
    for (int32_t t = 0; t < g.ntasks; ++t)
      if (indeg0_[static_cast<size_t>(t)] == 0) roots_.push_back(t);
    if (g.fixed_form) {
      succ_.assign(static_cast<size_t>(g.ntasks) * 2, -1);
      for (int32_t t = 0; t < g.ntasks; ++t)
        for (size_t i = 0; i < g.succ[static_cast<size_t>(t)].size(); ++i) succ_[static_cast<size_t>(t) * 2 + i] = g.succ[static_cast<size_t>(t)][i];
    } else {
      succ_ptr_.assign(1, 0);
      for (int32_t t = 0; t < g.ntasks; ++t) {
        for (int32_t s : g.succ[static_cast<size_t>(t)]) succ_.push_back(s);
        succ_ptr_.push_back(static_cast<int32_t>(succ_.size()));
      }
      if (succ_.empty()) succ_.push_back(-1);  // a valid pointer for an edge-free graph
    }
  }

  Result run() {
    Result r;
    if (n_ > kMaxN || o_.workers > kMaxW || o_.lanes > 8) {
      r.violation = "model too large";
      return r;
    }
    State s0;
    std::memset(&s0, 0, sizeof s0);
    const int32_t nroots = static_cast<int32_t>(roots_.size());
    s0.ctl[swg::kRqTail] = nroots * g_.ncase;
    for (int32_t i = 0; i < n_; ++i) {
      s0.slot[i] = swg::rq_seed_slot(i, roots_.data(), nroots, g_.ntasks, g_.ncase);
      s0.indeg[i] = indeg0_[static_cast<size_t>(i % g_.ntasks)];
    }
    for (int w = 0; w < o_.workers; ++w) s0.pc[w] = swg::kRqPcTake;
    std::vector<State> stack{s0};
    seen_.clear();
    seen_.insert(key(s0));
    while (!stack.empty() && r.violation.empty()) {
      const State s = stack.back();
      stack.pop_back();
      ++r.states;
      if (r.states > o_.max_states) {
        r.violation = "state limit exceeded";
        break;
      }
      bool progress = false, any = false;
      for (int w = 0; w < o_.workers && r.violation.empty(); ++w) {
        if (s.running[w]) {
          if (joined(s, s.inst[w])) {  // join: the worker may take protocol steps again
            State t = s;
            t.running[w] = 0;
            push(t, &stack, &r);
            progress = any = true;
          }
          continue;
        }
        if (s.pc[w] == swg::kRqPcExit) continue;
        State t = s;
        const int32_t res = step(&t, w, &r);
        any = true;
        if (res != swg::kRqStepIdle) progress = true;
        if (res == swg::kRqStepRun) {
          const int32_t v = t.inst[w];
          if (t.runs[v]++ != 0) r.violation = "I2 instance " + std::to_string(v) + " is run twice";
          t.started[v] = 1;
          t.running[w] = 1;
        }
        if (r.violation.empty()) push(t, &stack, &r);
      }
      // lanes of started tasks, in any order
      for (int32_t v = 0; v < n_ && r.violation.empty(); ++v) {
        if (!s.started[v]) continue;
        for (int l = 0; l < o_.lanes; ++l) {
          if (s.lanes_done[v] & (1u << l)) continue;
          const int32_t base = v - v % g_.ntasks;
          for (int32_t p : pred_[static_cast<size_t>(v % g_.ntasks)])
            if (s.lanes_done[base + p] != full())
              r.violation = "I1 lane " + std::to_string(l) + " of instance " + std::to_string(v) + " accesses while predecessor " +
                            std::to_string(base + p) + " is not complete";
          State t = s;
          t.lanes_done[v] = static_cast<uint8_t>(t.lanes_done[v] | (1u << l));
          push(t, &stack, &r);
          progress = any = true;
        }
      }
      if (!r.violation.empty()) break;
      if (!any) {
        ++r.finals;
        check_final(s, &r);
      } else if (!progress && !idle_closure_progresses(s)) {
        r.violation = "I4 no progress possible: " + describe(s);
      }
    }
    r.ok = r.violation.empty();
    return r;
  }

 private:
  uint8_t full() const { return static_cast<uint8_t>((1u << o_.lanes) - 1u); }
  bool joined(const State& s, int32_t v) const { return o_.drop_join ? (s.lanes_done[v] & 1u) != 0 : s.lanes_done[v] == full(); }
  std::string key(const State& s) const { return std::string(reinterpret_cast<const char*>(&s), sizeof s); }
  void push(const State& t, std::vector<State>* stack, Result* r) {
    ++r->transitions;
    if (seen_.insert(key(t)).second) stack->push_back(t);
  }
  swg::RqShared shared(State* s) const {
    swg::RqShared q;
    q.ctl = s->ctl;
    q.slot = s->slot;
    q.indeg = s->indeg;
    q.indeg0 = indeg0_.data();
    q.succ_ptr = g_.fixed_form ? nullptr : succ_ptr_.data();
    q.succ = succ_.data();
    q.ntasks = g_.ntasks;
    q.n = n_;
    q.poll_check_mask = 0;  // look at the error word after every empty poll
    q.poll_limit = 0;       // no stall counter: keeps the state space finite
    q.mutant = o_.mutant;
    return q;
  }
  // one rq_step of worker w on state *s
  int32_t step(State* s, int w, Result* r) const {
    swg::RqWorker k;
    k.pc = s->pc[w];
    k.ticket = s->ticket[w];
    k.inst = s->inst[w];
    k.base = s->base[w];
    k.cur = s->cur[w];
    k.end = s->end[w];
    k.ready = s->ready[w];
    k.pub = s->pub[w];
    k.err = s->err[w];
    const swg::RqShared q = shared(s);
    ModelAtomics::accesses() = 0;
    const int32_t res = swg::rq_step<ModelAtomics>(k, q);
    if (ModelAtomics::accesses() > 1) r->violation = "a protocol step made more than one shared access";
    if (s->ctl[swg::kRqError] != swg::kRqOk && r->violation.empty())
      r->violation = "I3 failure code " + std::to_string(s->ctl[swg::kRqError]) + " recorded";
    s->pc[w] = static_cast<int8_t>(k.pc);
    s->ticket[w] = k.ticket;
    s->inst[w] = k.inst;
    s->base[w] = k.base;
    s->cur[w] = k.cur;
    s->end[w] = k.end;
    s->ready[w] = k.ready;
    s->pub[w] = k.pub;
    s->err[w] = k.err;
    return res;
  }
  // From a state whose enabled transitions are all idle: idle steps only move waiting workers between
  // POLL and CHECK. Progress exists iff some state of that closure has a non-idle step.
  bool idle_closure_progresses(const State& s0) const {
    std::vector<State> stack{s0};
    std::unordered_set<std::string> seen{key(s0)};
    while (!stack.empty()) {
      const State s = stack.back();
      stack.pop_back();
      for (int w = 0; w < o_.workers; ++w) {
        if (s.running[w] || s.pc[w] == swg::kRqPcExit) continue;
        State t = s;
        Result dummy;
        if (step(&t, w, &dummy) != swg::kRqStepIdle) return true;
        if (seen.insert(key(t)).second) stack.push_back(t);
      }
    }
    return false;
  }
  void check_final(const State& s, Result* r) const {
    for (int w = 0; w < o_.workers; ++w)
      if (s.pc[w] != swg::kRqPcExit || s.running[w]) {
        r->violation = "I5 final state with a worker that has not exited: " + describe(s);
        return;
      }
    if (!swg::rq_final_ok(s.ctl, n_, o_.workers)) {
      r->violation = "I5 final counters wrong: " + describe(s);
      return;
    }
    std::vector<int> hit(static_cast<size_t>(n_), 0);
    for (int32_t i = 0; i < n_; ++i) {
      if (s.runs[i] != 1 || s.lanes_done[i] != full() || s.indeg[i] != 0 || s.slot[i] < 0 || s.slot[i] >= n_) {
        r->violation = "I5 instance " + std::to_string(i) + " not run exactly once to completion: " + describe(s);
        return;
      }
      ++hit[static_cast<size_t>(s.slot[i])];
    }
    for (int32_t i = 0; i < n_; ++i)
      if (hit[static_cast<size_t>(i)] != 1) {
        r->violation = "I5 slots are not a permutation of the instances: " + describe(s);
        return;
      }
  }
  std::string describe(const State& s) const {
    std::string d = "head " + std::to_string(s.ctl[swg::kRqHead]) + " tail " + std::to_string(s.ctl[swg::kRqTail]) + " done " +
                    std::to_string(s.ctl[swg::kRqDone]) + " error " + std::to_string(s.ctl[swg::kRqError]) + " pc";
    for (int w = 0; w < o_.workers; ++w) d += " " + std::to_string(s.pc[w]) + (s.running[w] ? "r" : "");
    d += " runs";
    for (int32_t i = 0; i < n_; ++i) d += " " + std::to_string(s.runs[i]);
    return d;
  }

  Graph g_;
  Options o_;
  int32_t n_ = 0;
  std::vector<int32_t> indeg0_, roots_, succ_ptr_, succ_;
  std::vector<std::vector<int32_t>> pred_;
  std::unordered_set<std::string> seen_;
};

inline Result check(const Graph& g, const Options& o) { return Model(g, o).run(); }

}  // namespace qm
