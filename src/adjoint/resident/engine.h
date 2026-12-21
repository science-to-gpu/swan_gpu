#pragma once
#include "adjoint/exec_cpu/reverse.h"
#include "adjoint/checkpoint/schedule.h"
#include "adjoint/resident/view.h"
#include <memory>

namespace swg::adj::gpu {
struct Options {
  int K=0,groups=1,starts=8;
  Tape tape=Tape::Binomial;
  Mode mode=Mode::discrete;
  int roi=0; // zero for the standalone CUDA witness
  uint64_t device_limit=0,pinned_limit=0;
  const int* group_map=nullptr;
  bool lazy_resident=false;
};
struct Footprint {
  uint64_t ac2_offset=0,col_offset=0,summary_offset=0;
  uint64_t forward=0,resident=0,pinned=0,checkpoints=0,bars=0,workspace=0;
};
Footprint footprint(const cpu::Model&,int batch,int seeds,const Options&);
SwgAdjStatus status(const Counts&);
struct Metrics {
  uint64_t arena=0,plan=0,allocated_bytes=0,pinned=0,late=0,forward_launches=0,reverse_launches=0;
  uint64_t d2d=0,spill_bytes=0;
  int recomputed=0;
  std::vector<int> stops;
  double forward_ms=0,backward_ms=0;
  std::vector<Counts> counts;
};
struct Result {
  SwgAdjStatus status=SWG_ADJ_E_INVALID;
  std::string reason;
  Metrics metrics;
  std::vector<Direction> gradients;
  std::vector<std::vector<real>> outputs;
  std::vector<cpu::Vector> depth;
};
// Borrow model epochs until destruction. Batch members share a certified
// topology and solver options. All endpoints, bars and scratch are owned.
class Engine {
 public:
  Engine(const std::vector<cpu::Request>& requests,Options options);
  // Untaped-first constructor: allocates only M1PosExec + tiny ROI metadata
  // (no cpu::Model or resident adjoint arena until sync_resident() is called).
  Engine(const std::vector<const M1PosInput*>& inputs,const std::vector<const M1PosTables*>& tables,
         const std::vector<cpu::Seed>& loss,Convention convention,const Footprint& planned,Options options);
  ~Engine();
  Engine(const Engine&)=delete;
  Engine& operator=(const Engine&)=delete;
  bool has_resident() const;
  bool try_update_forward(const std::vector<const M1PosInput*>& inputs,
                          const std::vector<const M1PosTables*>& tables,
                          bool depth_changed,bool wind_changed,bool ac2_changed,
                          std::string* why=nullptr);
  bool sync_resident(const std::vector<cpu::Request>& requests);
  // untaped is an explicit validation/timing control, returning no gradients.
  Result run(bool untaped=false,unsigned permutation=0);
  Metrics forward(IO outputs,bool retain,uintptr_t stream);
  Metrics backward(IO cotangents,IO gradients,uintptr_t stream);
  cpu::X download(int index) const;
#ifdef SWG_ADJ_TEST
  bool guard_tripped();
  Result local(const cpu::X& start,const cpu::X& end,int step);
#endif
 private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace swg::adj::gpu
