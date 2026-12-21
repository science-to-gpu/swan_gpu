#pragma once
#include "adjoint/resident/view.h"
#include <cuda_runtime_api.h>

namespace swg::adj::gpu {
struct Dispatch {
  cudaStream_t stream;
  int batch,threads;
  size_t shared,shared_fwd;
  void level(Launch job,bool backward) const;
  int queue_workers(int max_slots,int ntasks,int sm_count,bool backward,bool fast=false) const;
  void sweep_queue(Launch job,QueueState q,QueueSweep sw,int workers,bool backward,bool fast=false) const;
  void boundary(Launch job) const;
  void seed(Launch job,int n,IO io={},bool output=false) const;
  void publish(const Data* cases,int n,int nb,int groups,IO out) const;
  void increments(const Data* cases,int cells,int step) const;
  void check(Launch job,bool last,bool project,int blocks) const;
  void finish_tables(const Data* cases,int cells,int n,int groups,Acc* depths) const;
};
#ifdef SWG_ADJ_TEST
void guard_test(cudaStream_t stream,Slot* slots,int* guards);
#endif
} // namespace swg::adj::gpu
