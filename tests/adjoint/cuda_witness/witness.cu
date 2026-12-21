#include "witness.h"

namespace swg::adj::witness {
__global__ void reverse_level(View u,Bars<real> v,const int* order) {
  int i=threadIdx.x;
  extern __shared__ real partial[];
  int j=order[blockIdx.x];
  task(u,v,j,i);
  partial[i]=cap_partial(u,v,j,i);
  __syncthreads();
  if(!i) partial[0]=energy_bar(u,j,partial);
  __syncthreads();
  predictor(u,v,j,i,partial[0]);
}
__global__ void unvisited(View u,Bars<real> v,const int* order) {
  int i=threadIdx.x,q=order[blockIdx.x];
  if(i<u.t.msc) v.cg[q*u.t.msc+i]+=gather(u,v,q,i);
}
void launch(View u,Bars<real> v,const int* order,int n,bool boundary) {
  if(boundary) unvisited<<<n,u.t.msc>>>(u,v,order);
  else reverse_level<<<n,u.t.msc,u.t.msc*sizeof(real)>>>(u,v,order);
}
} // namespace swg::adj::witness
