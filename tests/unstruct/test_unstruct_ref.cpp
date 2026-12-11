// Verbatim SWAN 41.51 .o unstructured routine parity harness (CPU + CUDA, lane stage2-unstruct-exec).
// Links directly against unmodified precompiled $SWG_ROOT_MAIN/oracle/build/serial/*.o
// via tests/unstruct/swan_unstruct_ref_driver.f90 (zero manual Fortran transcription).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/lane.h"
#include "math/bits.h"
#include "unstruct/unstruct_case.h"
#include "unstruct/unstruct_exec.h"
#include "unstruct/unstruct_geom.h"

extern "C" {
void swan_ref_grid_cell(int32_t nv, int32_t nc, const float* vx, const float* vy,
                        const int32_t* vmk, const int32_t* cellv, float pi_in,
                        float* rdx1, float* rdx2, float* rdy1, float* rdy2,
                        float* th1, float* th2, float* cx, float* cy, float* carea,
                        int32_t* vcell_ptr, int32_t* vcell, int32_t* vnext);

void swan_ref_grad_depth_or_k(int32_t nv, int32_t msc_in, int32_t irefr_in, int32_t itfre_in,
                              int32_t icur_in, int32_t pnums32, int32_t kspher_in,
                              float pi_in, float grav_in, float depmin_in, float rearth_in, float yoffs_in,
                              const float* dep2, const float* spcsig,
                              float* dhdx_out, float* dhdy_out, float* dkdx_out, float* dkdy_out);

void swan_ref_grad_vel(int32_t nv, int32_t irefr_in, int32_t itfre_in, int32_t kspher_in,
                       float pi_in, float depmin_in, float rearth_in, float yoffs_in,
                       const float* dep2, const float* ux2, const float* uy2,
                       float* duxdx_out, float* duxdy_out, float* duydx_out, float* duydy_out);

void swan_ref_disp_parm(int32_t nv, int32_t msc_in, const int32_t* vs_in, float grav_in, float depmin_in,
                        const float* dep2, const float* spcsig, float* kwave_out, float* cgo_out);

void swan_ref_propvel_x(int32_t nv, int32_t mdc_in, int32_t msc_in, int32_t icur_in, const int32_t* vs_in,
                        const float* ux2, const float* uy2, const float* cgo_in,
                        const float* ecos, const float* esin, float* cax_out, float* cay_out);

void swan_ref_sweep_sel(int32_t mdc_in, int32_t msc_in, int32_t icur_in, int32_t fulcir_in,
                        const float* cax_in, const float* cay_in, const float* rdx_in, const float* rdy_in,
                        const float* spcsig, int32_t* idcmin_out, int32_t* idcmax_out, int32_t* anybin_out,
                        int32_t* iscmin_out, int32_t* iscmax_out, int32_t* iddlow_out, int32_t* iddtop_out,
                        int32_t* idtot_out, int32_t* isslow_out, int32_t* isstop_out, int32_t* istot_out);

void swan_ref_propvel_s(int32_t nv, int32_t mdc_in, int32_t msc_in, int32_t irefr_in, int32_t itfre_in,
                        int32_t dyndep_in, int32_t icur_in, int32_t kspher_in, const int32_t* vs_in,
                        int32_t iddlow_in, int32_t iddtop_in, float pi_in, float grav_in, float depmin_in,
                        float ddir_in, float frintf_in, float rearth_in, float yoffs_in, double rdtim_in,
                        const float* pnums_in, const float* ux2, const float* uy2,
                        const float* dep1, const float* dep2, const float* cax_in, const float* cay_in,
                        const float* kwave_in, const float* cgo_in, const float* spcsig,
                        const float* ecos, const float* esin, const float* coscos, const float* sincos,
                        const float* sinsin, const float* rdx_in, const float* rdy_in,
                        const float* dhdx, const float* dhdy, const float* dkdx, const float* dkdy,
                        const float* duxdx, const float* duxdy, const float* duydx, const float* duydy,
                        float* cad_out, float* cas_out);

void swan_ref_transp_ac(int32_t nv, int32_t mdc_in, int32_t msc_in, int32_t kspher_in, int32_t nstatc_in,
                        int32_t itermx_in, int32_t irefr_in, int32_t itfre_in, int32_t dyndep_in,
                        int32_t icur_in, int32_t fulcir_in, const int32_t* vs_in, const float* coslat_in,
                        float ddir_in, double rdtim_in, const float* pnums_in,
                        const float* ac2_in, const float* ac1_in, const float* cgo_in,
                        const float* cax_in, const float* cay_in, const float* cad_in, const float* cas_in,
                        const int32_t* anybin_in, const float* rdx_in, const float* rdy_in,
                        const float* spcsig, const float* spcdir, const int32_t* idcmin_in,
                        const int32_t* idcmax_in, const int32_t* iscmin_in, const int32_t* iscmax_in,
                        int32_t iddlow_in, int32_t iddtop_in, int32_t isslow_in, int32_t isstop_in,
                        float* amat_out, float* rhs_out);

void swan_ref_conv_stopc(int32_t nv, int32_t mdc_in, int32_t msc_in, float pi_in, float frintf_in,
                         float ddir_in, const float* pnums_in, const int32_t* active_in,
                         const float* spcsig, const float* ac2_in,
                         float* hscurr, float* hsprev, float* hsdifc,
                         float* tmcurr, float* tmprev, float* tmdifc,
                         float* delhs, float* deltm, float* accur_out);

void swan_ref_conv_accur(int32_t nv, int32_t mdc_in, int32_t msc_in, float pi_in, float frintf_in,
                         float ddir_in, const float* pnums_in, const int32_t* active_in,
                         const float* spcsig, const float* ac2_in,
                         float* hscurr, float* tmcurr,
                         float* delhs, float* deltm, float* accur_out);
}  // extern "C"

namespace {

using namespace swg;
using namespace swg::unstruct;

int64_t diff_f32_arr(const float* a, const float* b, size_t n, const char* tag) {
  int64_t diffs = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t ua = math::detail::f32_to_u32(a[i]);
    const uint32_t ub = math::detail::f32_to_u32(b[i]);
    if (ua != ub) {
      if (diffs == 0) {
        std::fprintf(stderr, "  MISMATCH %s[%zu]: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                     tag, i, a[i], ua, b[i], ub);
      }
      ++diffs;
    }
  }
  return diffs;
}

int64_t diff_i32_arr(const int32_t* a, const int32_t* b, size_t n, const char* tag) {
  int64_t diffs = 0;
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) {
      if (diffs == 0) {
        std::fprintf(stderr, "  MISMATCH %s[%zu]: got=%d ref=%d\n", tag, i, a[i], b[i]);
      }
      ++diffs;
    }
  }
  return diffs;
}

bool test_mesh_routines(const std::string& label, const std::string& cap_path, bool use_cuda) {
  UnstructCase c;
  std::string err;
  if (!load_unstruct_capsule_file(cap_path, &c, &err)) {
    std::fprintf(stderr, "FAIL load %s: %s\n", cap_path.c_str(), err.c_str());
    return false;
  }
  const UnstructParams& p = c.p;
  const int32_t nv = p.nverts;
  const int32_t nc = p.ncells;
  const int32_t nnz = p.nnz;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;

  std::vector<int32_t> cellv_1b(static_cast<size_t>(3 * nc));
  for (int32_t ic = 0; ic < nc; ++ic) {
    cellv_1b[static_cast<size_t>(3 * ic + 0)] = c.cells[static_cast<size_t>(ic)].v[0];
    cellv_1b[static_cast<size_t>(3 * ic + 1)] = c.cells[static_cast<size_t>(ic)].v[1];
    cellv_1b[static_cast<size_t>(3 * ic + 2)] = c.cells[static_cast<size_t>(ic)].v[2];
  }

  // ---- 1. SwanGridCell (verbatim .o vs CPU & CUDA) ----
  std::vector<float> r_rdx1(static_cast<size_t>(3 * nc)), r_rdx2(static_cast<size_t>(3 * nc));
  std::vector<float> r_rdy1(static_cast<size_t>(3 * nc)), r_rdy2(static_cast<size_t>(3 * nc));
  std::vector<float> r_th1(static_cast<size_t>(3 * nc)), r_th2(static_cast<size_t>(3 * nc));
  std::vector<float> r_cx(static_cast<size_t>(nc)), r_cy(static_cast<size_t>(nc)), r_area(static_cast<size_t>(nc));
  std::vector<int32_t> r_vptr(static_cast<size_t>(nv + 1)), r_vcell(static_cast<size_t>(nnz)), r_vnext(static_cast<size_t>(nnz));

  swan_ref_grid_cell(nv, nc, c.vert_x.data(), c.vert_y.data(), c.vmarker.data(), cellv_1b.data(), p.pi,
                     r_rdx1.data(), r_rdx2.data(), r_rdy1.data(), r_rdy2.data(), r_th1.data(), r_th2.data(),
                     r_cx.data(), r_cy.data(), r_area.data(), r_vptr.data(), r_vcell.data(), r_vnext.data());

  int64_t grid_cpu_diffs = 0, grid_gpu_diffs = 0;
  for (int32_t ic = 0; ic < nc; ++ic) {
    const UnstructCellGeom& g = c.cells[static_cast<size_t>(ic)];
    grid_cpu_diffs += diff_f32_arr(&g.cx, &r_cx[static_cast<size_t>(ic)], 1, "cell.cx");
    grid_cpu_diffs += diff_f32_arr(&g.cy, &r_cy[static_cast<size_t>(ic)], 1, "cell.cy");
    grid_cpu_diffs += diff_f32_arr(&g.area, &r_area[static_cast<size_t>(ic)], 1, "cell.area");
    grid_cpu_diffs += diff_f32_arr(g.rdx1, &r_rdx1[static_cast<size_t>(3 * ic)], 3, "cell.rdx1");
    grid_cpu_diffs += diff_f32_arr(g.rdx2, &r_rdx2[static_cast<size_t>(3 * ic)], 3, "cell.rdx2");
    grid_cpu_diffs += diff_f32_arr(g.rdy1, &r_rdy1[static_cast<size_t>(3 * ic)], 3, "cell.rdy1");
    grid_cpu_diffs += diff_f32_arr(g.rdy2, &r_rdy2[static_cast<size_t>(3 * ic)], 3, "cell.rdy2");
    grid_cpu_diffs += diff_f32_arr(g.th1, &r_th1[static_cast<size_t>(3 * ic)], 3, "cell.th1");
    grid_cpu_diffs += diff_f32_arr(g.th2, &r_th2[static_cast<size_t>(3 * ic)], 3, "cell.th2");
  }
  for (int32_t k = 0; k < nnz; ++k) {
    const int32_t got_nxt = c.vnextcell[static_cast<size_t>(k)] + 1;
    if (got_nxt != r_vnext[static_cast<size_t>(k)]) ++grid_cpu_diffs;
  }
  if (use_cuda) {
    std::vector<UnstructCellGeom> g_cells(static_cast<size_t>(nc));
    if (!unstruct_cuda_unit_cell_geom(nv, nc, c.vert_x.data(), c.vert_y.data(), cellv_1b.data(), p.pi,
                                      g_cells.data(), &err)) {
      std::fprintf(stderr, "FAIL CUDA cell_geom: %s\n", err.c_str());
      return false;
    }
    for (int32_t ic = 0; ic < nc; ++ic) {
      const UnstructCellGeom& g = g_cells[static_cast<size_t>(ic)];
      grid_gpu_diffs += diff_f32_arr(&g.cx, &r_cx[static_cast<size_t>(ic)], 1, "gpu.cx");
      grid_gpu_diffs += diff_f32_arr(&g.cy, &r_cy[static_cast<size_t>(ic)], 1, "gpu.cy");
      grid_gpu_diffs += diff_f32_arr(&g.area, &r_area[static_cast<size_t>(ic)], 1, "gpu.area");
      grid_gpu_diffs += diff_f32_arr(g.rdx1, &r_rdx1[static_cast<size_t>(3 * ic)], 3, "gpu.rdx1");
      grid_gpu_diffs += diff_f32_arr(g.rdx2, &r_rdx2[static_cast<size_t>(3 * ic)], 3, "gpu.rdx2");
      grid_gpu_diffs += diff_f32_arr(g.rdy1, &r_rdy1[static_cast<size_t>(3 * ic)], 3, "gpu.rdy1");
      grid_gpu_diffs += diff_f32_arr(g.rdy2, &r_rdy2[static_cast<size_t>(3 * ic)], 3, "gpu.rdy2");
      grid_gpu_diffs += diff_f32_arr(g.th1, &r_th1[static_cast<size_t>(3 * ic)], 3, "gpu.th1");
      grid_gpu_diffs += diff_f32_arr(g.th2, &r_th2[static_cast<size_t>(3 * ic)], 3, "gpu.th2");
    }
  }
  std::printf("[%s] SwanGridCell: cpu_diffs=%lld gpu_diffs=%lld\n",
              label.c_str(), static_cast<long long>(grid_cpu_diffs), static_cast<long long>(grid_gpu_diffs));
  if (grid_cpu_diffs != 0 || grid_gpu_diffs != 0) return false;

  // ---- 2. SwanGradDepthorK (PNUMS(32) = 0 and PNUMS(32) = 1) ----
  const float* dep2 = c.init_compda.data() + static_cast<int64_t>(p.jdp2) * nv;
  for (int32_t p32 = 0; p32 <= 1; ++p32) {
    std::vector<float> r_hx(static_cast<size_t>(nv)), r_hy(static_cast<size_t>(nv));
    std::vector<float> r_kx(static_cast<size_t>(nv) * static_cast<size_t>(msc));
    std::vector<float> r_ky(static_cast<size_t>(nv) * static_cast<size_t>(msc));
    swan_ref_grad_depth_or_k(nv, msc, 1, 1, 0, p32, p.kspher, p.pi, p.grav, p.depmin, p.rearth, p.yoffs,
                             dep2, c.spcsig.data(), r_hx.data(), r_hy.data(), r_kx.data(), r_ky.data());

    std::vector<float> c_hx(static_cast<size_t>(nv)), c_hy(static_cast<size_t>(nv));
    std::vector<float> c_kx(static_cast<size_t>(nv) * static_cast<size_t>(msc));
    std::vector<float> c_ky(static_cast<size_t>(nv) * static_cast<size_t>(msc));
    for (int32_t iv = 0; iv < nv; ++iv) {
      unstruct_grad_depth_or_k<false>(
          iv, msc, 1, 1, 0, p32, p.kspher, p.depmin, p.grav, p.degrad, p.lendeg, p.yoffs,
          c.vcell_ptr.data(), c.vcell.data(), c.vnextcell.data(), c.vmarker.data(),
          c.vert_y.data(), nullptr, c.cells.data(), dep2, c.spcsig.data(), kUnsMutNone,
          c_hx[static_cast<size_t>(iv)], c_hy[static_cast<size_t>(iv)],
          &c_kx[static_cast<size_t>(iv) * static_cast<size_t>(msc)],
          &c_ky[static_cast<size_t>(iv) * static_cast<size_t>(msc)]);
    }
    int64_t cd = diff_f32_arr(c_hx.data(), r_hx.data(), static_cast<size_t>(nv), "grad.dhdx") +
                 diff_f32_arr(c_hy.data(), r_hy.data(), static_cast<size_t>(nv), "grad.dhdy") +
                 diff_f32_arr(c_kx.data(), r_kx.data(), r_kx.size(), "grad.dkdx") +
                 diff_f32_arr(c_ky.data(), r_ky.data(), r_ky.size(), "grad.dkdy");
    int64_t gd = 0;
    if (use_cuda) {
      std::vector<float> g_hx(static_cast<size_t>(nv)), g_hy(static_cast<size_t>(nv));
      std::vector<float> g_kx(r_kx.size()), g_ky(r_ky.size());
      if (!unstruct_cuda_unit_grad_depth_or_k(nv, msc, 1, 1, 0, p32, p.kspher, p.depmin, p.grav,
                                              p.degrad, p.lendeg, p.yoffs, c.vcell_ptr.data(),
                                              c.vcell.data(), c.vnextcell.data(), c.vmarker.data(),
                                              c.vert_y.data(), c.cells.data(), nc, nnz, dep2,
                                              c.spcsig.data(), g_hx.data(), g_hy.data(), g_kx.data(), g_ky.data(), &err)) {
        std::fprintf(stderr, "FAIL CUDA grad_depth: %s\n", err.c_str());
        return false;
      }
      gd = diff_f32_arr(g_hx.data(), r_hx.data(), static_cast<size_t>(nv), "gpu.dhdx") +
           diff_f32_arr(g_hy.data(), r_hy.data(), static_cast<size_t>(nv), "gpu.dhdy") +
           diff_f32_arr(g_kx.data(), r_kx.data(), r_kx.size(), "gpu.dkdx") +
           diff_f32_arr(g_ky.data(), r_ky.data(), r_ky.size(), "gpu.dkdy");
    }
    std::printf("[%s] SwanGradDepthorK(p32=%d,kspher=%d): cpu_diffs=%lld gpu_diffs=%lld\n",
                label.c_str(), p32, p.kspher, static_cast<long long>(cd), static_cast<long long>(gd));
    if (cd != 0 || gd != 0) return false;
  }

  // ---- 3. SwanGradVel ----
  std::vector<float> ux2(static_cast<size_t>(nv)), uy2(static_cast<size_t>(nv));
  for (int32_t iv = 0; iv < nv; ++iv) {
    ux2[static_cast<size_t>(iv)] = 0.25f * std::sin(0.01f * static_cast<float>(iv)) + 0.1f;
    uy2[static_cast<size_t>(iv)] = -0.18f * std::cos(0.013f * static_cast<float>(iv)) + 0.05f;
  }
  {
    std::vector<float> r_a(static_cast<size_t>(nv)), r_b(static_cast<size_t>(nv));
    std::vector<float> r_c(static_cast<size_t>(nv)), r_d(static_cast<size_t>(nv));
    swan_ref_grad_vel(nv, 1, 1, p.kspher, p.pi, p.depmin, p.rearth, p.yoffs,
                      dep2, ux2.data(), uy2.data(), r_a.data(), r_b.data(), r_c.data(), r_d.data());
    std::vector<float> ca(static_cast<size_t>(nv)), cb(static_cast<size_t>(nv));
    std::vector<float> cc(static_cast<size_t>(nv)), cd_v(static_cast<size_t>(nv));
    for (int32_t iv = 0; iv < nv; ++iv) {
      unstruct_grad_vel(iv, 1, 1, p.kspher, p.depmin, p.degrad, p.lendeg, p.yoffs,
                        c.vcell_ptr.data(), c.vcell.data(), c.vnextcell.data(), c.vmarker.data(),
                        c.vert_y.data(), nullptr, c.cells.data(), dep2, ux2.data(), uy2.data(),
                        ca[static_cast<size_t>(iv)], cb[static_cast<size_t>(iv)],
                        cc[static_cast<size_t>(iv)], cd_v[static_cast<size_t>(iv)]);
    }
    int64_t cd = diff_f32_arr(ca.data(), r_a.data(), static_cast<size_t>(nv), "vel.duxdx") +
                 diff_f32_arr(cb.data(), r_b.data(), static_cast<size_t>(nv), "vel.duxdy") +
                 diff_f32_arr(cc.data(), r_c.data(), static_cast<size_t>(nv), "vel.duydx") +
                 diff_f32_arr(cd_v.data(), r_d.data(), static_cast<size_t>(nv), "vel.duydy");
    int64_t gd = 0;
    if (use_cuda) {
      std::vector<float> ga(static_cast<size_t>(nv)), gb(static_cast<size_t>(nv));
      std::vector<float> gc(static_cast<size_t>(nv)), gd_v(static_cast<size_t>(nv));
      if (!unstruct_cuda_unit_grad_vel(nv, 1, 1, p.kspher, p.depmin, p.degrad, p.lendeg, p.yoffs,
                                       c.vcell_ptr.data(), c.vcell.data(), c.vnextcell.data(),
                                       c.vmarker.data(), c.vert_y.data(), c.cells.data(), nc, nnz,
                                       dep2, ux2.data(), uy2.data(), ga.data(), gb.data(), gc.data(), gd_v.data(), &err)) {
        std::fprintf(stderr, "FAIL CUDA grad_vel: %s\n", err.c_str());
        return false;
      }
      gd = diff_f32_arr(ga.data(), r_a.data(), static_cast<size_t>(nv), "gpu.duxdx") +
           diff_f32_arr(gb.data(), r_b.data(), static_cast<size_t>(nv), "gpu.duxdy") +
           diff_f32_arr(gc.data(), r_c.data(), static_cast<size_t>(nv), "gpu.duydx") +
           diff_f32_arr(gd_v.data(), r_d.data(), static_cast<size_t>(nv), "gpu.duydy");
    }
    std::printf("[%s] SwanGradVel(kspher=%d): cpu_diffs=%lld gpu_diffs=%lld\n",
                label.c_str(), p.kspher, static_cast<long long>(cd), static_cast<long long>(gd));
    if (cd != 0 || gd != 0) return false;
  }

  // ---- 4. Full Stencil Pipeline: SwanDispParm + SwanPropvelX + SwanSweepSel + SwanPropvelS + SwanTranspAc ----
  // Pick an interior wet cell where all 3 vertices are wet
  int32_t test_cell = -1;
  for (int32_t ic = 0; ic < nc; ++ic) {
    const UnstructCellGeom& g = c.cells[static_cast<size_t>(ic)];
    if (c.vmarker[static_cast<size_t>(g.v[0] - 1)] == 0 &&
        dep2[g.v[0] - 1] > p.depmin && dep2[g.v[1] - 1] > p.depmin && dep2[g.v[2] - 1] > p.depmin) {
      test_cell = ic;
      break;
    }
  }
  if (test_cell < 0) {
    std::fprintf(stderr, "FAIL: no wet interior cell found\n");
    return false;
  }
  const UnstructCellGeom& tc = c.cells[static_cast<size_t>(test_cell)];
  const int32_t vs1[3] = {tc.v[0], tc.v[1], tc.v[2]};
  const int32_t vs0[3] = {tc.v[0] - 1, tc.v[1] - 1, tc.v[2] - 1};
  float rdx[2] = {tc.rdx1[0], tc.rdx2[0]};
  float rdy[2] = {tc.rdy1[0], tc.rdy2[0]};
  float coslat3[3] = {1.0f, 1.0f, 1.0f};
  if (p.kspher > 0) {
    for (int k = 0; k < 3; ++k) coslat3[k] = std::cos(p.degrad * (c.vert_y[static_cast<size_t>(vs0[k])] + p.yoffs));
    rdx[0] = rdx[0] / (coslat3[0] * p.lendeg);
    rdx[1] = rdx[1] / (coslat3[0] * p.lendeg);
    rdy[0] = rdy[0] / p.lendeg;
    rdy[1] = rdy[1] / p.lendeg;
  }

  // Synthesize smooth positive AC2 / AC1 and DEP1
  std::vector<float> ac2(static_cast<size_t>(nv) * static_cast<size_t>(nb), 0.0f);
  std::vector<float> ac1(static_cast<size_t>(nv) * static_cast<size_t>(nb), 0.0f);
  std::vector<float> dep1(static_cast<size_t>(nv), 0.0f);
  for (int32_t iv = 0; iv < nv; ++iv) {
    dep1[static_cast<size_t>(iv)] = dep2[iv] * 0.98f;
    for (int32_t b = 0; b < nb; ++b) {
      ac2[static_cast<size_t>(iv) * static_cast<size_t>(nb) + static_cast<size_t>(b)] =
          1.0e-3f * (1.0f + 0.5f * std::sin(0.07f * static_cast<float>(b + iv)));
      ac1[static_cast<size_t>(iv) * static_cast<size_t>(nb) + static_cast<size_t>(b)] =
          0.9e-3f * (1.0f + 0.4f * std::cos(0.05f * static_cast<float>(b + iv)));
    }
  }
  std::vector<float> spcdir(static_cast<size_t>(mdc) * 6);
  for (int32_t i = 0; i < mdc; ++i) {
    spcdir[static_cast<size_t>(i) + 0 * static_cast<size_t>(mdc)] = c.spcdir_th[static_cast<size_t>(i)];
    spcdir[static_cast<size_t>(i) + 1 * static_cast<size_t>(mdc)] = c.ecos[static_cast<size_t>(i)];
    spcdir[static_cast<size_t>(i) + 2 * static_cast<size_t>(mdc)] = c.esin[static_cast<size_t>(i)];
    spcdir[static_cast<size_t>(i) + 3 * static_cast<size_t>(mdc)] = c.coscos[static_cast<size_t>(i)];
    spcdir[static_cast<size_t>(i) + 4 * static_cast<size_t>(mdc)] = c.sincos[static_cast<size_t>(i)];
    spcdir[static_cast<size_t>(i) + 5 * static_cast<size_t>(mdc)] = c.sinsin[static_cast<size_t>(i)];
  }

  float dhdx = 0.0023f, dhdy = -0.0017f, duxdx = 1e-4f, duxdy = -2e-4f, duydx = 1.5e-4f, duydy = -0.5e-4f;
  std::vector<float> dkdx(static_cast<size_t>(msc), 1.0e-5f), dkdy(static_cast<size_t>(msc), -2.0e-5f);

  struct StencilCase {
    const char* name;
    int32_t icur;
    int32_t nstatc;
    int32_t fulcir;
    int32_t p32;
    int32_t p35;
  };
  const StencilCase scases[] = {
      {"stat_noc", 0, 0, 1, 0, 0},
      {"nstat_cur_cfl", 1, 1, 0, 1, 1},
  };
  for (const auto& sc : scases) {
    UnstructParams tp = p;
    tp.icur = sc.icur;
    tp.nstatc = sc.nstatc;
    tp.itermx = 4;
    tp.rdtim = 0.05;
    tp.fulcir = sc.fulcir;
    tp.irefr = 1;
    tp.itfre = 1;
    tp.dyndep = 0;
    tp.pnums[5] = 0.5f;   // CDD
    tp.pnums[31] = static_cast<float>(sc.p32);
    tp.pnums[34] = static_cast<float>(sc.p35);
    tp.pnums[35] = 0.5f;  // CFL alpha

    // Reference verbatim .o
    std::vector<float> r_kw(static_cast<size_t>(3 * msc)), r_cg(static_cast<size_t>(3 * msc));
    std::vector<float> r_cax(static_cast<size_t>(3 * nb)), r_cay(static_cast<size_t>(3 * nb));
    std::vector<int32_t> r_imin(static_cast<size_t>(msc)), r_imax(static_cast<size_t>(msc));
    std::vector<int32_t> r_any(static_cast<size_t>(nb)), r_smin(static_cast<size_t>(mdc)), r_smax(static_cast<size_t>(mdc));
    int32_t r_dlo = 0, r_dhi = 0, r_dtot = 0, r_slo = 0, r_shi = 0, r_stot = 0;
    std::vector<float> r_cad(static_cast<size_t>(nb)), r_cas(static_cast<size_t>(nb));
    std::vector<float> r_amat(static_cast<size_t>(5 * nb)), r_rhs(static_cast<size_t>(nb));

    swan_ref_disp_parm(nv, msc, vs1, tp.grav, tp.depmin, dep2, c.spcsig.data(), r_kw.data(), r_cg.data());
    swan_ref_propvel_x(nv, mdc, msc, tp.icur, vs1, ux2.data(), uy2.data(), r_cg.data(),
                       c.ecos.data(), c.esin.data(), r_cax.data(), r_cay.data());
    swan_ref_sweep_sel(mdc, msc, tp.icur, tp.fulcir, r_cax.data(), r_cay.data(), rdx, rdy, c.spcsig.data(),
                       r_imin.data(), r_imax.data(), r_any.data(), r_smin.data(), r_smax.data(),
                       &r_dlo, &r_dhi, &r_dtot, &r_slo, &r_shi, &r_stot);
    swan_ref_propvel_s(nv, mdc, msc, tp.irefr, tp.itfre, tp.dyndep, tp.icur, tp.kspher, vs1, r_dlo, r_dhi,
                       tp.pi, tp.grav, tp.depmin, tp.ddir, tp.frintf, tp.rearth, tp.yoffs, tp.rdtim, tp.pnums,
                       ux2.data(), uy2.data(), dep1.data(), dep2, r_cax.data(), r_cay.data(),
                       r_kw.data(), r_cg.data(), c.spcsig.data(), c.ecos.data(), c.esin.data(),
                       c.coscos.data(), c.sincos.data(), c.sinsin.data(), rdx, rdy,
                       &dhdx, &dhdy, dkdx.data(), dkdy.data(), &duxdx, &duxdy, &duydx, &duydy,
                       r_cad.data(), r_cas.data());
    // TranspAc with icur=0 (STRSD + TranspX; STRSSI not active in our OPTG=5 no-cur path)
    swan_ref_transp_ac(nv, mdc, msc, tp.kspher, tp.nstatc, tp.itermx, tp.irefr, 0, 0, 0, tp.fulcir,
                       vs1, coslat3, tp.ddir, tp.rdtim, tp.pnums, ac2.data(), ac1.data(), r_cg.data(),
                       r_cax.data(), r_cay.data(), r_cad.data(), r_cas.data(), r_any.data(),
                       rdx, rdy, c.spcsig.data(), spcdir.data(), r_imin.data(), r_imax.data(),
                       r_smin.data(), r_smax.data(), r_dlo, r_dhi, r_slo, r_shi, r_amat.data(), r_rhs.data());

    // CPU single-source
    SerialLane lane;
    std::vector<float> c_kw(static_cast<size_t>(3 * msc)), c_cg(static_cast<size_t>(3 * msc));
    std::vector<float> c_cax(static_cast<size_t>(3 * nb)), c_cay(static_cast<size_t>(3 * nb));
    std::vector<int32_t> c_imin(static_cast<size_t>(msc)), c_imax(static_cast<size_t>(msc));
    std::vector<float> c_anyr(static_cast<size_t>(nb));
    std::vector<int32_t> c_any(static_cast<size_t>(nb)), c_smin(static_cast<size_t>(mdc)), c_smax(static_cast<size_t>(mdc));
    std::vector<float> c_cad(static_cast<size_t>(nb)), c_cas(static_cast<size_t>(nb));
    std::vector<float> c_ad(static_cast<size_t>(nb), 0.0f), c_al(static_cast<size_t>(nb), 0.0f),
        c_au(static_cast<size_t>(nb), 0.0f), c_rhs(static_cast<size_t>(nb), 0.0f);

    unstruct_disp_parm(vs0, msc, tp.depmin, tp.grav, dep2, c.spcsig.data(), c_kw.data(), c_cg.data(), lane);
    unstruct_propvel_x(vs0, mdc, msc, tp.icur, c_cg.data(), c.ecos.data(), c.esin.data(),
                       ux2.data(), uy2.data(), c_cax.data(), c_cay.data(), lane);
    const UnstructSweepBounds cb = unstruct_sweep_sel(mdc, msc, tp.icur, tp.fulcir, c_cax.data(), c_cay.data(),
                                                      rdx[0], rdx[1], rdy[0], rdy[1], c_imin.data(), c_imax.data(),
                                                      c_anyr.data(), c_smin.data(), c_smax.data());
    for (int32_t i = 0; i < nb; ++i) c_any[static_cast<size_t>(i)] = (c_anyr[static_cast<size_t>(i)] != 0.0f) ? 1 : 0;
    uint32_t cl1 = 0u, cl2 = 0u;
    unstruct_propvel_s<false>(vs0, mdc, msc, tp.irefr, tp.itfre, tp.dyndep, tp.icur, tp.kspher, cb.iddlow, cb.iddtop,
                              tp.depmin, tp.ddir, tp.frintf, tp.pi2, tp.degrad, tp.rearth, tp.yoffs, tp.rdtim,
                              tp.pnums, ux2.data(), uy2.data(), dep1.data(), dep2, c.vert_y.data(), nullptr,
                              c_cax.data(), c_cay.data(), c_kw.data(), c_cg.data(), c.spcsig.data(),
                              c.ecos.data(), c.esin.data(), c.coscos.data(), c.sincos.data(), c.sinsin.data(),
                              rdx[0], rdx[1], rdy[0], rdy[1], dhdx, dhdy, dkdx.data(), dkdy.data(),
                              duxdx, duxdy, duydx, duydy, kUnsMutNone, c_cad.data(), c_cas.data(), cl1, cl2, lane);
    unstruct_transp_x<false>(vs0, mdc, nb, cb.isslow, cb.isstop, tp.kspher, tp.nstatc, tp.itermx, tp.rdtim,
                             coslat3[0], coslat3[1], coslat3[2], rdx[0], rdx[1], rdy[0], rdy[1],
                             c_imin.data(), c_imax.data(), c_cax.data(), c_cay.data(), ac2.data(), ac1.data(),
                             kUnsMutNone, c_ad.data(), c_rhs.data(), lane);
    unstruct_strsd(vs0[0], mdc, nb, cb.isstop, tp.fulcir, tp.ddir, tp.pnums[5],
                   c_imin.data(), c_imax.data(), c_anyr.data(), c_cad.data(), ac2.data(),
                   c_al.data(), c_ad.data(), c_au.data(), c_rhs.data(), lane);

    int64_t cd = diff_f32_arr(c_kw.data(), r_kw.data(), r_kw.size(), "disp.kw") +
                 diff_f32_arr(c_cg.data(), r_cg.data(), r_cg.size(), "disp.cg") +
                 diff_f32_arr(c_cax.data(), r_cax.data(), r_cax.size(), "velx.cax") +
                 diff_f32_arr(c_cay.data(), r_cay.data(), r_cay.size(), "velx.cay") +
                 diff_i32_arr(c_imin.data(), r_imin.data(), r_imin.size(), "sel.imin") +
                 diff_i32_arr(c_imax.data(), r_imax.data(), r_imax.size(), "sel.imax") +
                 diff_i32_arr(c_any.data(), r_any.data(), r_any.size(), "sel.any") +
                 diff_i32_arr(c_smin.data(), r_smin.data(), r_smin.size(), "sel.smin") +
                 diff_i32_arr(c_smax.data(), r_smax.data(), r_smax.size(), "sel.smax") +
                 (cb.iddlow != r_dlo) + (cb.iddtop != r_dhi) + (cb.idtot != r_dtot) +
                 (cb.isslow != r_slo) + (cb.isstop != r_shi) + (cb.istot != r_stot) +
                 diff_f32_arr(c_cad.data(), r_cad.data(), r_cad.size(), "vels.cad") +
                 diff_f32_arr(c_cas.data(), r_cas.data(), r_cas.size(), "vels.cas") +
                 diff_f32_arr(c_ad.data(), r_amat.data(), static_cast<size_t>(nb), "tr.amat_d") +
                 diff_f32_arr(c_al.data(), r_amat.data() + 3 * nb, static_cast<size_t>(nb), "tr.amat_l") +
                 diff_f32_arr(c_au.data(), r_amat.data() + 4 * nb, static_cast<size_t>(nb), "tr.amat_u") +
                 diff_f32_arr(c_rhs.data(), r_rhs.data(), r_rhs.size(), "tr.rhs");

    int64_t gd = 0;
    if (use_cuda) {
      std::vector<float> g_kw(r_kw.size()), g_cg(r_cg.size()), g_cax(r_cax.size()), g_cay(r_cay.size());
      std::vector<int32_t> g_imin(r_imin.size()), g_imax(r_imax.size()), g_any(r_any.size()),
          g_smin(r_smin.size()), g_smax(r_smax.size());
      UnstructSweepBounds gb{};
      std::vector<float> g_cad(r_cad.size()), g_cas(r_cas.size()), g_ad(static_cast<size_t>(nb)),
          g_al(static_cast<size_t>(nb)), g_au(static_cast<size_t>(nb)), g_rhs(static_cast<size_t>(nb));
      if (!unstruct_cuda_unit_stencil_pipeline(tp, vs0, rdx[0], rdx[1], rdy[0], rdy[1],
                                               dhdx, dhdy, dkdx.data(), dkdy.data(),
                                               duxdx, duxdy, duydx, duydy, dep1.data(), dep2,
                                               ux2.data(), uy2.data(), c.vert_y.data(), c.spcsig.data(),
                                               c.ecos.data(), c.esin.data(), c.coscos.data(), c.sincos.data(),
                                               c.sinsin.data(), ac2.data(), ac1.data(),
                                               g_kw.data(), g_cg.data(), g_cax.data(), g_cay.data(),
                                               g_imin.data(), g_imax.data(), g_any.data(), g_smin.data(), g_smax.data(),
                                               &gb, g_cad.data(), g_cas.data(),
                                               g_ad.data(), g_al.data(), g_au.data(), g_rhs.data(), &err)) {
        std::fprintf(stderr, "FAIL CUDA stencil_pipeline: %s\n", err.c_str());
        return false;
      }
      gd = diff_f32_arr(g_kw.data(), r_kw.data(), r_kw.size(), "gpu.kw") +
           diff_f32_arr(g_cg.data(), r_cg.data(), r_cg.size(), "gpu.cg") +
           diff_f32_arr(g_cax.data(), r_cax.data(), r_cax.size(), "gpu.cax") +
           diff_f32_arr(g_cay.data(), r_cay.data(), r_cay.size(), "gpu.cay") +
           diff_i32_arr(g_imin.data(), r_imin.data(), r_imin.size(), "gpu.imin") +
           diff_i32_arr(g_imax.data(), r_imax.data(), r_imax.size(), "gpu.imax") +
           diff_i32_arr(g_any.data(), r_any.data(), r_any.size(), "gpu.any") +
           diff_i32_arr(g_smin.data(), r_smin.data(), r_smin.size(), "gpu.smin") +
           diff_i32_arr(g_smax.data(), r_smax.data(), r_smax.size(), "gpu.smax") +
           (gb.iddlow != r_dlo) + (gb.iddtop != r_dhi) + (gb.idtot != r_dtot) +
           (gb.isslow != r_slo) + (gb.isstop != r_shi) + (gb.istot != r_stot) +
           diff_f32_arr(g_cad.data(), r_cad.data(), r_cad.size(), "gpu.cad") +
           diff_f32_arr(g_cas.data(), r_cas.data(), r_cas.size(), "gpu.cas") +
           diff_f32_arr(g_ad.data(), r_amat.data(), static_cast<size_t>(nb), "gpu.amat_d") +
           diff_f32_arr(g_al.data(), r_amat.data() + 3 * nb, static_cast<size_t>(nb), "gpu.amat_l") +
           diff_f32_arr(g_au.data(), r_amat.data() + 4 * nb, static_cast<size_t>(nb), "gpu.amat_u") +
           diff_f32_arr(g_rhs.data(), r_rhs.data(), r_rhs.size(), "gpu.rhs");
    }
    std::printf("[%s] StencilPipeline(%s): cpu_diffs=%lld gpu_diffs=%lld\n",
                label.c_str(), sc.name, static_cast<long long>(cd), static_cast<long long>(gd));
    if (cd != 0 || gd != 0) return false;
  }

  // ---- 5. SwanConvStopc (2 steps) & SwanConvAccur ----
  std::vector<int32_t> act_i32(static_cast<size_t>(nv));
  for (int32_t i = 0; i < nv; ++i) act_i32[static_cast<size_t>(i)] = c.active[static_cast<size_t>(i)];

  for (int32_t mode = 0; mode <= 1; ++mode) {
    std::vector<float> r_hc(static_cast<size_t>(nv), 0.5f), r_hp(static_cast<size_t>(nv), 0.45f), r_hd(static_cast<size_t>(nv), 0.02f);
    std::vector<float> r_tc(static_cast<size_t>(nv), 6.0f), r_tp(static_cast<size_t>(nv), 5.8f), r_td(static_cast<size_t>(nv), 0.1f);
    std::vector<float> r_dh(static_cast<size_t>(nv)), r_dt(static_cast<size_t>(nv));
    float r_acc = 0.0f;

    std::vector<float> c_hc = r_hc, c_hp = r_hp, c_hd = r_hd, c_tc = r_tc, c_tp = r_tp, c_td = r_td;
    std::vector<float> c_dh(static_cast<size_t>(nv)), c_dt(static_cast<size_t>(nv));
    std::vector<float> g_hc = r_hc, g_hp = r_hp, g_hd = r_hd, g_tc = r_tc, g_tp = r_tp, g_td = r_td;
    std::vector<float> g_dh(static_cast<size_t>(nv)), g_dt(static_cast<size_t>(nv));

    if (mode == 0) {
      swan_ref_conv_accur(nv, mdc, msc, p.pi, p.frintf, p.ddir, p.pnums, act_i32.data(),
                          c.spcsig.data(), ac2.data(), r_hc.data(), r_tc.data(), r_dh.data(), r_dt.data(), &r_acc);
    } else {
      swan_ref_conv_stopc(nv, mdc, msc, p.pi, p.frintf, p.ddir, p.pnums, act_i32.data(),
                          c.spcsig.data(), ac2.data(), r_hc.data(), r_hp.data(), r_hd.data(),
                          r_tc.data(), r_tp.data(), r_td.data(), r_dh.data(), r_dt.data(), &r_acc);
    }

    int32_t nwet = 0, npacc = 0;
    if (mode == 0) {
      float hsm = 0.0f, tmm = 0.0f;
      for (int32_t iv = 0; iv < nv; ++iv) {
        if (c.active[static_cast<size_t>(iv)]) {
          ++nwet;
          hsm = math::detail::add_f(hsm, c_hc[static_cast<size_t>(iv)]);
          tmm = math::detail::add_f(tmm, c_tc[static_cast<size_t>(iv)]);
        }
      }
      hsm = math::detail::div_f(hsm, static_cast<float>(nwet));
      tmm = math::detail::div_f(tmm, static_cast<float>(nwet));
      for (int32_t iv = 0; iv < nv; ++iv) {
        npacc += unstruct_conv_accur_vertex(iv, mdc, msc, p.pi2, p.frintf, p.ddir,
                                            p.pnums[0], p.pnums[14], p.pnums[15], hsm, tmm,
                                            c.active[static_cast<size_t>(iv)], c.spcsig.data(), ac2.data(),
                                            c_hc.data(), c_tc.data(), c_dh.data(), c_dt.data());
      }
    } else {
      for (int32_t iv = 0; iv < nv; ++iv) {
        if (c.active[static_cast<size_t>(iv)]) ++nwet;
        npacc += unstruct_conv_stopc_vertex(iv, mdc, msc, p.pi2, p.frintf, p.ddir,
                                            p.pnums[0], p.pnums[1], p.pnums[2], p.pnums[14], p.pnums[15],
                                            c.active[static_cast<size_t>(iv)], c.spcsig.data(), ac2.data(),
                                            c_hc.data(), c_hp.data(), c_hd.data(),
                                            c_tc.data(), c_tp.data(), c_td.data(), c_dh.data(), c_dt.data());
      }
    }
    const float c_acc = unstruct_conv_pct(npacc, nwet);
    int64_t cd = diff_f32_arr(&c_acc, &r_acc, 1, "conv.accur") +
                 diff_f32_arr(c_hc.data(), r_hc.data(), static_cast<size_t>(nv), "conv.hc") +
                 diff_f32_arr(c_tc.data(), r_tc.data(), static_cast<size_t>(nv), "conv.tc") +
                 diff_f32_arr(c_dh.data(), r_dh.data(), static_cast<size_t>(nv), "conv.dh") +
                 diff_f32_arr(c_dt.data(), r_dt.data(), static_cast<size_t>(nv), "conv.dt");
    if (mode == 1) {
      cd += diff_f32_arr(c_hp.data(), r_hp.data(), static_cast<size_t>(nv), "conv.hp") +
            diff_f32_arr(c_hd.data(), r_hd.data(), static_cast<size_t>(nv), "conv.hd") +
            diff_f32_arr(c_tp.data(), r_tp.data(), static_cast<size_t>(nv), "conv.tp") +
            diff_f32_arr(c_td.data(), r_td.data(), static_cast<size_t>(nv), "conv.td");
    }

    int64_t gd = 0;
    if (use_cuda) {
      float g_acc = 0.0f;
      if (!unstruct_cuda_unit_conv(mode, nv, mdc, msc, p.pi2, p.frintf, p.ddir, p.pnums,
                                   c.active.data(), c.spcsig.data(), ac2.data(),
                                   g_hc.data(), g_hp.data(), g_hd.data(),
                                   g_tc.data(), g_tp.data(), g_td.data(),
                                   g_dh.data(), g_dt.data(), &g_acc, &err)) {
        std::fprintf(stderr, "FAIL CUDA conv: %s\n", err.c_str());
        return false;
      }
      gd = diff_f32_arr(&g_acc, &r_acc, 1, "gpu.accur") +
           diff_f32_arr(g_hc.data(), r_hc.data(), static_cast<size_t>(nv), "gpu.hc") +
           diff_f32_arr(g_tc.data(), r_tc.data(), static_cast<size_t>(nv), "gpu.tc") +
           diff_f32_arr(g_dh.data(), r_dh.data(), static_cast<size_t>(nv), "gpu.dh") +
           diff_f32_arr(g_dt.data(), r_dt.data(), static_cast<size_t>(nv), "gpu.dt");
      if (mode == 1) {
        gd += diff_f32_arr(g_hp.data(), r_hp.data(), static_cast<size_t>(nv), "gpu.hp") +
              diff_f32_arr(g_hd.data(), r_hd.data(), static_cast<size_t>(nv), "gpu.hd") +
              diff_f32_arr(g_tp.data(), r_tp.data(), static_cast<size_t>(nv), "gpu.tp") +
              diff_f32_arr(g_td.data(), r_td.data(), static_cast<size_t>(nv), "gpu.td");
      }
    }
    std::printf("[%s] %s: cpu_diffs=%lld gpu_diffs=%lld accur=%.2f\n",
                label.c_str(), mode == 0 ? "SwanConvAccur" : "SwanConvStopc",
                static_cast<long long>(cd), static_cast<long long>(gd), r_acc);
    if (cd != 0 || gd != 0) return false;
  }

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool use_cuda = false;
  std::string prop_cap, coastal_cap;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--cuda") use_cuda = true;
    else if (a == "--prop" && i + 1 < argc) prop_cap = argv[++i];
    else if (a == "--coastal" && i + 1 < argc) coastal_cap = argv[++i];
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (prop_cap.empty() || coastal_cap.empty()) {
    std::fprintf(stderr, "usage: %s --prop <prop.swgc> --coastal <coastal.swgc> [--cuda]\n", argv[0]);
    return 2;
  }
  if (!test_mesh_routines("Cartesian", prop_cap, use_cuda)) return 1;
  if (!test_mesh_routines("Spherical", coastal_cap, use_cuda)) return 1;
  std::printf("PASS ALL verbatim .o unstructured routine checks (0 bit diffs CPU%s)\n",
              use_cuda ? "+CUDA" : "");
  return 0;
}
