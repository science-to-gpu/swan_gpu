// R1 10^6-pt DCTA VRAM proof (lane m1b-m1pos-integrate):
// Commits a real single-allocation CUDA arena for a 1,000,000-point grid (1000x1000) with ALL M1b physics
// enabled (SBOT + SSURF + WIND + WCAP frozen-P + SPH + DIA + DCTA on-the-fly QTL2) for BOTH (36x32) and (36x31),
// measuring actual cudaMemGetInfo delta & arena_bytes (target: <= 7.2 GB!), PLUS verifying on-the-fly QTL2
// bitwise parity against stored host FAC3WW QTRI2 on sampled wet points!
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

#include "core/lane.h"
#include "phys/triad.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"

namespace {

uint32_t fbits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

struct Result {
  bool ok = false;
  int32_t npoint = 0, mdc = 0, msc = 0;
  uint64_t arena_bytes = 0;
  uint64_t cuda_used_delta = 0;
  double arena_gb = 0.0;
  int64_t qtl2_checked = 0, qtl2_diffs = 0;
  bool stored_qtl2 = false;
  bool smem_tile = false;
  std::string err;
};

Result run_shape(int32_t mxc, int32_t myc, int32_t mdc, int32_t msc, const std::string& backend) {
  Result r;
  r.mdc = mdc;
  r.msc = msc;
  const int32_t mcgrd = mxc * myc + 1;  // slot 1 permanent dry + 1,000,000 wet points
  r.npoint = mcgrd;

  std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc) * static_cast<size_t>(myc));
  std::vector<float> xc(static_cast<size_t>(mxc) * static_cast<size_t>(myc));
  std::vector<float> yc(static_cast<size_t>(mxc) * static_cast<size_t>(myc));
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t idx = static_cast<size_t>(ix) + static_cast<size_t>(iy) * static_cast<size_t>(mxc);
      kgrpnt[idx] = static_cast<int32_t>(idx) + 2;
      xc[idx] = static_cast<float>(ix) * 0.001f;
      yc[idx] = static_cast<float>(iy) * 0.001f;
    }
  }
  const float pi = 3.14159265f;
  const float f0 = 0.0521f, f1 = 1.0f;
  const float fr = std::pow(f1 / f0, 1.f / static_cast<float>(msc - 1));
  std::vector<float> spcsig(static_cast<size_t>(msc)), sigpow(static_cast<size_t>(6 * msc));
  for (int32_t is = 0; is < msc; ++is) {
    const float s = 2.f * pi * f0 * std::pow(fr, static_cast<float>(is));
    spcsig[static_cast<size_t>(is)] = s;
    for (int32_t p = 0; p < 6; ++p)
      sigpow[static_cast<size_t>(p * msc + is)] = std::pow(s, static_cast<float>(p + 1));
  }
  std::vector<float> spcdir(static_cast<size_t>(6 * mdc), 0.f);
  const float ddir = 2.f * pi / static_cast<float>(mdc);
  for (int32_t id = 0; id < mdc; ++id) {
    const float th = (static_cast<float>(id) + 0.5f) * ddir;
    const float c = std::cos(th), s = std::sin(th);
    spcdir[static_cast<size_t>(id)] = th;
    spcdir[static_cast<size_t>(mdc + id)] = c;
    spcdir[static_cast<size_t>(2 * mdc + id)] = s;
    spcdir[static_cast<size_t>(3 * mdc + id)] = c * c;
    spcdir[static_cast<size_t>(4 * mdc + id)] = c * s;
    spcdir[static_cast<size_t>(5 * mdc + id)] = s * s;
  }

  // Keep host RAM lean: only 30 COMPDA columns (fits easily in < 120 MB host RAM) and no host AC2 upload needed for arena commit!
  const int32_t mcmvar = 30;
  std::vector<float> compda(static_cast<size_t>(mcgrd) * static_cast<size_t>(mcmvar), 0.f);
  for (int32_t k = 1; k < mcgrd; ++k) {
    // Realistic coastal shelf bathymetry (2..22 m, avoids exact float32 SND==2.5 boundary)
    const float d = 12.1234f + 9.5f * std::sin(static_cast<float>(k % mxc) * 0.013f) * std::cos(static_cast<float>(k / mxc) * 0.017f);
    compda[static_cast<size_t>(1) * static_cast<size_t>(mcgrd) + static_cast<size_t>(k)] = d;  // JDP1 = 2
    compda[static_cast<size_t>(4) * static_cast<size_t>(mcgrd) + static_cast<size_t>(k)] = d;  // JDP2 = 5
  }

  swg::M1PosInput in;
  swg::TInput& t = in.t;
  t.optg = 1;
  t.mxc = mxc;
  t.myc = myc;
  t.mcgrd = mcgrd;
  t.mdc = mdc;
  t.msc = msc;
  t.mcmvar = mcmvar;
  t.propsc = 1;
  t.propfl = 0;
  t.nstatc = 0;
  t.itermx = 1;
  t.icond = 1;
  t.igen = 3;
  t.kspher = 1;
  t.ibot = 1;
  t.isurf = 1;
  t.iwind = 5;
  t.iwcap = 7;
  t.iquad = 2;
  t.itriad = 5;
  t.ibiph = 1;
  t.irefr = 1;
  t.itfre = 1;
  t.acupda = 1;
  t.brescl = 1;
  t.fulcir = 1;
  t.csetup = 1;
  t.ladds = 0;
  t.itest = 0;
  t.itrace = 0;
  t.out_qb = 0;
  t.depmin = 0.05f;
  t.ddir = ddir;
  t.frintf = std::log(fr);
  t.grav = 9.81f;
  t.pi = pi;
  t.pnums.assign(40, 0.f);
  t.pnums[3] = 98.f;
  t.pnums[19] = 0.1f;
  t.pnums[20] = 1.f;
  t.pnums[27] = 1.f;
  t.pnums[31] = 1.f;
  t.pwtail.assign(10, 0.f);
  t.pwtail[0] = 4.f;
  t.pwtail[3] = 1.f / 3.f;
  t.pwtail[4] = 0.25f;
  t.pwtail[5] = 0.2f;
  t.pwtail[6] = 1.f / 3.f;
  t.pwtail[7] = 0.5f;
  t.jdp1 = 2;
  t.jdp2 = 5;
  t.jubot = 3;
  t.jqb = 4;
  t.jdhs = 6;
  t.jdtm = 20;
  t.jhs = 26;
  t.jursel = 27;
  t.jbiph = 29;
  t.jpbot = 1;
  t.zero_cols = {1, 4};
  t.kgrpnt = kgrpnt.data();
  t.xcgrid = xc.data();
  t.ycgrid = yc.data();
  t.spcsig = spcsig.data();
  t.spcdir = spcdir.data();
  t.sigpow = sigpow.data();
  t.compda = compda.data();
  t.ac2 = nullptr;  // not needed by build_m1pos_tables
  t.grid.mxc = mxc;
  t.grid.myc = myc;
  t.grid.mcgrd = mcgrd;
  t.grid.kgrpnt = kgrpnt.data();
  for (int s = 0; s < 4; ++s) t.sweep[s] = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);

  in.pbot = {0.f, 0.f, 0.038f};
  in.psurf = {1.f, 0.73f};
  in.pwind.assign(40, 0.f);
  in.pwind[0] = 188.f;
  in.pwind[1] = 0.59f;
  in.pwind[2] = 0.12f;
  in.pwind[3] = 250.f;
  in.pwind[4] = 0.0023f;
  in.pwind[5] = -0.2233f;
  in.pwind[8] = 0.5f;
  in.pwind[9] = -0.56f;
  in.pwind[10] = 0.0035f;
  in.pwind[11] = 0.0012f;
  in.pwind[12] = 0.0001f;
  in.pwcap.assign(15, 0.f);
  in.pwcap[0] = 5.e-5f;
  in.pwcap[11] = 1.75e-3f;
  in.pquad = {0.25f, 3.e7f, 5.5f, 0.8333333f, -1.25f};
  in.ptriad = {0.1f, 2.2f, 10.f, 0.2f, 0.01f, 0.f, 0.f, -1.f, 0.f, 1.f};
  in.ifrsrf = 0;
  in.idisrf = 0;
  in.varfr = 0;
  in.idrag = 1;
  in.iwccur = 0;
  in.varwi = 0;
  in.u10 = 12.f;
  in.wdic = 0.15f;
  in.jwx2 = 1;
  in.jwy2 = 1;
  in.jaice2 = 1;
  for (int i = 0; i < swg::kM1NumTargets; ++i) in.jtgt[i] = 1;
  in.frinth = std::sqrt(fr) - 1.f / std::sqrt(fr);
  in.rearth = 6366197.7f;
  in.have_yoffs = true;
  in.yoffs = 27.78f;
  in.have_cdcap = true;
  in.cdcap = 99999.f;
  in.have_tcoll = true;
  in.tcoll = 1;
  in.have_msc4d = true;
  in.msc4d = msc * (msc - 1) / 2;

  swg::M1PosTables tab;
  swg::M1PosBuildOptions bopt;
  if (!swg::build_m1pos_tables(in, bopt, &tab, &r.err)) return r;

  // Verify on-the-fly QTL2 bitwise == stored QTRI2 on 10 sampled wet points spanning the grid
  {
    const int32_t m4 = tab.base.triad.msc4d;
    std::vector<swg::real> ref(static_cast<size_t>(2 * m4)), otf(static_cast<size_t>(2 * m4)), kp(static_cast<size_t>(msc));
    swg::SerialLane lane;
    for (int s = 0; s < 10; ++s) {
      const int32_t k = 1 + (s * (mcgrd - 2)) / 9;
      const float dep = tab.dep2[static_cast<size_t>(k)];
      swg::m1pos_dcta_qtl2_ref_point(tab, msc, spcsig.data(), t.grav, dep, t.depmin, ref.data());
      swg::dcta_regen_qtl2(lane, msc, m4, tab.base.triad.ptriad[1], dep,
                           tab.t.kwave.data() + static_cast<size_t>(k) * static_cast<size_t>(msc),
                           tab.t.cgo.data() + static_cast<size_t>(k) * static_cast<size_t>(msc), tab.qtl1.data(),
                           tab.pair_is1.data(), tab.pair_is2.data(), kp.data(), otf.data());
      for (int32_t i = 0; i < 2 * m4; ++i) {
        ++r.qtl2_checked;
        if (fbits(ref[static_cast<size_t>(i)]) != fbits(otf[static_cast<size_t>(i)])) ++r.qtl2_diffs;
      }
    }
  }

  auto ex = swg::make_m1pos_exec(backend, tab.mode, false, &r.err);
  if (!ex) return r;

  size_t free_before = 0, total_mem = 0, free_after = 0;
  (void)total_mem;
#if defined(SWG_HAVE_CUDA)
  if (backend == "cuda") {
    cudaFree(nullptr);
    cudaMemGetInfo(&free_before, &total_mem);
  }
#endif

  swg::TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab.t;
  spec.spcsig = spcsig.data();
  spec.executor = "levels";
  spec.mapping = "cta";
  spec.max_slots = 112;  // bounded resident CTA slots on sm_61 (28 SMs x 4)
  spec.budget_bytes = uint64_t(7200000000ULL);  // 7.2 GB R1 budget (SI)
  swg::M1PosExecOptions eopt;
  if (!ex->create_m1pos(spec, tab, eopt, &r.err)) return r;

#if defined(SWG_HAVE_CUDA)
  if (backend == "cuda") cudaMemGetInfo(&free_after, &total_mem);
#endif
  const swg::TExecReport rep = ex->report();
  r.arena_bytes = rep.arena_bytes;
  r.arena_gb = static_cast<double>(r.arena_bytes) / 1e9;
  r.cuda_used_delta = (free_before > free_after) ? static_cast<uint64_t>(free_before - free_after) : 0ull;
  r.stored_qtl2 = ex->stored_qtl2_active();
  r.smem_tile = ex->smem_tile_active();
  r.ok = (r.arena_bytes <= uint64_t(7200000000ULL)) && (r.qtl2_diffs == 0) && !r.stored_qtl2;
  if (r.stored_qtl2 && r.err.empty()) r.err = "stored QTL2 unexpectedly active on 10^6-pt grid (must auto-fallback to OTF)";
  ex->destroy();
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  std::string backend = "cuda", json_path;
  int32_t mxc = 1000, myc = 1000;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--backend") backend = argv[++i];
    else if (a == "--json") json_path = argv[++i];
    else if (a == "--mxc") mxc = std::atoi(argv[++i]);
    else if (a == "--myc") myc = std::atoi(argv[++i]);
  }
  const Result r32 = run_shape(mxc, myc, 36, 32, backend);
  const Result r31 = run_shape(mxc, myc, 36, 31, backend);
  const bool ok = r32.ok && r31.ok;
  auto fmt = [](const Result& r) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"ok\":%s,\"npoint\":%d,\"mdc\":%d,\"msc\":%d,\"arena_bytes\":%llu,\"arena_gb\":%.4f,"
                  "\"cuda_used_delta\":%llu,\"stored_qtl2\":%s,\"smem_tile\":%s,\"qtl2_checked\":%lld,\"qtl2_diffs\":%lld,\"error\":\"%s\"}",
                  r.ok ? "true" : "false", r.npoint, r.mdc, r.msc,
                  static_cast<unsigned long long>(r.arena_bytes), r.arena_gb,
                  static_cast<unsigned long long>(r.cuda_used_delta),
                  r.stored_qtl2 ? "true" : "false", r.smem_tile ? "true" : "false",
                  static_cast<long long>(r.qtl2_checked), static_cast<long long>(r.qtl2_diffs), r.err.c_str());
    return std::string(buf);
  };
  const std::string out = "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"backend\":\"" + backend +
                          "\",\"budget_bytes\":7200000000,\"dcta_36x32\":" + fmt(r32) + ",\"dcta_36x31\":" + fmt(r31) + "}\n";
  if (!json_path.empty()) {
    std::FILE* f = std::fopen(json_path.c_str(), "wb");
    if (f) { std::fwrite(out.data(), 1, out.size(), f); std::fclose(f); }
  }
  std::fputs(out.c_str(), stdout);
  return ok ? 0 : 1;
}
