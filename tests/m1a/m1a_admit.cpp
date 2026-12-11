// Fail-closed regressions of lane m1a-transport (critic review 2026-12-05) on an ADMITTED capsule:
//   m1a_admit <capsule.swgc> [--backend cpu|cuda] [--json file]
// 1. hosted path: the capsule is solved through TransportSession (the code behind swg_advance) while
//    every operator new of the process is counted; the session reports the news inside its iteration
//    loop through the weak hook swg_heap_news() -> must be 0.
// 2. refusals: one mutation of the admitted input at a time, each of which must be refused with its
//    reason — options the predicate reads (IBIPH, ITRACE), table arms without a fixture (KSCIP1
//    shallow arm and exact thresholds, SWPSEL projection exactly 0, single-direction sector) and device
//    arms without a fixture (SPREDT negative clamp, SOLMAT pivot guard, STRSD outflow through a sector
//    edge, SINTGRL with UB2/AB2 not positive), which fail the solve closed through the device counters.
// Exit 0 = everything refused as required and the baseline accepted, 1 = a check failed, 2 = setup.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "abi/tsession.h"
#include "point/tlockstep.h"
#include "point/tpoint.h"

namespace {
std::atomic<unsigned long long> g_news{0};
}
void* operator new(std::size_t n) {
  g_news.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
extern "C" unsigned long long swg_heap_news() { return g_news.load(std::memory_order_relaxed); }

namespace {

std::string esc(const std::string& s) {
  std::string q;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') q += '\\';
    q += ch == '\n' ? ' ' : ch;
  }
  return q;
}

struct Result {
  std::string name, why;
  bool ok;
};

// solve with the cpu executor; false + reason when the solve is refused
bool solve_cpu(const swg::TInput& in, const swg::TTables& tab, std::string* err, int32_t order = swg::kOrderLevels, int64_t* order_sweeps = nullptr,
               int64_t* order_displaced = nullptr) {
  std::unique_ptr<swg::TExec> ex = swg::make_texec("cpu", err);
  if (!ex) return false;
  swg::TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab;
  spec.spcsig = in.spcsig;
  spec.ac1 = in.nstatc == 1;
  spec.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), spec.ac1);
  std::vector<swg::real> cols;
  swg::extract_cols(in, in.compda, &cols);
  if (!ex->create(spec, err) || !ex->upload_state(0, in.ac2, spec.ac1 ? in.ac1 : nullptr, err) || !ex->upload_cols(0, cols.data(), err)) return false;
  swg::TSolveConfig cfg;
  cfg.force_iterations = 1;  // one iteration is enough to meet the arm
  cfg.order = order;
  swg::TSolver solver(in, tab, ex.get(), cfg, 1);
  const bool ok = solver.begin(err) && solver.run(err);
  if (order_sweeps) *order_sweeps = solver.order_sweeps();
  if (order_displaced) *order_displaced = solver.order_displaced();
  return ok;
}

// the capsule with the declared shape of one array changed (the bytes stay): ADR-0002 row 5
struct ShapeMutSource final : swg::EntrySource {
  const swg::EntrySource& base;
  std::string name;
  int how;  // 0 first two axes swapped, 1 flattened to rank 1, 2 lower bound 0, 3 rank 1 declared as rank 2 (n/2, 2), 4 one element longer
  ShapeMutSource(const swg::EntrySource& b, const std::string& n, int h) : base(b), name(n), how(h) {}
  void list_names(std::vector<std::string>* names) const override { base.list_names(names); }
  const void* find(const std::string& n, swg::EntryMeta* m) const override {
    const void* p = base.find(n, m);
    if (p && n == name) {
      if (how == 0) {
        std::swap(m->shape[0], m->shape[1]);
      } else if (how == 1) {
        for (int32_t d = 1; d < m->rank; ++d) {
          m->shape[0] *= m->shape[d];
          m->shape[d] = 1;
        }
        m->rank = 1;
      } else if (how == 2) {
        m->lbound[0] = 0;
      } else if (how == 3) {
        m->rank = 2;
        m->shape[0] /= 2;
        m->shape[1] = 2;
        m->lbound[1] = 1;
      } else {
        m->shape[0] += 1;  // the declared extent only (never read: the loader refuses first)
      }
    }
    return p;
  }
};

// the capsule with one float/double scalar or one element of a float array replaced (third-pass critic E)
struct ValueMutSource final : swg::EntrySource {
  const swg::EntrySource& base;
  std::string name;
  int64_t index;  // < 0 for scalar
  float fval = 0.f;
  double dval = 0.0;
  bool is_f64 = false;
  mutable std::vector<float> buf;
  ValueMutSource(const swg::EntrySource& b, const std::string& n, int64_t idx, float v) : base(b), name(n), index(idx), fval(v) {}
  ValueMutSource(const swg::EntrySource& b, const std::string& n, double v) : base(b), name(n), index(-1), dval(v), is_f64(true) {}
  void list_names(std::vector<std::string>* names) const override { base.list_names(names); }
  const void* find(const std::string& n, swg::EntryMeta* m) const override {
    swg::EntryMeta local;
    const void* p = base.find(n, &local);
    if (m) *m = local;
    if (!p || n != name) return p;
    if (index < 0) return is_f64 ? static_cast<const void*>(&dval) : static_cast<const void*>(&fval);
    uint64_t cnt = 0, bytes = 0;
    if (!swg::entry_extent(local, &cnt, &bytes, nullptr) || static_cast<uint64_t>(index) >= cnt) return p;
    buf.resize(static_cast<size_t>(cnt));
    std::memcpy(buf.data(), p, static_cast<size_t>(bytes));
    buf[static_cast<size_t>(index)] = fval;
    return buf.data();
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: m1a_admit <capsule> [--backend cpu|cuda] [--json file]\n");
    return 2;
  }
  std::string backend = "cpu", json;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
    else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else return 2;
  }
  std::string err;
  swg::Capsule cap;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput base;
  if (!swg::load_tinput(src, &base, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  std::vector<Result> res;
  auto add = [&](const std::string& name, bool ok, const std::string& why) { res.push_back({name, why, ok}); };

  // ---- 1. hosted path with the allocation witness
  std::string session_json = "null";
  {
    setenv("SWG_BACKEND", backend.c_str(), 1);
    swg::TransportSession& ts = swg::TransportSession::get();
    std::string why;
    swg::TransportOutcome out;
    const bool adm = ts.admit(&ts, src, 0, &why);
    const bool solved = adm && ts.solve(&ts, 1, &out);
    const bool zero = out.json.find("\"heap_news_in_loop\":0,") != std::string::npos || out.json.find("\"heap_news_in_loop\":0}") != std::string::npos;
    add("session.solves_on_" + backend, solved && out.log.size() >= 2, adm ? out.why : why);
    add("session.no_heap_allocation_in_the_iteration_loop", solved && zero, zero ? "heap_news_in_loop = 0" : "heap_news_in_loop is not 0");
    if (solved) session_json = out.json;
    ts.release(&ts);
  }

  // ---- 2. refusals
  const size_t np = static_cast<size_t>(base.mcgrd), nb = static_cast<size_t>(base.nbins());
  const int32_t mdc = base.mdc, msc = base.msc;
  swg::TBuildOptions bopt;
  {
    std::string why;
    swg::TTables tab;
    const bool ok = swg::transport_admissible(base, &why) && swg::build_tables(base, bopt, &tab, &why) && solve_cpu(base, tab, &why);
    add("baseline.admitted_and_solved", ok, why);
  }
  // ---- ABI shapes (ADR-0002 row 5): kind, rank, ordered extents, lower bounds — an equal element count is not enough
  auto refused_by_loader = [&](const std::string& name, const char* entry, int how) {
    ShapeMutSource mut(src, entry, how);
    swg::TInput in;
    std::string why;
    const bool loaded = swg::load_tinput(mut, &in, &why);
    add(name, !loaded && why.find(std::string("array ") + entry) != std::string::npos, loaded ? "LOADED" : why);
  };
  refused_by_loader("abi.AC2_axes_swapped", "AC2", 0);
  refused_by_loader("abi.COMPDA_axes_swapped", "COMPDA", 0);
  refused_by_loader("abi.KGRPNT_flattened_to_rank_1", "KGRPNT", 1);
  refused_by_loader("abi.SPCDIR_axes_swapped", "SPCDIR", 0);
  refused_by_loader("abi.SPCSIG_lower_bound_0", "SPCSIG", 2);
  // second-pass critic E: the option and sweep vectors by declared shape, not by element count
  refused_by_loader("abi.PNUMS_declared_rank_2_same_count", "PNUMS", 3);
  refused_by_loader("abi.PNUMS_lower_bound_0", "PNUMS", 2);
  refused_by_loader("abi.PNUMS_declared_longer_than_MNUMS", "PNUMS", 4);
  refused_by_loader("abi.PWTAIL_declared_rank_2_same_count", "PWTAIL", 3);
  refused_by_loader("abi.PWTAIL_lower_bound_0", "PWTAIL", 2);
  refused_by_loader("abi.SWEEP_IX1_declared_rank_2_same_count", "SWEEP.IX1", 3);
  refused_by_loader("abi.SWEEP_KSY_lower_bound_0", "SWEEP.KSY", 2);
  // third-pass critic E: non-finite consumed parameters (scalars and array entries) must be refused before
  // casts, arithmetic or dispatch
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();
  const double dnan = std::numeric_limits<double>::quiet_NaN();
  const double dinf = std::numeric_limits<double>::infinity();
  const double dninf = -std::numeric_limits<double>::infinity();
  auto refused_nonfinite_f32 = [&](const std::string& name, const char* entry, int64_t idx, float val) {
    ValueMutSource mut(src, entry, idx, val);
    swg::TInput in;
    std::string why;
    const bool loaded = swg::load_tinput(mut, &in, &why);
    const bool adm = loaded && swg::transport_admissible(in, &why);
    add(name, !adm && why.find("non-finite") != std::string::npos, adm ? "ADMITTED" : why);
  };
  auto refused_nonfinite_f64 = [&](const std::string& name, const char* entry, double val) {
    ValueMutSource mut(src, entry, val);
    swg::TInput in;
    std::string why;
    const bool loaded = swg::load_tinput(mut, &in, &why);
    const bool adm = loaded && swg::transport_admissible(in, &why);
    add(name, !adm && why.find("non-finite") != std::string::npos, adm ? "ADMITTED" : why);
  };
  refused_nonfinite_f32("abi.nonfinite_PWTAIL6_NaN", "PWTAIL", 5, qnan);
  refused_nonfinite_f32("abi.nonfinite_PNUMS4_NaN", "PNUMS", 3, qnan);
  refused_nonfinite_f32("abi.nonfinite_PNUMS32_NaN", "PNUMS", 31, qnan);
  refused_nonfinite_f32("abi.nonfinite_DEPMIN_Inf", "DEPMIN", -1, pinf);
  refused_nonfinite_f32("abi.nonfinite_GRAV_NaN", "GRAV", -1, qnan);
  refused_nonfinite_f32("abi.nonfinite_SPCSIG_NaN", "SPCSIG", 0, qnan);
  refused_nonfinite_f32("abi.nonfinite_SPCDIR_cos_Inf", "SPCDIR", mdc, pinf);
  refused_nonfinite_f32("abi.nonfinite_XCGRID_NaN", "XCGRID", 0, qnan);
  refused_nonfinite_f32("abi.nonfinite_COMPDA_JDP2_NaN", "COMPDA", static_cast<int64_t>(base.jdp2 - 1) * static_cast<int64_t>(np) + 1, qnan);
  refused_nonfinite_f64("abi.nonfinite_RDTIM_NaN", "RDTIM", dnan);
  refused_nonfinite_f64("abi.nonfinite_DT_Inf", "DT", dinf);
  // fourth-pass critic E: ALL remaining declared option/scalar floats must also fail closed
  refused_nonfinite_f32("abi.nonfinite_DX_NaN", "DX", -1, qnan);
  refused_nonfinite_f32("abi.nonfinite_DX_pInf", "DX", -1, pinf);
  refused_nonfinite_f32("abi.nonfinite_DX_nInf", "DX", -1, ninf);
  refused_nonfinite_f32("abi.nonfinite_DY_NaN", "DY", -1, qnan);
  refused_nonfinite_f64("abi.nonfinite_TIMCO_NaN", "TIMCO", dnan);
  refused_nonfinite_f64("abi.nonfinite_TIMCO_pInf", "TIMCO", dinf);
  refused_nonfinite_f64("abi.nonfinite_TIMCO_nInf", "TIMCO", dninf);
  refused_nonfinite_f32("abi.nonfinite_PNUMS5_NaN", "PNUMS", 4, qnan);
  refused_nonfinite_f32("abi.nonfinite_PNUMS5_pInf", "PNUMS", 4, pinf);
  refused_nonfinite_f32("abi.nonfinite_PNUMS5_nInf", "PNUMS", 4, ninf);
  refused_nonfinite_f32("abi.nonfinite_PWTAIL1_NaN", "PWTAIL", 0, qnan);
  refused_nonfinite_f32("abi.nonfinite_PWTAIL1_pInf", "PWTAIL", 0, pinf);
  refused_nonfinite_f32("abi.nonfinite_PWTAIL1_nInf", "PWTAIL", 0, ninf);
  refused_nonfinite_f32("abi.nonfinite_PWIND1_NaN", "PWIND", 0, qnan);
  refused_nonfinite_f32("abi.nonfinite_SPCDIR_theta_NaN", "SPCDIR", 0, qnan);
  auto refused_by_predicate = [&](const std::string& name, const swg::TInput& in, const char* frag) {
    std::string why;
    const bool adm = swg::transport_admissible(in, &why);
    add(name, !adm && why.find(frag) != std::string::npos, adm ? "ADMITTED" : why);
  };
  {
    swg::TInput in = base;
    in.ibiph = 3;
    refused_by_predicate("predicate.IBIPH_3", in, "IBIPH");
    in = base;
    in.ibiph = -1;
    refused_by_predicate("predicate.IBIPH_not_exported", in, "IBIPH");
    in = base;
    in.itrace = 2;
    refused_by_predicate("predicate.ITRACE_on", in, "ITRACE");
    in = base;
    in.itrace = -1;
    refused_by_predicate("predicate.ITRACE_not_exported", in, "ITRACE");
  }
  // the count that follows `label` in the refusal text of build_tables
  auto count_after = [](const std::string& why, const char* label) -> long {
    const size_t p = why.find(label);
    return p == std::string::npos ? -1 : std::strtol(why.c_str() + p + std::strlen(label), nullptr, 10);
  };
  auto refused_by_tables = [&](const std::string& name, const swg::TInput& in, const char* label) {
    std::string why;
    swg::TTables tab;
    const bool built = swg::build_tables(in, bopt, &tab, &why);
    add(name, !built && count_after(why, label) > 0, built ? "TABLES BUILT" : why);
  };
  // a wet interior point
  size_t kwet = 0;
  for (size_t k = 1; k < np && !kwet; ++k)
    if (base.col(base.jdp2)[k] > base.depmin) kwet = k;
  {
    // KSCIP1 (swanser.ftn:694-725) shallow-water arm: SND = SIG*SQRT(D/GRAV) < 1e-6 — covered & oracle-verified (L0333)
    std::vector<float> compda(base.compda, base.compda + np * static_cast<size_t>(base.mcmvar));
    swg::TInput in = base;
    in.compda = compda.data();
    in.depmin = 1.e-30f;
    compda[static_cast<size_t>(base.jdp2 - 1) * np + kwet] = 1.e-14f;
    compda[static_cast<size_t>(base.jdp1 - 1) * np + kwet] = 1.e-14f;
    swg::TTables t_sh;
    std::string why;
    const bool built = swg::build_tables(in, bopt, &t_sh, &why);
    add("tables.KSCIP1_shallow_arm", built && t_sh.kscip_arms[2] > 0, built ? ("kscip_shallow=" + std::to_string(t_sh.kscip_arms[2])) : why);
  }
  {
    // KSCIP1 threshold: a depth for which SND is exactly 2.5 for one frequency — covered & oracle-verified (L0333)
    float dhit = 0.f;
    for (int32_t is = 0; is < msc && dhit == 0.f; ++is) {
      float d = base.grav * (2.5f / base.spcsig[is]) * (2.5f / base.spcsig[is]);
      for (int i = 0; i < 400; ++i) d = std::nextafter(d, 0.f);
      for (int i = 0; i < 800 && dhit == 0.f; ++i, d = std::nextafter(d, 1.e30f))
        if (base.spcsig[is] * std::sqrt(d / base.grav) == 2.5f) dhit = d;
    }
    if (dhit == 0.f) {
      add("tables.KSCIP1_exact_threshold", false, "no representable depth gives SND == 2.5 for this spectral grid");
    } else {
      std::vector<float> compda(base.compda, base.compda + np * static_cast<size_t>(base.mcmvar));
      swg::TInput in = base;
      in.compda = compda.data();
      compda[static_cast<size_t>(base.jdp2 - 1) * np + kwet] = dhit;
      compda[static_cast<size_t>(base.jdp1 - 1) * np + kwet] = dhit;
      swg::TTables t_th;
      std::string why;
      const bool built = swg::build_tables(in, bopt, &t_th, &why);
      add("tables.KSCIP1_exact_threshold", built && t_th.kscip_arms[3] > 0, built ? ("kscip_tie=" + std::to_string(t_th.kscip_arms[3])) : why);
    }
  }
  {
    // SWPSEL: one direction exactly along the first grid axis -> a projection exactly 0
    std::vector<float> spcdir(base.spcdir, base.spcdir + 6 * static_cast<size_t>(mdc));
    swg::TInput in = base;
    in.spcdir = spcdir.data();
    spcdir[static_cast<size_t>(mdc)] = 1.f;      // SPCDIR(1,2) = cos
    spcdir[2 * static_cast<size_t>(mdc)] = 0.f;  // SPCDIR(1,3) = sin
    refused_by_tables("tables.SWPSEL_projection_exactly_zero", in, "SWPSEL projection exactly 0: ");
  }
  {
    // one direction into the first quadrant, all the others into the third: a sweep with one direction
    std::vector<float> spcdir(base.spcdir, base.spcdir + 6 * static_cast<size_t>(mdc));
    swg::TInput in = base;
    in.spcdir = spcdir.data();
    for (int32_t id = 0; id < mdc; ++id) {
      const float c = id == 0 ? 0.6f : -0.6f - 0.001f * static_cast<float>(id), s = id == 0 ? 0.8f : -0.8f + 0.001f * static_cast<float>(id);
      spcdir[static_cast<size_t>(mdc + id)] = c;
      spcdir[static_cast<size_t>(2 * mdc + id)] = s;
    }
    refused_by_tables("tables.single_direction_sector", in, "single-direction sector: ");
  }
  auto refused_by_solve = [&](const std::string& name, const swg::TInput& in, const swg::TTables& tab, const char* frag) {
    std::string why;
    const bool solved = solve_cpu(in, tab, &why);
    add(name, !solved && why.find(frag) != std::string::npos, solved ? "SOLVED AND KEPT" : why);
  };
  swg::TTables tab0;
  if (!swg::build_tables(base, bopt, &tab0, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  if (base.nstatc == 0) {
    // SPREDT (swancom5.ftn:4574-4602): negative upwind action -> MAX(0., x) changes a value
    std::vector<float> ac2(base.ac2, base.ac2 + np * nb);
    for (size_t i = nb; i < np * nb; ++i) ac2[i] = -ac2[i];
    swg::TInput in = base;
    in.ac2 = ac2.data();
    refused_by_solve("device.SPREDT_negative_clamp", in, tab0, "SPREDT");
  }
  {
    // SOLMAT (swancom1.ftn:6418-6465): CGO = 0 everywhere -> zero diagonal -> SIGN(1e-20, pivot)
    swg::TTables tab = tab0;
    for (float& v : tab.cgo) v = 0.f;
    refused_by_solve("device.SOLMAT_pivot_guard", base, tab, "SOLMAT");
  }
  {
    // column mapping: two physical COMPDA columns on one index
    swg::TInput in = base;
    in.jdp2 = in.jdp1;
    refused_by_predicate("abi.COMPDA_column_mapping_JDP2_on_JDP1", in, "COMPDA column");
  }
  {
    // fifth-pass critic E: the predicate validates the arrays the input borrows NOW — nothing "already
    // checked" travels with a TInput. (1) A copy of the loaded input with AC2 rebound to an equal-sized buffer
    // that holds one quiet NaN (first wet point = point 2 on refrac, bin 1); (2) the buffer of a loaded input
    // scribbled in place between load and admission (same object, same pointers); (3) COMPDA rebound to a
    // copy with a NaN depth. Each must be refused with its reason.
    std::vector<float> ac2(base.ac2, base.ac2 + np * nb);
    ac2[kwet * nb] = qnan;
    swg::TInput in = base;
    in.ac2 = ac2.data();
    refused_by_predicate("predicate.copied_input_with_AC2_rebound_to_a_NaN_buffer", in, "non-finite AC2");
    {
      const int64_t idx = static_cast<int64_t>(kwet * nb);
      ValueMutSource mut(src, "AC2", idx, base.ac2[kwet * nb]);  // the capsule's own value: a private, writable AC2
      swg::TInput live;
      std::string why;
      const bool loaded = swg::load_tinput(mut, &live, &why) && live.ac2 == mut.buf.data() && swg::transport_admissible(live, &why);
      if (loaded) mut.buf[static_cast<size_t>(idx)] = qnan;
      const bool adm = loaded && swg::transport_admissible(live, &why);
      add("predicate.AC2_scribbled_in_place_after_load_is_refused", loaded && !adm && why.find("non-finite AC2") != std::string::npos,
          !loaded ? "setup: " + why : adm ? "ADMITTED" : why);
    }
    std::vector<float> compda(base.compda, base.compda + np * static_cast<size_t>(base.mcmvar));
    compda[static_cast<size_t>(base.jdp2 - 1) * np + kwet] = qnan;
    in = base;
    in.compda = compda.data();
    refused_by_predicate("predicate.copied_input_with_COMPDA_rebound_to_a_NaN_depth", in, "non-finite COMPDA");
  }
  {
    // random topological order (cpu): attested when it runs, a dependency cycle FAILS with a witness
    // instead of a silent fall back to the level order (ADR-0002 row 4)
    std::string why;
    int64_t sweeps = 0, displaced = 0;
    const bool ok = solve_cpu(base, tab0, &why, swg::kOrderTopo, &sweeps, &displaced);
    add("order.topological_order_ran_and_is_attested", ok && sweeps == 4 && displaced > 0,
        ok ? "sweeps with a topological order: " + std::to_string(sweeps) + ", tasks displaced from the level order: " + std::to_string(displaced) : why);
    swg::TTables tab = tab0;
    std::vector<swg::TTask>& tk = tab.level_tasks[0];
    int32_t a = -1, b = -1;
    for (size_t i = 0; i < tk.size() && b < 0; ++i) {
      if (tk[i].flags & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins)) continue;
      if (a < 0) a = static_cast<int32_t>(i);
      else b = static_cast<int32_t>(i);
    }
    if (b >= 0) {
      tk[static_cast<size_t>(a)].k[1] = tk[static_cast<size_t>(b)].k[0];  // a reads b
      tk[static_cast<size_t>(b)].k[1] = tk[static_cast<size_t>(a)].k[0];  // b reads a
    }
    why.clear();
    const bool solved = b >= 0 && solve_cpu(base, tab, &why, swg::kOrderTopo);
    add("order.dependency_cycle_fails_with_a_witness", b >= 0 && !solved && why.find("cycle witness") != std::string::npos, solved ? "SOLVED IN A FALLBACK ORDER" : why);
  }
  {
    // SINTGRL (swancom1.ftn:5794-5897): 1/SINH(kd)^2 = 0 -> ETOT > 0 while UB2 = AB2 = 0
    swg::TTables tab = tab0;
    for (float& v : tab.sinh2) v = INFINITY;
    refused_by_solve("device.SINTGRL_ub2_ab2_not_positive", base, tab, "SINTGRL");
  }
  if (!base.fulcir) {
    // STRSD (swancom5.ftn:3950-4038): the sign of the refraction velocity reversed (phase speed table
    // inverted) -> energy turns out through the edges of the directional sector
    swg::TTables tab = tab0;
    for (float& v : tab.kwave)
      if (v > 0.f) v = 1.f / v;
    refused_by_solve("device.STRSD_outflow_through_sector_edge", base, tab, "STRSD outflow");
  }

  // ---- phase contract witness (tpoint.h): a read across the task's thread groups that no barrier
  //      separates from the write is counted — in both directions, and only then
  {
    unsigned long long w[swg::kTNumWitness + 1] = {};
    swg::WitnessLane lane;
    lane.w = w;
    const unsigned long long& n = w[swg::kTNumWitness];
    lane.for_bins(1, [](int32_t) {});
    swg::t_lead_read(lane);  // the lanes wrote, the leader reads, no barrier
    const unsigned long long a = n;
    lane.barrier();
    swg::t_lead_read(lane);  // after the barrier
    const unsigned long long b = n;
    swg::t_lead_write(lane);
    lane.for_bins(1, [](int32_t) {});  // a parallel region that does not read the leader's values
    const unsigned long long c = n;
    swg::t_lanes_read_lead(lane);  // the leader wrote, the lanes read, no barrier
    const unsigned long long d = n;
    lane.barrier();
    swg::t_lanes_read_lead(lane);  // after the barrier
    const unsigned long long e = n;
    add("witness.reads_across_thread_groups_without_a_barrier_are_counted", a == 1 && b == 1 && c == 1 && d == 2 && e == 2,
        "counts " + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(c) + "," + std::to_string(d) + "," + std::to_string(e) + " (expected 1,1,1,2,2)");
  }

  bool all = true;
  std::string j = "{\"backend\":\"" + backend + "\",\"checks\":{";
  for (size_t i = 0; i < res.size(); ++i) {
    all = all && res[i].ok;
    j += std::string(i ? "," : "") + "\"" + res[i].name + "\":{\"pass\":" + (res[i].ok ? "true" : "false") + ",\"why\":\"" + esc(res[i].why) + "\"}";
    std::fprintf(stderr, "%-52s %s  %s\n", res[i].name.c_str(), res[i].ok ? "ok  " : "FAIL", res[i].why.substr(0, 150).c_str());
  }
  j += "},\"ok\":" + std::string(all ? "true" : "false") + ",\"session\":" + session_json + "}";
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  return all ? 0 : 1;
}
