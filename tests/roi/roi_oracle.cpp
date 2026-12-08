// roi_oracle.cpp -- oracle harness of the swanout1-exact ROI extractor (lane m2-roi-extract).
//
//   roi_oracle <bundle_dir> <out.json> [--cuda] [--batch B]
//
// The bundle (tests/roi/mkfixture.py) holds the iteration-end state of the pristine-oracle-equivalent instrumented
// run (AC2, COMPDA columns JDP2/JQB/JDSXS/JUBOT), the grid, SWAN's scalars, and the bits SWAN's serial executable
// wrote for every requested quantity of every computational-grid node (BLOCK 'COMPGRID' ... LAYOUT 3, MAT-5).
// Checks (every one bitwise, no tolerance):
//   O1  cpu extraction of the final state == SWAN's serial output on every node and quantity (an exception value
//       OVEXCV must sit exactly where SWAN wrote its NaN pattern 0x7F800001, and only there)
//   O2  cpu batch over all kept iteration states == one single-case extraction per state
//   O3  cpu FREQ_FAST layout == DIR_FAST layout (values, mask, witness, sparse spectra)
//   O4  sparse spectra == 0. + 1.*AC2 (SWOINA on-grid) at wet nodes, zeros elsewhere
//   C1  cuda B=1 == cpu for every state (values, mask, witness, sparse spectra), both layouts
//   C2  cuda batch of B resident slots (slot s = state s % nstates scaled by an exact power of two) in permuted
//       active order == cuda single extractions == cpu batch
//   C3  device counters == host recount
// The JSON lists the number of compared values per check, the mismatches (with the first examples) and the branch
// census (wet / dry / exception / calm / TPS fit / first / last bin / DIR wrap / atan2 slow path).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "roi/roi_capi.h"
#ifdef SWG_HAVE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "[roi_oracle] FAIL %s\n", m.c_str());
  std::exit(2);
}

template <class T>
std::vector<T> load(const std::string& path, size_t n) {
  std::vector<T> v(n);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) die("cannot open " + path);
  if (std::fread(v.data(), sizeof(T), n, f) != n) die("short file " + path);
  char extra;
  if (std::fread(&extra, 1, 1, f) != 0) die("trailing bytes in " + path);
  std::fclose(f);
  return v;
}

uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
float fromb(uint32_t u) {
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

constexpr uint32_t kSentinel = 0x7F800001u;  // SWRMAT NANVAL (swanout2.ftn:2909, 3027-3032)

struct Qty {
  std::string name;
  int id;
  std::string file;
};
struct StateF {
  int iter;
  std::string ac2, cols;
};

struct Bundle {
  std::string dir, tag;
  int mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0;
  std::map<std::string, float> fp;
  std::map<std::string, int> ip;
  std::vector<Qty> qty;
  std::vector<StateF> states;
};

Bundle read_bundle(const std::string& dir) {
  Bundle b;
  b.dir = dir;
  std::ifstream in(dir + "/meta.txt");
  if (!in) die("no meta.txt in " + dir);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string k;
    ss >> k;
    if (k == "tag") {
      ss >> b.tag;
    } else if (k == "dims") {
      ss >> b.mxc >> b.myc >> b.mcgrd >> b.mdc >> b.msc;
    } else if (k == "fparam") {
      std::string n, h;
      ss >> n >> h;
      b.fp[n] = fromb(static_cast<uint32_t>(std::stoul(h, nullptr, 16)));
    } else if (k == "iparam") {
      std::string n;
      int v;
      ss >> n >> v;
      b.ip[n] = v;
    } else if (k == "qty") {
      Qty q;
      ss >> q.name >> q.id >> q.file;
      b.qty.push_back(q);
    } else if (k == "state") {
      StateF s;
      ss >> s.iter >> s.ac2 >> s.cols;
      b.states.push_back(s);
    } else if (!k.empty()) {
      die("meta.txt: unknown key " + k);
    }
  }
  if (b.mxc <= 0 || b.qty.empty() || b.states.empty()) die("incomplete meta.txt");
  for (const char* n : {"DDIR", "FRINTF", "PI", "GRAV", "DEPMIN", "RHO", "PWTAIL1", "DNORTH"})
    if (!b.fp.count(n)) die(std::string("meta.txt: missing ") + n);
  return b;
}

// one extraction result on the host
struct Result {
  std::vector<float> values, sparse;
  std::vector<uint8_t> mask;
  std::vector<SwgRoiPeakWitness> wit;
  void resize(size_t nact, size_t nroi, size_t nq, size_t nsp, size_t nspec) {
    values.assign(nact * nroi * nq, 0.f);
    mask.assign(nact * nroi, 0);
    wit.assign(nact * nroi, SwgRoiPeakWitness{});
    sparse.assign(nact * nsp * nspec, 0.f);
  }
  SwgRoiOutputs outs() {
    SwgRoiOutputs o{};
    o.values = values.data();
    o.wet_mask = mask.data();
    o.witness = wit.data();
    o.ac2_sparse = sparse.empty() ? nullptr : sparse.data();
    return o;
  }
};

struct Cmp {
  uint64_t compared = 0, mismatched = 0;
  std::vector<std::string> examples;
  template <class F>
  void add(bool ok, F&& what) {  // what() builds the message only for a mismatch
    ++compared;
    if (!ok) {
      ++mismatched;
      if (examples.size() < 8) examples.push_back(what());
    }
  }
};

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

bool wit_eq(const SwgRoiPeakWitness& a, const SwgRoiPeakWitness& b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// compare rows [ra] of A with rows [rb] of B (row = one case)
void cmp_rows(Cmp& c, const char* what, const Result& A, size_t ra, const Result& B, size_t rb, size_t nroi, size_t nq,
              size_t nsp, size_t nspec) {
  for (size_t i = 0; i < nroi * nq; ++i) {
    float a = A.values[ra * nroi * nq + i], b = B.values[rb * nroi * nq + i];
    c.add(bits(a) == bits(b), [&] { return std::string(std::string(what) + " value roi=" + std::to_string(i / nq) + " q=" + std::to_string(i % nq)); });
  }
  for (size_t i = 0; i < nroi; ++i) {
    c.add(A.mask[ra * nroi + i] == B.mask[rb * nroi + i], [&] { return std::string(std::string(what) + " mask roi=" + std::to_string(i)); });
    c.add(wit_eq(A.wit[ra * nroi + i], B.wit[rb * nroi + i]), [&] { return std::string(std::string(what) + " witness roi=" + std::to_string(i)); });
  }
  for (size_t i = 0; i < nsp * nspec; ++i)
    c.add(bits(A.sparse[ra * nsp * nspec + i]) == bits(B.sparse[rb * nsp * nspec + i]), [&] { return std::string(std::string(what) + " sparse e=" + std::to_string(i)); });
}

void check(int32_t st, const char* what, const SwgRoiPlan* p) {
  if (st != SWG_ROI_OK)
    die(std::string(what) + ": " + swg_roi_status_str(st) + " (" + swg_roi_last_error(p) + ")");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) die("usage: roi_oracle <bundle_dir> <out.json> [--cuda] [--batch B]");
  const std::string dir = argv[1], outp = argv[2];
  bool want_cuda = false;
  int batch = 64;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--cuda") want_cuda = true;
    else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
    else die("unknown option " + a);
  }
  const Bundle b = read_bundle(dir);
  const int mxc = b.mxc, myc = b.myc, mcgrd = b.mcgrd, mdc = b.mdc, msc = b.msc;
  const size_t nnode = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
  const size_t nspec = static_cast<size_t>(mdc) * static_cast<size_t>(msc);
  const size_t sstride = static_cast<size_t>(mcgrd) * nspec;
  const size_t nst = b.states.size();

  auto kgrpnt = load<int32_t>(dir + "/kgrpnt.i4", nnode);
  auto spcsig = load<float>(dir + "/spcsig.f4", static_cast<size_t>(msc));
  auto spcdir = load<float>(dir + "/spcdir.f4", static_cast<size_t>(mdc) * 6);
  std::vector<float> ac2(nst * sstride);           // [state][k][is][id]  DIR_FAST
  std::vector<float> colv(4 * nst * static_cast<size_t>(mcgrd));  // [col][state][k]
  for (size_t s = 0; s < nst; ++s) {
    auto a = load<float>(dir + "/" + b.states[s].ac2, sstride);
    std::memcpy(ac2.data() + s * sstride, a.data(), sstride * 4);
    auto c = load<float>(dir + "/" + b.states[s].cols, 4 * static_cast<size_t>(mcgrd));
    for (size_t j = 0; j < 4; ++j)
      std::memcpy(colv.data() + (j * nst + s) * static_cast<size_t>(mcgrd), c.data() + j * static_cast<size_t>(mcgrd),
                  static_cast<size_t>(mcgrd) * 4);
  }
  // FREQ_FAST copy: offset id*MSC + is
  std::vector<float> ac2f(ac2.size());
  for (size_t s = 0; s < nst * static_cast<size_t>(mcgrd); ++s)
    for (int is = 0; is < msc; ++is)
      for (int id = 0; id < mdc; ++id)
        ac2f[s * nspec + static_cast<size_t>(id * msc + is)] = ac2[s * nspec + static_cast<size_t>(is * mdc + id)];

  SwgRoiGrid g{};
  g.abi_version = SWG_ROI_ABI_VERSION;
  g.mxc = mxc;
  g.myc = myc;
  g.mcgrd = mcgrd;
  g.mdc = mdc;
  g.msc = msc;
  g.kgrpnt = kgrpnt.data();
  g.spcsig = spcsig.data();
  g.spcdir = spcdir.data();

  SwgRoiSwanParams prm;
  swg_roi_default_params(&prm);
  prm.ddir = b.fp.at("DDIR");
  prm.frintf = b.fp.at("FRINTF");
  {
    volatile float fr = prm.frintf;  // SWAN swanpre1.ftn:4828-4830: SFAC = EXP(FRINTF); FRINTH = SQRT(SFAC) (REAL*4)
    volatile float sfac = std::exp(static_cast<float>(fr));
    prm.frinth = std::sqrt(static_cast<float>(sfac));
  }
  prm.pi = b.fp.at("PI");
  prm.grav = b.fp.at("GRAV");
  prm.depmin = b.fp.at("DEPMIN");
  prm.rho = b.fp.at("RHO");
  prm.pwtail1 = b.fp.at("PWTAIL1");
  prm.dnorth = b.fp.at("DNORTH");
  prm.bnaut = b.ip.at("BNAUT");
  prm.inrhog = b.ip.at("INRHOG");

  // ROI = every computational-grid node; sparse spectra at a deterministic spread of nodes
  std::vector<int32_t> roi(nnode);
  for (size_t i = 0; i < nnode; ++i) roi[i] = static_cast<int32_t>(i);
  std::vector<int32_t> qid;
  for (const auto& q : b.qty) qid.push_back(q.id);
  const size_t nq = qid.size();
  std::vector<int32_t> sparse;
  for (size_t i = 0; i < nnode && sparse.size() < 24; i += nnode / 23 + 1) sparse.push_back(static_cast<int32_t>(i));
  const size_t nsp = sparse.size();

  auto make_sel = [&](int capacity, int layout) {
    SwgRoiSelection s{};
    s.abi_version = SWG_ROI_ABI_VERSION;
    s.capacity = capacity;
    s.n_roi = static_cast<int32_t>(nnode);
    s.roi_node = roi.data();
    s.nqty = static_cast<int32_t>(nq);
    s.qty = qid.data();
    s.n_sparse = static_cast<int32_t>(nsp);
    s.sparse_roi = sparse.data();
    s.spec_layout = layout;
    s.want_wet_mask = 1;
    s.want_witness = 1;
    return s;
  };
  auto make_state = [&](const float* a, int layout, const float* cols, size_t nslots) {
    SwgRoiState s{};
    s.abi_version = SWG_ROI_ABI_VERSION;
    s.ac2 = a;
    s.ac2_slot_stride = static_cast<int64_t>(sstride);
    s.ac2_point_stride = static_cast<int64_t>(nspec);
    s.ac2_layout = layout;
    s.dep2 = cols + 0 * nslots * static_cast<size_t>(mcgrd);
    s.qb = cols + 1 * nslots * static_cast<size_t>(mcgrd);
    s.dsxs = cols + 2 * nslots * static_cast<size_t>(mcgrd);
    s.ubot = cols + 3 * nslots * static_cast<size_t>(mcgrd);
    s.col_slot_stride = mcgrd;
    return s;
  };

  std::ostringstream js;
  js << "{\n \"format\": \"swg-roi-oracle-1\",\n \"tag\": " << jstr(b.tag) << ",\n \"build_id\": " << jstr(SWG_BUILD_ID)
     << ",\n \"grid\": [" << mxc << ", " << myc << ", " << mcgrd << ", " << mdc << ", " << msc << "],\n \"states\": " << nst
     << ",\n \"n_roi\": " << nnode << ",\n \"nqty\": " << nq << ",\n \"n_sparse\": " << nsp << ",\n \"checks\": {\n";
  bool first_check = true;
  uint64_t total_mism = 0;
  auto emit = [&](const char* name, const Cmp& c) {
    js << (first_check ? "" : ",\n") << "  " << jstr(name) << ": {\"compared\": " << c.compared
       << ", \"mismatched\": " << c.mismatched << ", \"examples\": [";
    for (size_t i = 0; i < c.examples.size(); ++i) js << (i ? ", " : "") << jstr(c.examples[i]);
    js << "]}";
    first_check = false;
    total_mism += c.mismatched;
    std::printf("[roi_oracle] %-10s %-28s compared %llu mismatched %llu\n", b.tag.c_str(), name,
                static_cast<unsigned long long>(c.compared), static_cast<unsigned long long>(c.mismatched));
  };

  // ---- cpu: batch over all states (DIR_FAST + FREQ_FAST) and singles --------------------------------------------
  const int cap = static_cast<int>(nst);
  std::vector<int32_t> act(nst);
  for (size_t s = 0; s < nst; ++s) act[s] = static_cast<int32_t>(s);
  Result cpu_d, cpu_f;
  for (int layout = 0; layout < 2; ++layout) {
    SwgRoiPlan* p = nullptr;
    SwgRoiSelection sel = make_sel(cap, layout);
    check(swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &g, &prm, &sel, &p), "cpu plan", nullptr);
    Result& r = layout ? cpu_f : cpu_d;
    r.resize(nst, nnode, nq, nsp, nspec);
    SwgRoiOutputs o = r.outs();
    SwgRoiState st = make_state(layout ? ac2f.data() : ac2.data(), layout, colv.data(), nst);
    check(swg_roi_extract(p, &st, act.data(), static_cast<int32_t>(nst), &o, nullptr), "cpu extract", p);
    swg_roi_plan_destroy(p);
  }
  {  // O3: layout independence (sparse spectra are delivered in the plan's layout: compare after conversion)
    Result conv = cpu_f;
    for (size_t r = 0; r < nst * nsp; ++r)
      for (int is = 0; is < msc; ++is)
        for (int id = 0; id < mdc; ++id)
          conv.sparse[r * nspec + static_cast<size_t>(is * mdc + id)] =
              cpu_f.sparse[r * nspec + static_cast<size_t>(id * msc + is)];
    Cmp c;
    for (size_t s = 0; s < nst; ++s) cmp_rows(c, "layout", cpu_d, s, conv, s, nnode, nq, nsp, nspec);
    emit("O3_cpu_freqfast_eq_dirfast", c);
  }
  {  // O2: batch == singles
    Cmp c;
    SwgRoiPlan* p = nullptr;
    SwgRoiSelection sel = make_sel(cap, 0);
    check(swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &g, &prm, &sel, &p), "cpu plan", nullptr);
    SwgRoiState st = make_state(ac2.data(), 0, colv.data(), nst);
    Result one;
    for (size_t s = 0; s < nst; ++s) {
      one.resize(1, nnode, nq, nsp, nspec);
      SwgRoiOutputs o = one.outs();
      int32_t a = static_cast<int32_t>(s);
      check(swg_roi_extract(p, &st, &a, 1, &o, nullptr), "cpu single", p);
      cmp_rows(c, "single", cpu_d, s, one, 0, nnode, nq, nsp, nspec);
    }
    SwgRoiCounters ct{};
    check(swg_roi_counters(p, &ct), "counters", p);
    swg_roi_plan_destroy(p);
    emit("O2_cpu_batch_eq_singles", c);
  }
  {  // O4: sparse spectra
    Cmp c;
    for (size_t s = 0; s < nst; ++s)
      for (size_t j = 0; j < nsp; ++j) {
        const size_t node = static_cast<size_t>(sparse[j]);
        const int k = kgrpnt[node];
        const bool wet = cpu_d.mask[s * nnode + node] != 0;
        for (size_t e = 0; e < nspec; ++e) {
          volatile float zero = 0.f;
          float want = wet ? zero + ac2[s * sstride + static_cast<size_t>(k - 1) * nspec + e] : 0.f;
          c.add(bits(cpu_d.sparse[(s * nsp + j) * nspec + e]) == bits(want), [&] { return std::string("sparse node=" + std::to_string(node)); });
        }
      }
    emit("O4_cpu_sparse_eq_swoina", c);
  }
  // O1: final state vs SWAN's serial output
  std::vector<uint64_t> mism_q(nq, 0), exc_q(nq, 0);
  {
    Cmp c;
    const size_t s = nst - 1;
    for (size_t qi = 0; qi < nq; ++qi) {
      auto e = load<uint32_t>(dir + "/" + b.qty[qi].file, nnode);
      const float ov = prm.ovexcv[qid[qi]];
      for (size_t n = 0; n < nnode; ++n) {
        const float v = cpu_d.values[(s * nnode + n) * nq + qi];
        bool ok;
        if (e[n] == kSentinel) {
          ok = bits(v) == bits(ov);
          ++exc_q[qi];
        } else {
          ok = bits(v) == e[n] && !(v == ov);
        }
        if (!ok) ++mism_q[qi];
        c.add(ok, [&] {
          char buf[200];
          std::snprintf(buf, sizeof buf, "%s ix=%zu iy=%zu k=%d swan=0x%08x roi=0x%08x (%.9g vs %.9g)",
                        b.qty[qi].name.c_str(), n % static_cast<size_t>(mxc), n / static_cast<size_t>(mxc), kgrpnt[n],
                        e[n], bits(v), static_cast<double>(fromb(e[n])), static_cast<double>(v));
          return std::string(buf);
        });
      }
    }
    emit("O1_cpu_eq_swan_serial", c);
  }

  // ---- cuda --------------------------------------------------------------------------------------------------------
  std::string cuda_note = "not requested";
  int bres = 0;
#ifdef SWG_HAVE_CUDA
  if (want_cuda) {
    if (!swg_roi_have_cuda()) die("--cuda but no CUDA device");
    cuda_note = "ran";
    // C1: B=1 per state, both layouts, against cpu
    Cmp c1;
    for (int layout = 0; layout < 2; ++layout) {
      const std::vector<float>& src = layout ? ac2f : ac2;
      float *d_ac2 = nullptr, *d_cols = nullptr;
      if (cudaMalloc(&d_ac2, src.size() * 4) != cudaSuccess || cudaMalloc(&d_cols, colv.size() * 4) != cudaSuccess)
        die("cudaMalloc state");
      cudaMemcpy(d_ac2, src.data(), src.size() * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(d_cols, colv.data(), colv.size() * 4, cudaMemcpyHostToDevice);
      SwgRoiPlan* p = nullptr;
      SwgRoiSelection sel = make_sel(cap, layout);
      check(swg_roi_plan_create(SWG_ROI_BACKEND_CUDA, &g, &prm, &sel, &p), "cuda plan", nullptr);
      SwgRoiOutputs dev{};
      check(swg_roi_plan_outputs(p, &dev), "cuda outputs", p);
      SwgRoiState st = make_state(d_ac2, layout, d_cols, nst);
      const Result& ref = layout ? cpu_f : cpu_d;
      Result one;
      for (size_t s = 0; s < nst; ++s) {
        one.resize(1, nnode, nq, nsp, nspec);
        SwgRoiOutputs h = one.outs();
        int32_t a = static_cast<int32_t>(s);
        check(swg_roi_extract(p, &st, &a, 1, &dev, nullptr), "cuda extract", p);
        check(swg_roi_download(p, nullptr, 1, &h, nullptr), "cuda download", p);
        cmp_rows(c1, layout ? "cuda1 freq" : "cuda1 dir", ref, s, one, 0, nnode, nq, nsp, nspec);
      }
      swg_roi_plan_destroy(p);
      cudaFree(d_ac2);
      cudaFree(d_cols);
    }
    emit("C1_cuda_b1_eq_cpu", c1);

    // C2: batch of bres resident slots, permuted active order
    size_t freeb = 0, totb = 0;
    cudaMemGetInfo(&freeb, &totb);
    const size_t per = (sstride + 4 * static_cast<size_t>(mcgrd)) * 4;
    bres = batch;
    while (bres > 1 && static_cast<size_t>(bres) * per > freeb / 2) --bres;
    std::vector<float> h_ac2(static_cast<size_t>(bres) * sstride), h_cols(4 * static_cast<size_t>(bres) * static_cast<size_t>(mcgrd));
    for (int s = 0; s < bres; ++s) {
      const size_t src = static_cast<size_t>(s) % nst;
      const float scale = std::ldexp(1.0f, static_cast<int>((static_cast<size_t>(s) / nst) % 3) - 1);  // 1/2, 1, 2
      for (size_t e = 0; e < sstride; ++e) h_ac2[static_cast<size_t>(s) * sstride + e] = ac2[src * sstride + e] * scale;
      for (size_t j = 0; j < 4; ++j)
        std::memcpy(h_cols.data() + (j * static_cast<size_t>(bres) + static_cast<size_t>(s)) * static_cast<size_t>(mcgrd),
                    colv.data() + (j * nst + src) * static_cast<size_t>(mcgrd), static_cast<size_t>(mcgrd) * 4);
    }
    float *d_ac2 = nullptr, *d_cols = nullptr;
    if (cudaMalloc(&d_ac2, h_ac2.size() * 4) != cudaSuccess || cudaMalloc(&d_cols, h_cols.size() * 4) != cudaSuccess)
      die("cudaMalloc batch");
    cudaMemcpy(d_ac2, h_ac2.data(), h_ac2.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cols, h_cols.data(), h_cols.size() * 4, cudaMemcpyHostToDevice);
    SwgRoiPlan* pc = nullptr;
    SwgRoiPlan* ph = nullptr;
    SwgRoiSelection sel = make_sel(bres, 0);
    check(swg_roi_plan_create(SWG_ROI_BACKEND_CUDA, &g, &prm, &sel, &pc), "cuda plan B", nullptr);
    check(swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &g, &prm, &sel, &ph), "cpu plan B", nullptr);
    std::vector<int32_t> perm(static_cast<size_t>(bres));
    for (int a = 0; a < bres; ++a) perm[static_cast<size_t>(a)] = (a * 37 + 11) % bres;  // permutation when gcd = 1
    {
      std::vector<uint8_t> seen(static_cast<size_t>(bres), 0);
      bool okp = true;
      for (int32_t v : perm) okp = okp && !seen[static_cast<size_t>(v)]++;
      if (!okp)
        for (int a = 0; a < bres; ++a) perm[static_cast<size_t>(a)] = bres - 1 - a;
    }
    SwgRoiOutputs dev{};
    check(swg_roi_plan_outputs(pc, &dev), "cuda outputs B", pc);
    SwgRoiState dst = make_state(d_ac2, 0, d_cols, static_cast<size_t>(bres));
    SwgRoiState hst = make_state(h_ac2.data(), 0, h_cols.data(), static_cast<size_t>(bres));
    Result rb, rh, one;
    rb.resize(static_cast<size_t>(bres), nnode, nq, nsp, nspec);
    rh.resize(static_cast<size_t>(bres), nnode, nq, nsp, nspec);
    SwgRoiOutputs ob = rb.outs(), oh = rh.outs();
    check(swg_roi_extract(pc, &dst, perm.data(), bres, &dev, nullptr), "cuda extract B", pc);
    check(swg_roi_download(pc, nullptr, bres, &ob, nullptr), "cuda download B", pc);
    check(swg_roi_extract(ph, &hst, perm.data(), bres, &oh, nullptr), "cpu extract B", ph);
    Cmp c2;
    cmp_rows(c2, "cudaB vs cpuB", rb, 0, rh, 0, nnode, nq, nsp, nspec);  // row 0
    for (int a = 1; a < bres; ++a)
      cmp_rows(c2, "cudaB vs cpuB", rb, static_cast<size_t>(a), rh, static_cast<size_t>(a), nnode, nq, nsp, nspec);
    for (int a = 0; a < bres; ++a) {  // singles on the device
      one.resize(1, nnode, nq, nsp, nspec);
      SwgRoiOutputs h = one.outs();
      check(swg_roi_extract(pc, &dst, &perm[static_cast<size_t>(a)], 1, &dev, nullptr), "cuda single B", pc);
      check(swg_roi_download(pc, nullptr, 1, &h, nullptr), "cuda download single", pc);
      cmp_rows(c2, "cudaB vs cuda1", rb, static_cast<size_t>(a), one, 0, nnode, nq, nsp, nspec);
    }
    emit("C2_cuda_batch_eq_singles_eq_cpu", c2);
    // C3: counters: 1 batch + bres singles
    SwgRoiCounters ct{};
    check(swg_roi_counters(pc, &ct), "counters", pc);
    uint64_t wet = 0;
    for (uint8_t m : rb.mask) wet += m;
    Cmp c3;
    c3.add(ct.extractions == static_cast<uint64_t>(1 + bres), [&] { return std::string("extractions"); });
    c3.add(ct.tasks == uint64_t{2} * static_cast<uint64_t>(bres) * nnode, [&] { return std::string("tasks"); });
    c3.add(ct.wet == 2 * wet, [&] { return std::string("wet"); });
    uint64_t slow = 0, und = 0;
    for (const auto& w : rb.wit) {
      slow += (w.flags & SWG_ROI_W_ATAN2_SLOW) ? 1 : 0;
      und += (w.flags & SWG_ROI_W_ATAN2_UNDECIDED) ? 1 : 0;
    }
    c3.add(ct.atan2_slow == 2 * slow, [&] { return std::string("atan2_slow"); });
    c3.add(ct.atan2_undecided == 2 * und, [&] { return std::string("atan2_undecided"); });
    emit("C3_cuda_counters", c3);
    swg_roi_plan_destroy(pc);
    swg_roi_plan_destroy(ph);
    cudaFree(d_ac2);
    cudaFree(d_cols);
  }
#else
  if (want_cuda) die("--cuda in a build without CUDA");
  (void)batch;
#endif
  js << "\n },\n \"cuda\": " << jstr(cuda_note) << ",\n \"cuda_batch\": " << bres << ",\n";

  // ---- O1 per quantity + branch census ------------------------------------------------------------------------
  js << " \"O1_per_quantity\": {";
  for (size_t qi = 0; qi < nq; ++qi)
    js << (qi ? ", " : "") << jstr(b.qty[qi].name) << ": {\"mismatched\": " << mism_q[qi]
       << ", \"swan_exception_nodes\": " << exc_q[qi] << "}";
  js << "},\n";
  auto census = [&](size_t s0, size_t s1) {
    uint64_t exc = 0, dry = 0, wet = 0, calm = 0, fit = 0, flat = 0, firstb = 0, lastb = 0, wrap = 0, slow = 0, und = 0;
    for (size_t s = s0; s < s1; ++s)
      for (size_t n = 0; n < nnode; ++n) {
        const auto& w = cpu_d.wit[s * nnode + n];
        if (kgrpnt[n] <= 1) ++exc;
        else if (!(w.flags & SWG_ROI_W_WET)) ++dry;
        if (w.flags & SWG_ROI_W_WET) ++wet;
        if (w.flags & SWG_ROI_W_CALM) ++calm;
        if (w.flags & SWG_ROI_W_TPS_FIT) ++fit;
        if (w.flags & SWG_ROI_W_TPS_FIT_FLAT) ++flat;
        if (w.flags & SWG_ROI_W_TPS_FIRST) ++firstb;
        if (w.flags & SWG_ROI_W_TPS_LAST) ++lastb;
        if (w.flags & SWG_ROI_W_DIR_WRAP) ++wrap;
        if (w.flags & SWG_ROI_W_ATAN2_SLOW) ++slow;
        if (w.flags & SWG_ROI_W_ATAN2_UNDECIDED) ++und;
      }
    std::ostringstream o;
    o << "{\"exception_nodes\": " << exc << ", \"dry_active\": " << dry << ", \"wet\": " << wet << ", \"calm\": " << calm
      << ", \"tps_fit\": " << fit << ", \"tps_fit_flat\": " << flat << ", \"tps_first_bin\": " << firstb
      << ", \"tps_last_bin\": " << lastb << ", \"dir_wrap\": " << wrap << ", \"atan2_slow\": " << slow
      << ", \"atan2_undecided\": " << und << "}";
    return o.str();
  };
  js << " \"census_final_state\": " << census(nst - 1, nst) << ",\n";
  js << " \"census_all_states\": " << census(0, nst) << ",\n";
  js << " \"total_mismatched\": " << total_mism << ",\n \"pass\": " << (total_mism == 0 ? "true" : "false") << "\n}\n";
  std::ofstream(outp) << js.str();
  std::printf("[roi_oracle] %s final-state census %s\n", b.tag.c_str(), census(nst - 1, nst).c_str());
  std::printf("[roi_oracle] %s %s\n", b.tag.c_str(), total_mism == 0 ? "PASS" : "FAIL");
  return total_mism == 0 ? 0 : 1;
}
