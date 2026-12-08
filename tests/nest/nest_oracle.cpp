// Oracle parity of the parent → nest handoff (lane m1b-canairy-serve).
//
// Inputs come from SWAN itself: the front end's capsule (swangpu SWG_CAPSULE: grid scalars, KGRPNT,
// SPCSIG, SPCDIR, DEP2), the pristine serial oracle's UNFORMATTED hotfile (final AC2) and the serial
// oracle's own NESTOUT file. The tool extracts the nest boundary with the CPU reference and (when built
// with CUDA and --cuda) the device extractor, and checks
//   (1) CPU extraction written as ASCII == the oracle's NESTOUT file, byte for byte
//   (2) oracle file → NestBnd → ASCII == oracle file (lossless round trip) and → .swnb → NestBnd identical
//   (3) CUDA raw result == CPU raw result bit for bit (status, FACTOR, values)
// and prints one JSON object (exit 0 only if every requested check passes).
//
// usage: nest_oracle --capsule C --hotfile H --reference NESTOUT --xoffs X --yoffs Y --nautical 0|1
//                    --ngrid "xpn ypn alpn xlenn ylenn mxn myn" [--cuda] [--out DIR]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "capsule/crc32.h"
#include "nest/nest_bnd.h"
#include "nest/nest_cuda.h"
#include "nest/nest_handoff.h"

using namespace swg::nest;

namespace {
std::string slurp(const std::string& p, bool* ok) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  *ok = static_cast<bool>(f) || f.eof();
  return ss.str();
}
bool spit(const std::string& p, const void* d, size_t n) {
  std::FILE* f = std::fopen(p.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(d, 1, n, f) == n;
  return std::fclose(f) == 0 && ok;
}
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else {
      o += c;
    }
  }
  return o + "\"";
}
size_t first_diff(const std::string& a, const std::string& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return i;
}
double secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
}  // namespace

int main(int argc, char** argv) {
  std::string capsule, hotfile, reference, ngrid, outdir;
  double xoffs = 0, yoffs = 0;
  int nautical = 1;
  bool cuda = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--capsule") capsule = next();
    else if (a == "--hotfile") hotfile = next();
    else if (a == "--reference") reference = next();
    else if (a == "--ngrid") ngrid = next();
    else if (a == "--xoffs") xoffs = std::strtod(next().c_str(), nullptr);
    else if (a == "--yoffs") yoffs = std::strtod(next().c_str(), nullptr);
    else if (a == "--nautical") nautical = std::atoi(next().c_str());
    else if (a == "--cuda") cuda = true;
    else if (a == "--out") outdir = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (capsule.empty() || hotfile.empty() || reference.empty() || ngrid.empty()) {
    std::fprintf(stderr, "usage: see header of tests/nest/nest_oracle.cpp\n");
    return 2;
  }
  std::string out = "{\"tool\":\"nest_oracle\"";
#if defined(SWG_NEST_MUTANT) && SWG_NEST_MUTANT != 0
  out += ",\"mutant\":" + std::to_string(SWG_NEST_MUTANT);
#endif
  bool pass = true;
  auto fail = [&](const std::string& key, const std::string& msg) {
    out += ",\"" + key + "\":" + jstr(msg);
    pass = false;
  };
  auto t0 = std::chrono::steady_clock::now();
  ParentGrid g;
  std::vector<float> dep2;
  std::string e = parent_from_capsule(capsule, &g, &dep2);
  if (!e.empty()) {
    std::printf("{\"tool\":\"nest_oracle\",\"pass\":false,\"error\":%s}\n", jstr(e).c_str());
    return 1;
  }
  HotFile hf;
  e = read_hotfile(hotfile, g.mcgrd, &hf);
  if (!e.empty()) {
    std::printf("{\"tool\":\"nest_oracle\",\"pass\":false,\"error\":%s}\n", jstr(e).c_str());
    return 1;
  }
  auto t1 = std::chrono::steady_clock::now();
  const bool kg_equal = hf.kgrpnt == g.kgrpnt && hf.mdc == g.mdc && hf.msc == g.msc;
  out += ",\"kgrpnt_capsule_eq_hotfile\":" + std::string(kg_equal ? "true" : "false");
  if (!kg_equal) pass = false;
  g.vertxt = hf.vertxt;
  g.projid = hf.projid;
  g.projnr = hf.projnr;
  // READXY swanser.ftn:164-165: XOFFS = REAL(XTMP) of the first coordinate pair read (CGRID origin)
  g.xoffs = static_cast<float>(xoffs);
  g.yoffs = static_cast<float>(yoffs);
  // every hotfile header record (coordinates, SPCSIG/PI2, SPCDIR*180./PI) bitwise == BACKUP from the capsule
  {
    const std::string be = check_hotfile_binding(g, hf);
    out += ",\"hotfile_binding_exact\":" + std::string(be.empty() ? "true" : "false");
    if (!be.empty()) fail("hotfile_binding_error", be);
  }
  g.bnaut = nautical;
  NestGridSpec ns;
  {
    std::istringstream is(ngrid);
    is >> ns.xpn >> ns.ypn >> ns.alpn >> ns.xlenn >> ns.ylenn >> ns.mxn >> ns.myn;
    if (!is) {
      std::printf("{\"tool\":\"nest_oracle\",\"pass\":false,\"error\":\"bad --ngrid\"}\n");
      return 2;
    }
  }
  NestPlan plan;
  e = build_plan(g, ns, &plan);
  if (!e.empty()) {
    std::printf("{\"tool\":\"nest_oracle\",\"pass\":false,\"error\":%s}\n", jstr(e).c_str());
    return 1;
  }
  out += ",\"mip\":" + std::to_string(plan.mip) + ",\"mcgrd\":" + std::to_string(g.mcgrd) + ",\"mdc\":" + std::to_string(g.mdc) +
         ",\"msc\":" + std::to_string(g.msc);
  out += ",\"plan_census\":{\"static_exc_swipol\":" + std::to_string(plan.n_static_exc) +
         ",\"static_nodata_swcmsp_swoina\":" + std::to_string(plan.n_static_nodata) +
         ",\"swipol_weights_zeroed\":" + std::to_string(plan.n_ip_zeroed) +
         ",\"swoina_weights_zeroed\":" + std::to_string(plan.n_sp_zeroed) +
         ",\"swoina_sumww_divide\":" + std::to_string(plan.n_sp_divide) + "}";

  // (1) CPU extraction vs the oracle's file
  ExtractRaw raw_cpu;
  auto t2 = std::chrono::steady_clock::now();
  extract_cpu(plan, hf.ac2.data(), dep2.data(), &raw_cpu);
  auto t3 = std::chrono::steady_clock::now();
  NestBnd ext;
  e = finalize(plan, raw_cpu, &ext);
  bool ok = false;
  const std::string ref_text = slurp(reference, &ok);
  if (!ok) fail("reference_error", "cannot read " + reference);
  std::string ext_text;
  if (e.empty()) e = write_ascii(ext, &ext_text);
  out += ",\"cpu_census\":{\"nodata_swipol_static\":" + std::to_string(raw_cpu.n_ip_static) + ",\"nodata_swipol_dry\":" +
         std::to_string(raw_cpu.n_ip_dry) + ",\"nodata_swipol_sumww\":" + std::to_string(raw_cpu.n_ip_sumww) +
         ",\"nodata_dep_le0\":" + std::to_string(raw_cpu.n_dep_le0) + ",\"nodata_swoina_static\":" +
         std::to_string(raw_cpu.n_sp_static) + ",\"nodata_swoina_dry\":" + std::to_string(raw_cpu.n_sp_dry) + ",\"zero\":" + std::to_string(raw_cpu.n_zero) + ",\"factor\":" +
         std::to_string(raw_cpu.n_factor) + ",\"negative_values\":" + std::to_string(raw_cpu.n_negative) + "}";
  {  // every NODATA location has exactly one recorded reason
    int64_t nod = 0;
    for (int32_t s : raw_cpu.status) nod += s == kNoData ? 1 : 0;
    const int64_t why = raw_cpu.n_ip_static + raw_cpu.n_ip_dry + raw_cpu.n_ip_sumww + raw_cpu.n_dep_le0 + raw_cpu.n_sp_static +
                        raw_cpu.n_sp_dry;
    out += std::string(",\"census_complete\":") + (nod == why ? "true" : "false");
    if (nod != why) pass = false;
  }
  out += ",\"cpu_extract_s\":" + std::to_string(secs(t2, t3)) + ",\"load_s\":" + std::to_string(secs(t0, t1));
  if (!e.empty()) {
    fail("cpu_error", e);
  } else {
    const bool same = ext_text == ref_text;
    out += ",\"cpu_ascii_bytes\":" + std::to_string(ext_text.size()) + ",\"reference_bytes\":" + std::to_string(ref_text.size()) +
           ",\"cpu_ascii_eq_oracle\":" + (same ? "true" : "false");
    out += ",\"reference_crc32\":\"" + [&] {
      char b[16];
      std::snprintf(b, sizeof b, "%08x", swg::crc32_update(0, ref_text.data(), ref_text.size()));
      return std::string(b);
    }() + "\"";
    if (!same) {
      pass = false;
      const size_t d = first_diff(ext_text, ref_text);
      const size_t ls = ref_text.rfind('\n', d == 0 ? 0 : d - 1);
      const size_t s0 = ls == std::string::npos ? 0 : ls + 1;
      out += ",\"first_diff_offset\":" + std::to_string(d) + ",\"oracle_line\":" + jstr(ref_text.substr(s0, 80)) +
             ",\"ours_line\":" + jstr(ext_text.substr(s0, 80));
    }
  }
  // (2) round trips of the oracle file
  NestBnd ref;
  e = read_ascii(ref_text, &ref);
  if (!e.empty()) {
    fail("read_error", e);
  } else {
    std::string back;
    e = write_ascii(ref, &back);
    const bool rt = e.empty() && back == ref_text;
    out += ",\"ascii_roundtrip_exact\":" + std::string(rt ? "true" : "false");
    if (!rt) pass = false;
    std::vector<uint8_t> bin;
    NestBnd fromb;
    e = to_binary(ref, &bin);
    if (e.empty()) e = from_binary(bin.data(), bin.size(), &fromb);
    if (e.empty()) e = compare(ref, fromb);
    std::string back2;
    if (e.empty()) e = write_ascii(fromb, &back2);
    const bool brt = e.empty() && back2 == ref_text;
    out += ",\"binary_roundtrip_exact\":" + std::string(brt ? "true" : "false") + ",\"binary_bytes\":" + std::to_string(bin.size());
    if (!brt) fail("binary_roundtrip_error", e);
    // the extraction's NestBnd equals what a reader of the oracle file gets (provenance excluded)
    if (pass) {
      NestBnd a = ext;
      a.producer = ref.producer;
      a.source = ref.source;
      e = compare(a, ref);
      out += ",\"extract_eq_reader_view\":" + std::string(e.empty() ? "true" : "false");
      if (!e.empty()) fail("reader_view_diff", e);
    }
    if (!outdir.empty() && e.empty()) {
      std::vector<uint8_t> eb;
      if (to_binary(ext, &eb).empty()) spit(outdir + "/nestbnd_cpu.swnb", eb.data(), eb.size());
    }
  }
  // (3) CUDA vs CPU
  if (cuda) {
    std::string why;
    if (!CudaExtractor::available(&why)) {
      fail("cuda_error", why);
    } else {
      CudaExtractor cx;
      void *d_ac2 = nullptr, *d_dep2 = nullptr;
      e = cx.prepare(plan);
      if (e.empty()) e = dev_alloc(&d_ac2, hf.ac2.size() * 4);
      if (e.empty()) e = dev_alloc(&d_dep2, dep2.size() * 4);
      if (e.empty()) e = dev_upload(d_ac2, hf.ac2.data(), hf.ac2.size() * 4);
      if (e.empty()) e = dev_upload(d_dep2, dep2.data(), dep2.size() * 4);
      ExtractRaw raw_gpu;
      double best = 1e9;
      for (int rep = 0; rep < 5 && e.empty(); ++rep) {
        auto a = std::chrono::steady_clock::now();
        e = cx.run(static_cast<const float*>(d_ac2), static_cast<const float*>(d_dep2));
        if (e.empty()) e = cx.sync();
        auto b = std::chrono::steady_clock::now();
        best = std::min(best, secs(a, b));
      }
      if (e.empty()) e = cx.fetch_raw(&raw_gpu);
      if (!e.empty()) {
        fail("cuda_error", e);
      } else {
        const bool st = raw_gpu.status == raw_cpu.status;
        const bool fo = std::memcmp(raw_gpu.facout.data(), raw_cpu.facout.data(), raw_cpu.facout.size() * 4) == 0;
        const bool va = std::memcmp(raw_gpu.values.data(), raw_cpu.values.data(), raw_cpu.values.size() * 4) == 0;
        out += ",\"cuda_eq_cpu\":{\"status\":" + std::string(st ? "true" : "false") + ",\"factor\":" + (fo ? "true" : "false") +
               ",\"values\":" + (va ? "true" : "false") + "},\"cuda_extract_best_s\":" + std::to_string(best) +
               ",\"cuda_device_bytes\":" + std::to_string(cx.bytes_device());
        if (!(st && fo && va)) pass = false;
        NestBnd gb;
        std::string gt;
        e = finalize(plan, raw_gpu, &gb);
        if (e.empty()) e = write_ascii(gb, &gt);
        const bool gs = e.empty() && gt == ref_text;
        out += ",\"cuda_ascii_eq_oracle\":" + std::string(gs ? "true" : "false");
        if (!gs) pass = false;
      }
      if (d_ac2) dev_free(d_ac2);
      if (d_dep2) dev_free(d_dep2);
    }
  }
  out += ",\"pass\":" + std::string(pass ? "true" : "false") + "}";
  std::printf("%s\n", out.c_str());
  return pass ? 0 : 1;
}
