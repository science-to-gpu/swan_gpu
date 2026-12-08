// swg-serve — persistent warm-context worker (lane m1b-canairy-serve). See serve.h.
#include "nest/serve.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <set>
#include <malloc.h>
#include <unistd.h>

#include "abi/gate.h"
#include "abi/hooks.h"
#include "abi/swg.h"
#include "capsule/crc32.h"

namespace swg {
namespace nest {

namespace {
using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

std::string num(double v) {
  char b[64];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}
std::string num9(float v) {  // round-trip exact echo of a REAL*4 value
  char b[64];
  std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v));
  return b;
}
std::string hex32(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}
std::string hex64(uint64_t v) {
  char b[32];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}
// strict key set of a request object
std::string keys_ok(const JVal& r, std::initializer_list<const char*> allowed) {
  std::set<std::string> a;
  for (const char* k : allowed) a.insert(k);
  a.insert("id");
  a.insert("op");
  for (const auto& kv : r.o)
    if (!a.count(kv.first)) return "unknown key '" + kv.first + "'";
  return "";
}
std::string get_str(const JVal& r, const char* k, std::string* v, bool required = true) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kStr) return std::string("'") + k + "' must be a string";
  if (x->s.empty() || x->s.size() > 4096) return std::string("'") + k + "' empty or too long";
  *v = x->s;
  return "";
}
std::string get_num(const JVal& r, const char* k, double* v, bool required = true) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kNum) return std::string("'") + k + "' must be a number";
  *v = x->n;
  return "";
}
std::string get_int(const JVal& r, const char* k, int64_t* v, int64_t lo, int64_t hi, bool required = true) {
  double d = 0;
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  std::string e = get_num(r, k, &d);
  if (!e.empty()) return e;
  if (d != std::floor(d) || d < static_cast<double>(lo) || d > static_cast<double>(hi))
    return std::string("'") + k + "' must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
  *v = static_cast<int64_t>(d);
  return "";
}
std::string get_bool(const JVal& r, const char* k, bool* v, bool required = true) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kBool) return std::string("'") + k + "' must be true/false";
  *v = x->b;
  return "";
}
bool name_ok(const std::string& s) {
  if (s.empty() || s.size() > 64) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) return false;
  return true;
}
bool all_finite(const float* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(p[i])) return false;
  return true;
}
// content digest: CRC-32 of the canonical binary without provenance strings, over everything before the
// 16-byte trailer (crc32, 0, "SWGNEND1"): a CRC over data + its own CRC is a constant residue
std::string digest(const NestBnd& b, uint32_t* crc) {
  NestBnd c = b;
  c.producer.clear();
  c.source.clear();
  std::vector<uint8_t> bin;
  const std::string e = to_binary(c, &bin);
  if (!e.empty()) return e;
  if (bin.size() < 16) return "internal: short binary";
  *crc = crc32_update(0, bin.data(), bin.size() - 16);
  return "";
}
}  // namespace

Server::Server(ServeOptions o) : opt_(std::move(o)) {
  std::random_device rd;
  token_key_ = (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^ static_cast<uint64_t>(::getpid());
}

Server::~Server() { release_all(); }
Server::P4Side::HostPin::~HostPin() { host_unpin(p); }

void Server::release_all() {
  p4_.clear();  // executors and ROI plans free their own device memory; staging buffers are in owned_
  m1pos_.clear();
  plans_.clear();  // extractors free their own buffers
  for (void* p : owned_) dev_free(p);
  owned_.clear();
  parents_.clear();
  ingests_.clear();
}

Server::DevTxn::~DevTxn() {
  if (done_) return;
  for (auto it = a_.rbegin(); it != a_.rend(); ++it) dev_free(it->first);
}

std::string Server::DevTxn::alloc(void** p, size_t bytes) {
  *p = nullptr;
  const std::string e = dev_alloc(p, bytes);
  if (!e.empty()) {
    *p = nullptr;
    return e;
  }
  a_.emplace_back(*p, bytes);
  return "";
}

void Server::DevTxn::commit() {
  // reserve first: after this nothing below can fail half-way
  s_->owned_.reserve(s_->owned_.size() + a_.size());
  for (const auto& x : a_) {
    s_->owned_.push_back(x.first);
    ++s_->n_dev_allocs_;
    s_->dev_bytes_ += static_cast<int64_t>(x.second);
  }
  s_->n_dev_allocs_ += ext_allocs_;
  s_->dev_bytes_ += ext_bytes_;
  done_ = true;
}

std::string Server::init() {
  std::string why;
  const bool have = CudaExtractor::available(&why);
  if (opt_.backend == "cuda" && !have) return "cuda backend requested: " + why;
  cuda_ = (opt_.backend == "cuda" || opt_.backend == "auto") && have;
  if (opt_.backend != "auto" && opt_.backend != "cuda" && opt_.backend != "cpu") return "backend must be auto|cuda|cpu";
  if (cuda_) {
    // warm the context now: the first job must not pay context creation (S1-style startup)
    DevTxn tx(this);
    void* p = nullptr;
    std::string e = tx.alloc(&p, 256);
    if (!e.empty()) return e;
    tx.commit();
  }
  for (const std::string& r : opt_.allow_roots) {
    const std::string e = fs_.add_root(r);
    if (!e.empty()) return e;
  }
  return "";
}

uint64_t Server::new_token() {
  // unique per process and unguessable across processes; never 0
  ++token_ctr_;
  uint64_t x = token_ctr_ * 0x9E3779B97F4A7C15ull ^ token_key_;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  ++tokens_issued_;
  return x == 0 ? 1 : x;
}

std::string Server::read_payload(const JVal* spec, int64_t expect_bytes, std::vector<uint8_t>* data) {
  if (!spec || spec->t != JVal::kObj) return "payload must be an object {path, bytes, crc32}";
  std::string e = keys_ok(*spec, {"path", "bytes", "crc32"});
  if (!e.empty()) return "payload: " + e;
  std::string path, crc;
  int64_t bytes = 0;
  if (!(e = get_str(*spec, "path", &path)).empty() || !(e = get_int(*spec, "bytes", &bytes, 1, opt_.max_file_bytes)).empty() ||
      !(e = get_str(*spec, "crc32", &crc)).empty())
    return "payload: " + e;
  if (crc.size() != 8 || crc.find_first_not_of("0123456789abcdef") != std::string::npos) return "payload: crc32 must be 8 lowercase hex digits";
  if (expect_bytes >= 0 && bytes != expect_bytes)
    return "payload: declared " + std::to_string(bytes) + " bytes, the request needs " + std::to_string(expect_bytes);
  // opened once (confined), sized on its descriptor, read only when the size is exactly the declared one
  if (!(e = fs_.read_all(path, bytes, data, bytes)).empty()) return "payload: " + e;
  if (hex32(crc32_update(0, data->data(), data->size())) != crc) return "payload: crc32 mismatch " + path;
  return "";
}

std::string Server::handle(const std::string& line) {
  const auto t0 = Clock::now();
  JVal r;
  std::string id = "null";
  std::string e = parse_json(line, &r);
  std::string body;
  if (e.empty() && r.t != JVal::kObj) e = "request must be a JSON object";
  if (e.empty()) {
    if (const JVal* x = r.get("id")) {
      if (x->t == JVal::kNum && x->n == std::floor(x->n) && std::fabs(x->n) < 9.0e15) id = num(x->n);
      else if (x->t == JVal::kStr && x->s.size() <= 128) id = json_quote(x->s);
      else e = "'id' must be an integer or a short string";
    }
  }
  std::string op;
  if (e.empty()) e = get_str(r, "op", &op);
  if (e.empty()) {
    ++jobs_;
    if (op == "hello") e = op_hello(r, &body);
    else if (op == "load_parent") e = op_load_parent(r, &body);
    else if (op == "load_state") e = op_load_state(r, &body);
    else if (op == "derive_state") e = op_derive_state(r, &body);
    else if (op == "plan") e = op_plan(r, &body);
    else if (op == "extract") e = op_extract(r, &body);
    else if (op == "ingest") e = op_ingest(r, &body);
    else if (op == "handoff") e = op_handoff(r, &body);
    else if (op == "load_m1pos") e = op_load_m1pos(r, &body);
    else if (op == "solve_m1pos") e = op_solve_m1pos(r, &body);
    else if (op == "stats") e = op_stats(r, &body);
    else if (op == "load_p4") e = op_load_p4(r, &body);
    else if (op == "run_p4") e = op_run_p4(r, &body);
#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
    else if (op == "fault_arm") e = op_fault_arm(r, &body);
#endif
    else if (op == "shutdown") {
      e = keys_ok(r, {});
      if (e.empty()) shutdown_ = true;
    } else e = "unknown op '" + op + "'";
  }
  if (!e.empty()) {
    ++errors_;
    return "{\"id\":" + id + ",\"ok\":false,\"error\":" + json_quote(e) + ",\"us\":" + num(us_since(t0)) + "}";
  }
  return "{\"id\":" + id + ",\"ok\":true" + body + ",\"us\":" + num(us_since(t0)) + "}";
}

std::string Server::op_hello(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {});
  if (!e.empty()) return e;
  *o = ",\"protocol\":\"swg-serve/1\",\"backend\":\"" + std::string(cuda_ ? "cuda" : "cpu") + "\",\"build\":" +
       json_quote(SWG_BUILD_ID) + ",\"oracle_exe_sha256\":" + json_quote(SWG_ORACLE_EXE_SHA256) +
       ",\"pid\":" + std::to_string(::getpid());
#if defined(SWG_NEST_MUTANT) && SWG_NEST_MUTANT != 0
  *o += ",\"mutant\":" + std::to_string(SWG_NEST_MUTANT);
#endif
  if (cuda_) {
    std::string name;
    int ma = 0, mi = 0;
    size_t fr = 0, to = 0;
    if (dev_info(&name, &ma, &mi, &fr, &to).empty())
      *o += ",\"device\":" + json_quote(name) + ",\"cc\":\"" + std::to_string(ma) + std::to_string(mi) + "\",\"vram_free\":" +
            std::to_string(fr) + ",\"vram_total\":" + std::to_string(to);
  }
  return "";
}

std::string Server::op_load_parent(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "capsule", "hotfile", "xoffs", "yoffs", "nautical", "slots"});
  if (!e.empty()) return e;
  std::string name, cap, hot;
  double xo = 0, yo = 0;
  bool naut = true;
  int64_t nslots = 2;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "capsule", &cap)).empty() ||
      !(e = get_str(r, "hotfile", &hot)).empty() || !(e = get_num(r, "xoffs", &xo)).empty() ||
      !(e = get_num(r, "yoffs", &yo)).empty() || !(e = get_bool(r, "nautical", &naut)).empty() ||
      !(e = get_int(r, "slots", &nslots, 1, 16, false)).empty())
    return e;
  if (!name_ok(name)) return "bad name";
  if (parents_.count(name)) return "parent '" + name + "' exists";
  if (m1pos_.count(name)) return "name '" + name + "' collides with an m1pos case";
  const auto t0 = Clock::now();
  Parent p;
  std::vector<float> dep2;
  {
    std::vector<uint8_t> bytes;
    if (!(e = fs_.read_all(cap, opt_.max_file_bytes, &bytes)).empty()) return "capsule: " + e;
    if (!(e = parent_from_capsule_bytes(std::move(bytes), cap, &p.g, &dep2)).empty()) return e;
  }
  HotFile hf;
  {
    int fd = -1;
    int64_t size = 0;
    if (!(e = fs_.open_read(hot, &fd, &size)).empty()) return "hotfile: " + e;
    std::FILE* f = ::fdopen(fd, "rb");
    if (!f) {
      ::close(fd);
      return "hotfile: cannot read " + hot;
    }
    e = read_hotfile_fp(f, hot, p.g.mcgrd, &hf);
    std::fclose(f);
    if (!e.empty()) return e;
  }
  // READXY swanser.ftn:164-165: XOFFS = REAL(XTMP); BACKUP wrote XCGRID+XOFFS with exactly this REAL
  p.g.xoffs = static_cast<float>(xo);
  p.g.yoffs = static_cast<float>(yo);
  if (!(e = check_hotfile_binding(p.g, hf)).empty()) return e;
  if (!all_finite(hf.ac2.data(), hf.ac2.size()) || !all_finite(dep2.data(), dep2.size())) return "parent state has non-finite values";
  p.g.vertxt = hf.vertxt;
  p.g.projid = hf.projid;
  p.g.projnr = hf.projnr;
  p.g.bnaut = naut ? 1 : 0;
  p.nbin = int64_t(p.g.mdc) * p.g.msc;
  const double t_load = us_since(t0);
  const auto t1 = Clock::now();
  p.slots.resize(static_cast<size_t>(nslots));
  const size_t ab = hf.ac2.size() * 4, db = dep2.size() * 4;
  const uint32_t crc = crc32_update(0, hf.ac2.data(), ab);
  DevTxn tx(this);  // every slot or none: a failure (OOM) frees what this request allocated
  if (cuda_) {
    for (Slot& s : p.slots)
      if (!(e = tx.alloc(reinterpret_cast<void**>(&s.d_ac2), ab)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&s.d_dep2), db)).empty())
        return e;
    if (!(e = dev_upload(p.slots[0].d_ac2, hf.ac2.data(), ab)).empty() || !(e = dev_upload(p.slots[0].d_dep2, dep2.data(), db)).empty())
      return e;
  } else {
    p.slots[0].h_ac2 = std::move(hf.ac2);
    p.slots[0].h_dep2 = std::move(dep2);
  }
  p.slots[0].filled = true;
  *o = ",\"parent\":" + json_quote(name) + ",\"mxc\":" + std::to_string(p.g.mxc) + ",\"myc\":" + std::to_string(p.g.myc) +
       ",\"mcgrd\":" + std::to_string(p.g.mcgrd) + ",\"mdc\":" + std::to_string(p.g.mdc) + ",\"msc\":" + std::to_string(p.g.msc) +
       ",\"slots\":" + std::to_string(nslots) + ",\"ac2_crc32\":\"" + hex32(crc) + "\",\"read_us\":" + num(t_load) +
       ",\"upload_us\":" + num(us_since(t1)) + ",\"hotfile_binding\":\"exact\"";
  parents_.emplace(name, std::move(p));
  tx.commit();
  return "";
}

std::string Server::op_load_state(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"parent", "slot", "ac2", "dep2"});
  if (!e.empty()) return e;
  std::string pn;
  int64_t slot = 0;
  if (!(e = get_str(r, "parent", &pn)).empty() || !(e = get_int(r, "slot", &slot, 0, 15)).empty()) return e;
  auto it = parents_.find(pn);
  if (it == parents_.end()) return "unknown parent '" + pn + "'";
  Parent& p = it->second;
  // A solver-owned parent (load_m1pos as_parent) is written ONLY by its own successful solve_m1pos: an external
  // write would publish state no solve produced (critic m1b-m1pos Pass 2 A2). Refused before any read or upload.
  if (p.m1pos_owner) return "parent '" + pn + "' is owned by an m1pos case: load_state refused";
  if (slot >= static_cast<int64_t>(p.slots.size())) return "slot out of range";
  std::vector<uint8_t> a, d;
  if (!(e = read_payload(r.get("ac2"), int64_t(p.g.mcgrd) * p.nbin * 4, &a)).empty()) return "ac2 " + e;
  if (!(e = read_payload(r.get("dep2"), int64_t(p.g.mcgrd) * 4, &d)).empty()) return "dep2 " + e;
  if (!all_finite(reinterpret_cast<const float*>(a.data()), a.size() / 4) || !all_finite(reinterpret_cast<const float*>(d.data()), d.size() / 4))
    return "state has non-finite values";
  Slot& s = p.slots[static_cast<size_t>(slot)];
  s.filled = false;
  if (cuda_) {
    if (!(e = dev_upload(s.d_ac2, a.data(), a.size())).empty() || !(e = dev_upload(s.d_dep2, d.data(), d.size())).empty()) return e;
  } else {
    s.h_ac2.assign(reinterpret_cast<const float*>(a.data()), reinterpret_cast<const float*>(a.data()) + a.size() / 4);
    s.h_dep2.assign(reinterpret_cast<const float*>(d.data()), reinterpret_cast<const float*>(d.data()) + d.size() / 4);
  }
  s.filled = true;
  *o = ",\"slot\":" + std::to_string(slot);
  return "";
}

std::string Server::op_derive_state(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"parent", "from", "to", "ac2_scale", "dep2_shift"});
  if (!e.empty()) return e;
  std::string pn;
  int64_t from = 0, to = 0;
  double sc = 1, sh = 0;
  if (!(e = get_str(r, "parent", &pn)).empty() || !(e = get_int(r, "from", &from, 0, 15)).empty() ||
      !(e = get_int(r, "to", &to, 0, 15)).empty() || !(e = get_num(r, "ac2_scale", &sc)).empty() ||
      !(e = get_num(r, "dep2_shift", &sh)).empty())
    return e;
  auto it = parents_.find(pn);
  if (it == parents_.end()) return "unknown parent '" + pn + "'";
  Parent& p = it->second;
  if (p.m1pos_owner) return "parent '" + pn + "' is owned by an m1pos case: derive_state refused";
  if (from >= static_cast<int64_t>(p.slots.size()) || to >= static_cast<int64_t>(p.slots.size())) return "slot out of range";
  if (from == to) return "from and to must differ";
  Slot &a = p.slots[static_cast<size_t>(from)], &b = p.slots[static_cast<size_t>(to)];
  if (!a.filled) return "source slot is empty";
  const float fs = static_cast<float>(sc), fd = static_cast<float>(sh);
  if (!std::isfinite(fs) || !std::isfinite(fd) || !(fs > 0.0f)) return "ac2_scale must be finite > 0, dep2_shift finite";
  const int64_t na = int64_t(p.g.mcgrd) * p.nbin, nd = p.g.mcgrd;
  const auto t0 = Clock::now();
  b.filled = false;
  if (cuda_) {
    if (!(e = dev_copy(b.d_ac2, a.d_ac2, static_cast<size_t>(na) * 4)).empty() ||
        !(e = dev_copy(b.d_dep2, a.d_dep2, static_cast<size_t>(nd) * 4)).empty() || !(e = dev_scale(b.d_ac2, na, fs)).empty() ||
        !(e = dev_add(b.d_dep2, nd, fd)).empty() || !(e = dev_sync()).empty())
      return e;
  } else {
    b.h_ac2.resize(static_cast<size_t>(na));
    b.h_dep2.resize(static_cast<size_t>(nd));
    for (int64_t i = 0; i < na; ++i) b.h_ac2[static_cast<size_t>(i)] = a.h_ac2[static_cast<size_t>(i)] * fs;
    for (int64_t i = 0; i < nd; ++i) b.h_dep2[static_cast<size_t>(i)] = a.h_dep2[static_cast<size_t>(i)] + fd;
  }
  b.filled = true;
  *o = ",\"slot\":" + std::to_string(to) + ",\"derive_us\":" + num(us_since(t0));
  return "";
}

std::string Server::op_plan(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "parent", "ngrid"});
  if (!e.empty()) return e;
  std::string name, pn;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "parent", &pn)).empty()) return e;
  if (!name_ok(name)) return "bad name";
  if (plans_.count(name)) return "plan '" + name + "' exists";
  auto it = parents_.find(pn);
  if (it == parents_.end()) return "unknown parent '" + pn + "'";
  const JVal* ng = r.get("ngrid");
  if (!ng || ng->t != JVal::kObj) return "missing 'ngrid' object";
  if (!(e = keys_ok(*ng, {"xpn", "ypn", "alpn", "xlenn", "ylenn", "mxn", "myn"})).empty()) return "ngrid: " + e;
  NestGridSpec s;
  double a = 0, xl = 0, yl = 0;
  int64_t mx = 0, my = 0;
  if (!(e = get_num(*ng, "xpn", &s.xpn)).empty() || !(e = get_num(*ng, "ypn", &s.ypn)).empty() ||
      !(e = get_num(*ng, "alpn", &a)).empty() || !(e = get_num(*ng, "xlenn", &xl)).empty() ||
      !(e = get_num(*ng, "ylenn", &yl)).empty() || !(e = get_int(*ng, "mxn", &mx, 1, 1000000)).empty() ||
      !(e = get_int(*ng, "myn", &my, 1, 1000000)).empty())
    return "ngrid: " + e;
  s.alpn = static_cast<float>(a);
  s.xlenn = static_cast<float>(xl);
  s.ylenn = static_cast<float>(yl);
  s.mxn = static_cast<int32_t>(mx);
  s.myn = static_cast<int32_t>(my);
  PlanEntry pe;
  pe.parent = pn;
  if (!(e = build_plan(it->second.g, s, &pe.plan)).empty()) return e;
  const int64_t nbin = int64_t(pe.plan.mdc) * pe.plan.msc;
  pe.raw.resize(pe.plan.mip, nbin, !cuda_);  // the CUDA path keeps the values on the device
  DevTxn tx(this);  // the extractor frees its own buffers when pe dies (failure); counted only at commit
  if (cuda_) {
    pe.cx.reset(new CudaExtractor());
    if (!(e = pe.cx->prepare(pe.plan)).empty()) return e;
    if (!(e = tx.alloc(reinterpret_cast<void**>(&pe.out.d_rfac), static_cast<size_t>(pe.plan.mip) * 4)).empty()) return e;
    tx.count_external(6, pe.cx->bytes_device());
    pe.out.d_values = pe.cx->device().values;
    pe.out.d_status = pe.cx->device().status;
  }
  *o = ",\"plan\":" + json_quote(name) + ",\"mip\":" + std::to_string(pe.plan.mip) + ",\"static_exc\":" +
       std::to_string(pe.plan.n_static_exc) + ",\"static_nodata\":" + std::to_string(pe.plan.n_static_nodata) +
       ",\"device_bytes\":" + std::to_string(pe.cx ? pe.cx->bytes_device() + pe.plan.mip * 4 : 0);
  plans_.emplace(name, std::move(pe));
  tx.commit();
  return "";
}

std::string Server::op_extract(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"plan", "slot", "job"});
  if (!e.empty()) return e;
  std::string pn, job;
  int64_t slot = 0;
  if (!(e = get_str(r, "plan", &pn)).empty() || !(e = get_int(r, "slot", &slot, 0, 15)).empty() ||
      !(e = get_str(r, "job", &job, false)).empty())
    return e;
  auto it = plans_.find(pn);
  if (it == plans_.end()) return "unknown plan '" + pn + "'";
  PlanEntry& pe = it->second;
  Parent& p = parents_.at(pe.parent);
  if (slot >= static_cast<int64_t>(p.slots.size()) || !p.slots[static_cast<size_t>(slot)].filled) return "state slot empty";
  Slot& s = p.slots[static_cast<size_t>(slot)];
  // the previous boundary of this plan is overwritten: its token dies first (FINDINGS S13)
  pe.out.token = 0;
  pe.out.host_values = false;
  const auto t0 = Clock::now();
  double t_kernel = 0, t_head = 0;
  if (cuda_) {
    if (!(e = pe.cx->run(s.d_ac2, s.d_dep2)).empty() || !(e = pe.cx->sync()).empty()) return e;
    t_kernel = us_since(t0);
    const auto t1 = Clock::now();
    if (!(e = pe.cx->fetch_head(&pe.raw.status, &pe.raw.facout, &pe.raw.nonfinite)).empty()) return e;
    if (!(e = finalize_head(pe.plan, pe.raw.status, pe.raw.facout, pe.raw.nonfinite, &pe.out.host)).empty()) return e;
    // RFAC as the nest reads it goes back next to the device values (4 bytes per location)
    if (!(e = dev_upload(pe.out.d_rfac, pe.out.host.rfac.data(), pe.out.host.rfac.size() * 4)).empty()) return e;
    t_head = us_since(t1);
  } else {
    extract_cpu(pe.plan, s.h_ac2.data(), s.h_dep2.data(), &pe.raw);
    t_kernel = us_since(t0);
    const auto t1 = Clock::now();
    if (!(e = finalize(pe.plan, pe.raw, &pe.out.host)).empty()) return e;
    pe.out.host_values = true;
    t_head = us_since(t1);
  }
  int64_t nf = 0, nz = 0, nn = 0;
  for (int32_t st : pe.out.host.status) {
    if (st == kFactor) ++nf;
    else if (st == kZero) ++nz;
    else ++nn;
  }
  pe.out.token = new_token();
  pe.out.origin = "extract:" + pn + (job.empty() ? "" : ":" + job);
  ++pe.jobs;
  *o = ",\"token\":\"" + hex64(pe.out.token) + "\",\"factor\":" + std::to_string(nf) + ",\"zero\":" + std::to_string(nz) +
       ",\"nodata\":" + std::to_string(nn) + ",\"extract_us\":" + num(t_kernel) + ",\"finalize_us\":" + num(t_head) +
       ",\"resident\":" + (cuda_ ? "true" : "false");
  return "";
}

std::string Server::load_boundary_fresh(const JVal& src, NestBnd* b) {
  std::string e = keys_ok(src, {"ascii", "binary"});
  if (!e.empty()) return e;
  const JVal* a = src.get("ascii");
  const JVal* bi = src.get("binary");
  if ((a != nullptr) == (bi != nullptr)) return "exactly one of 'ascii' or 'binary' is required";
  if (a) {
    if (a->t != JVal::kObj) return "'ascii' must be an object {path}";
    if (!(e = keys_ok(*a, {"path"})).empty()) return "ascii: " + e;
    std::string path;
    if (!(e = get_str(*a, "path", &path)).empty()) return "ascii: " + e;
    std::vector<uint8_t> bytes;
    if (!(e = fs_.read_all(path, opt_.max_file_bytes, &bytes)).empty()) return "ascii: " + e;
    return read_ascii(std::string(bytes.begin(), bytes.end()), b);
  }
  std::vector<uint8_t> data;
  if (!(e = read_payload(bi, -1, &data)).empty()) return "binary " + e;
  return from_binary(data.data(), data.size(), b);
}

std::string Server::expect_ok(const JVal* ex, const NestBnd& b) const {
  if (!ex) return "";
  if (ex->t != JVal::kObj) return "'expect' must be an object";
  std::string e = keys_ok(*ex, {"n_loc", "msc", "mdc", "freq_hz", "dir_deg", "coord_kind", "dir_kind"});
  if (!e.empty()) return "expect: " + e;
  int64_t v = 0;
  if (ex->get("n_loc") && (!(e = get_int(*ex, "n_loc", &v, 1, kMaxLoc)).empty() || v != b.n_loc))
    return e.empty() ? "expect: n_loc mismatch (" + std::to_string(b.n_loc) + ")" : e;
  if (ex->get("msc") && (!(e = get_int(*ex, "msc", &v, 1, kMaxMsc)).empty() || v != b.msc))
    return e.empty() ? "expect: msc mismatch (" + std::to_string(b.msc) + ")" : e;
  if (ex->get("mdc") && (!(e = get_int(*ex, "mdc", &v, 1, kMaxMdc)).empty() || v != b.mdc))
    return e.empty() ? "expect: mdc mismatch (" + std::to_string(b.mdc) + ")" : e;
  if (ex->get("coord_kind") && (!(e = get_int(*ex, "coord_kind", &v, 0, 1)).empty() || v != b.coord_kind))
    return e.empty() ? "expect: coord_kind mismatch" : e;
  if (ex->get("dir_kind") && (!(e = get_int(*ex, "dir_kind", &v, 0, 1)).empty() || v != b.dir_kind))
    return e.empty() ? "expect: dir_kind mismatch" : e;
  auto arr = [&](const char* k, const std::vector<float>& have) -> std::string {
    const JVal* x = ex->get(k);
    if (!x) return "";
    if (x->t != JVal::kArr || x->a.size() != have.size()) return std::string("expect: ") + k + " length mismatch";
    for (size_t i = 0; i < have.size(); ++i)
      if (x->a[i].t != JVal::kNum || static_cast<float>(x->a[i].n) != have[i])
        return std::string("expect: ") + k + " mismatch at " + std::to_string(i + 1);
    return "";
  };
  if (!(e = arr("freq_hz", b.freq_hz)).empty()) return e;
  return arr("dir_deg", b.dir_deg);
}

std::string Server::op_ingest(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "ascii", "binary", "expect"});
  if (!e.empty()) return e;
  std::string name;
  if (!(e = get_str(r, "name", &name)).empty()) return e;
  if (!name_ok(name)) return "bad name";
  JVal src;
  src.t = JVal::kObj;
  if (const JVal* a = r.get("ascii")) src.o.emplace_back("ascii", *a);
  if (const JVal* b = r.get("binary")) src.o.emplace_back("binary", *b);
  const auto t0 = Clock::now();
  NestBnd b;
  if (!(e = load_boundary_fresh(src, &b)).empty()) return e;
  if (!(e = expect_ok(r.get("expect"), b)).empty()) return e;
  const double t_parse = us_since(t0);
  // everything is validated before anything is touched: a refused request leaves the slot (and the live
  // token it holds) as it was. The capacity rule is the same on both backends (protocol parity).
  const int64_t nv = static_cast<int64_t>(b.values.size());
  auto it = ingests_.find(name);
  if (it != ingests_.end() && (nv > it->second.cap_values || b.n_loc > it->second.cap_loc))
    return "ingest slot '" + name + "' was sized for a smaller boundary; use a new name";
  const auto t1 = Clock::now();
  if (it == ingests_.end()) {
    IngestEntry fresh;
    DevTxn tx(this);  // all three buffers or none
    if (cuda_) {
      Boundary& ob = fresh.out;
      if (!(e = tx.alloc(reinterpret_cast<void**>(&ob.d_values), static_cast<size_t>(nv) * 4)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&ob.d_rfac), static_cast<size_t>(b.n_loc) * 4)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&ob.d_status), static_cast<size_t>(b.n_loc) * 4)).empty())
        return e;
      if (!(e = dev_upload(ob.d_values, b.values.data(), b.values.size() * 4)).empty() ||
          !(e = dev_upload(ob.d_rfac, b.rfac.data(), b.rfac.size() * 4)).empty() ||
          !(e = dev_upload(ob.d_status, b.status.data(), b.status.size() * 4)).empty())
        return e;
    }
    fresh.cap_values = nv;
    fresh.cap_loc = b.n_loc;
    it = ingests_.emplace(name, std::move(fresh)).first;
    tx.commit();
  } else if (cuda_) {
    // the upload overwrites the device data the slot's token names: from here on that token dies
    IngestEntry& ie = it->second;
    ie.out.token = 0;
    if (!(e = dev_upload(ie.out.d_values, b.values.data(), b.values.size() * 4)).empty() ||
        !(e = dev_upload(ie.out.d_rfac, b.rfac.data(), b.rfac.size() * 4)).empty() ||
        !(e = dev_upload(ie.out.d_status, b.status.data(), b.status.size() * 4)).empty())
      return e;
  }
  IngestEntry& ie = it->second;
  ie.out.host = std::move(b);
  ie.out.host_values = true;
  ie.out.token = new_token();
  ie.out.origin = "ingest:" + name;
  *o = ",\"token\":\"" + hex64(ie.out.token) + "\",\"n_loc\":" + std::to_string(ie.out.host.n_loc) + ",\"msc\":" +
       std::to_string(ie.out.host.msc) + ",\"mdc\":" + std::to_string(ie.out.host.mdc) + ",\"parse_us\":" + num(t_parse) +
       ",\"upload_us\":" + num(us_since(t1)) + ",\"resident\":" + (cuda_ ? "true" : "false");
  return "";
}

std::string Server::boundary_host(Boundary* b, PlanEntry* pe) {
  if (b->host_values) return "";
  if (!pe) return "internal: boundary without values";
  b->host.values.resize(static_cast<size_t>(int64_t(b->host.n_loc) * b->host.nbin()));
  std::string e = dev_download(b->host.values.data(), b->d_values, b->host.values.size() * 4);
  if (!e.empty()) return e;
  b->host_values = true;
  const std::string ve = validate(b->host);
  if (!ve.empty()) return "device boundary invalid: " + ve;
  return "";
}

std::string Server::op_handoff(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"token", "expect", "fallback", "write_ascii", "write_binary", "digest"});
  if (!e.empty()) return e;
  std::string tok, wa, wb;
  bool dig = false;
  if (!(e = get_str(r, "token", &tok)).empty() || !(e = get_str(r, "write_ascii", &wa, false)).empty() ||
      !(e = get_str(r, "write_binary", &wb, false)).empty() || !(e = get_bool(r, "digest", &dig, false)).empty())
    return e;
  if (tok.size() != 16 || tok.find_first_not_of("0123456789abcdef") != std::string::npos) return "token must be 16 lowercase hex digits";
  if (!wa.empty() && !(e = fs_.check_write(wa)).empty()) return e;
  if (!wb.empty() && !(e = fs_.check_write(wb)).empty()) return e;
  const uint64_t t = std::strtoull(tok.c_str(), nullptr, 16);
  Boundary* hit = nullptr;
  PlanEntry* hit_plan = nullptr;
  for (auto& kv : plans_)
    if (t != 0 && kv.second.out.token == t) {
      hit = &kv.second.out;
      hit_plan = &kv.second;
    }
  for (auto& kv : ingests_)
    if (t != 0 && kv.second.out.token == t) hit = &kv.second.out;
  Boundary fresh;
  std::string source = "token";
  const bool by_token = hit != nullptr;
  if (!hit) {
    ++stale_tokens_;
    const JVal* fb = r.get("fallback");
    if (!fb) return "stale or unknown token (no fallback given; a token is valid for one consumer)";
    if (fb->t != JVal::kObj) return "'fallback' must be an object";
    if (!(e = load_boundary_fresh(*fb, &fresh.host)).empty()) return "fallback: " + e;
    fresh.host_values = true;
    hit = &fresh;
    source = "fallback";
    ++fallbacks_;
  }
  if (!(e = expect_ok(r.get("expect"), hit->host)).empty()) return e;
  const auto t0 = Clock::now();
  if (dig || !wa.empty() || !wb.empty()) {
    if (!(e = boundary_host(hit, hit_plan)).empty()) return e;
  }
  const double t_fetch = us_since(t0);
  *o = ",\"source\":\"" + source + "\",\"origin\":" + json_quote(hit->origin.empty() ? source : hit->origin) +
       ",\"n_loc\":" + std::to_string(hit->host.n_loc) + ",\"msc\":" + std::to_string(hit->host.msc) + ",\"mdc\":" +
       std::to_string(hit->host.mdc) + ",\"resident\":" + ((cuda_ && source == "token") ? "true" : "false");
  if (dig) {
    uint32_t c = 0;
    if (!(e = digest(hit->host, &c)).empty()) return e;
    *o += ",\"digest\":\"" + hex32(c) + "\"";
  }
  if (!wb.empty()) {
    std::vector<uint8_t> bin;
    if (!(e = to_binary(hit->host, &bin)).empty() || !(e = fs_.write_atomic(wb, bin.data(), bin.size())).empty()) return e;
    *o += ",\"binary_bytes\":" + std::to_string(bin.size()) + ",\"binary_crc32\":\"" + hex32(crc32_update(0, bin.data(), bin.size())) + "\"";
  }
  if (!wa.empty()) {
    std::string text;
    if (!(e = write_ascii(hit->host, &text)).empty() || !(e = fs_.write_atomic(wa, text.data(), text.size())).empty()) return e;
    *o += ",\"ascii_bytes\":" + std::to_string(text.size()) + ",\"ascii_crc32\":\"" + hex32(crc32_update(0, text.data(), text.size())) + "\"";
  }
  *o += ",\"fetch_us\":" + num(t_fetch);
  if (by_token) {  // one consumer; consumed only by a handoff that succeeded
    hit->token = 0;
    ++tokens_consumed_;
  }
  return "";
}

// Feature gate of one M1-POS capsule, shared by load_m1pos and load_p4 / run_p4 (lane m2-p4-operational refactor,
// behaviour unchanged).
std::string admit_m1pos_capsule(const Capsule& cap, std::string* admission) {
  // Feature gate: exactly the hosted admission (abi.cpp swg_create → evaluate_gate over the rank-0
  // integer/logical options + SLOT1.ZERO). Release targets have no hooks provider → gpu-validated only.
  {
    std::map<std::string, int64_t> iopt;
    for (const Entry& ce : cap.entries()) {
      if (ce.meta.rank != 0 || (ce.meta.dtype != SWG_I32 && ce.meta.dtype != SWG_LOGICAL) || ce.bytes != 4) continue;
      int32_t v;
      std::memcpy(&v, ce.data, 4);
      iopt[ce.meta.name] = v;
    }
    const Entry* a2 = cap.find("AC2");
    const Entry* cd = cap.find("COMPDA");
    auto jhs = iopt.find("JHS");
    if (a2 && cd && jhs != iopt.end() && a2->meta.dtype == SWG_F32 && cd->meta.dtype == SWG_F32 && a2->meta.rank == 3 &&
        cd->meta.rank == 2 && a2->meta.shape[2] >= 1 && jhs->second >= 1 && jhs->second <= cd->meta.shape[1]) {
      const uint64_t per_point = static_cast<uint64_t>(a2->meta.shape[0]) * static_cast<uint64_t>(a2->meta.shape[1]);
      const uint64_t coff = 4 * static_cast<uint64_t>(jhs->second - 1) * static_cast<uint64_t>(cd->meta.shape[0]);
      int64_t z = (per_point * 4 <= a2->bytes && coff + 4 <= cd->bytes) ? 1 : 0;
      for (uint64_t i = 0; z && i < per_point * 4; ++i)
        if (a2->data[i] != 0) z = 0;
      for (uint64_t i = 0; z && i < 4; ++i)
        if (cd->data[coff + i] != 0) z = 0;
      iopt["SLOT1.ZERO"] = z;
    }
    class MapOptions final : public OptionSource {
     public:
      explicit MapOptions(const std::map<std::string, int64_t>& m) : m_(m) {}
      bool get_int(const std::string& k, int64_t* v) const override {
        auto it = m_.find(k);
        if (it == m_.end()) return false;
        *v = it->second;
        return true;
      }
     private:
      const std::map<std::string, int64_t>& m_;
    };
    ValidationHooks vh;
    const bool lane_mode = validation_hooks(&vh) && vh.admit_implemented;
    const GateVerdict gv = evaluate_gate(MapOptions(iopt), lane_mode ? FeatureStatus::GpuImplemented : FeatureStatus::GpuValidated);
    if (!gv.gpu_admitted) return "feature gate refused the case: " + gv.reason;
    *admission = lane_mode ? "gpu-implemented" : "gpu-validated";
  }
  return "";
}

std::string Server::op_load_m1pos(const JVal& r, std::string* o) {
  // No physics override keys (xoffs/yoffs/cdcap/tcoll): unknown keys are refused, the effective capsule
  // values are echoed in the reply (critic m1b-m1pos A2).
  std::string e = keys_ok(r, {"name", "capsule", "as_parent", "nautical", "executor", "mapping"});
  if (!e.empty()) return e;
  std::string name, cap_path, executor = cuda_ ? "queue" : "levels", mapping = "cta";
  bool as_parent = false, naut = true;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "capsule", &cap_path)).empty() ||
      !(e = get_bool(r, "as_parent", &as_parent, false)).empty() || !(e = get_bool(r, "nautical", &naut, false)).empty() ||
      !(e = get_str(r, "executor", &executor, false)).empty() || !(e = get_str(r, "mapping", &mapping, false)).empty())
    return e;
  if (!name_ok(name)) return "bad name";
  if (m1pos_.count(name)) return "m1pos case '" + name + "' exists";
  if (parents_.count(name)) return "name '" + name + "' collides with an existing parent";

  const auto t0 = Clock::now();
  std::vector<uint8_t> bytes;
  if (!(e = fs_.read_all(cap_path, opt_.max_file_bytes, &bytes)).empty()) return "capsule: " + e;
  auto ent = std::make_unique<M1PosEntry>();
  std::string err;
  if (!ent->cap.parse(bytes, &err)) return "capsule: " + err;
  if (!(e = admit_m1pos_capsule(ent->cap, &ent->admission)).empty()) return e;
  if (!load_m1pos_input(CapsuleSource(ent->cap), &ent->in, &err)) return err;
  if (!m1pos_admissible(ent->in, &err)) return err;
  M1PosBuildOptions bopt;
  if (!build_m1pos_tables(ent->in, bopt, &ent->tab, &err)) return err;

  const std::string be = cuda_ ? "cuda" : "cpu";
  ent->exec = make_m1pos_exec(be, ent->tab.mode, false, &err);
  if (!ent->exec) return err;
  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &ent->tab.t;
  spec.spcsig = ent->in.t.spcsig;
  spec.ac1 = false;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = m1pos_budget_bytes(
      1, 1, ent->in.t.mcgrd, ent->in.t.mdc, ent->in.t.msc, ent->tab.base.ncols_dev, ent->tab.ws_reals, ent->tab.t.max_width,
      !ent->tab.sbot.empty(), !ent->tab.coslat.empty(), ent->tab.base.iwind != 0, ent->tab.forcing.frozen_p_ok, ent->tab.base.itriad,
      ent->tab.base.triad.msc4d, static_cast<int32_t>(ent->tab.af11.size()));
  M1PosExecOptions eopt;
  eopt.canary = kM1CanaryNone;
  eopt.frozen_p = true;
  eopt.adddis_path = kM1AdddisPathAuto;
  eopt.nforcing = 1;
  if (!ent->exec->create_m1pos(spec, ent->tab, eopt, &err)) return err;

  const TInput& t = ent->in.t;
  const size_t n_ac2 = static_cast<size_t>(t.mcgrd) * static_cast<size_t>(t.nbins());
  const size_t n_compda = static_cast<size_t>(t.mcgrd) * static_cast<size_t>(t.mcmvar);
  ent->base_ac2.assign(t.ac2, t.ac2 + n_ac2);
  ent->base_compda.assign(t.compda, t.compda + n_compda);
  ent->work_ac2.resize(n_ac2);
  ent->work_compda.resize(n_compda);
  ent->work_cols.resize(static_cast<size_t>(ent->tab.base.ncols_dev) * static_cast<size_t>(t.mcgrd));

  // Populate NestInGrid metadata for nest-side boundary ingestion (RESPEC/CHGBAS/SINTRP/SWBCPT)
  float rho = 1025.f, dnorth = 90.f;
  int32_t jhsibc = 1;
  if (const Entry* er = ent->cap.find("RHO"); er && er->bytes == 4) std::memcpy(&rho, er->data, 4);
  if (const Entry* ed = ent->cap.find("DNORTH"); ed && ed->bytes == 4) std::memcpy(&dnorth, ed->data, 4);
  if (const Entry* ej = ent->cap.find("JHSIBC"); ej && ej->bytes == 4) std::memcpy(&jhsibc, ej->data, 4);
  NestInGrid& ng = ent->nest_grid;
  ng.mxc = t.mxc;
  ng.myc = t.myc;
  ng.mcgrd = t.mcgrd;
  ng.mdc = t.mdc;
  ng.msc = t.msc;
  ng.kspher = t.kspher;
  ng.fulcir = t.fulcir;
  ng.jhsibc = jhsibc;
  ng.pi = t.pi;
  ng.rho = rho;
  ng.grav = t.grav;
  ng.ddir = t.ddir;
  ng.frintf = t.frintf;
  ng.dnorth = dnorth;
  ng.xoffs = ent->in.have_xoffs ? ent->in.xoffs : 0.f;
  ng.yoffs = ent->in.have_yoffs ? ent->in.yoffs : 0.f;
  ng.pwtail1 = t.pwtail[0];
  ng.kgrpnt = t.kgrpnt;
  ng.xcgrid = t.xcgrid;
  ng.ycgrid = t.ycgrid;
  ng.spcsig = t.spcsig;
  ng.spcdir = t.spcdir;
  ent->is_parent = as_parent;

  DevTxn tx(this);
  if (as_parent) {
    Parent p;
    std::vector<float> dep2;
    if (!(e = parent_from_capsule_bytes(std::move(bytes), cap_path, &p.g, &dep2)).empty()) return e;
    p.g.xoffs = ng.xoffs;
    p.g.yoffs = ng.yoffs;
    p.g.bnaut = naut ? 1 : 0;
    p.g.vertxt = "41.51";
    p.nbin = int64_t(p.g.mdc) * p.g.msc;
    p.slots.resize(1);
    const size_t ab = n_ac2 * 4, db = dep2.size() * 4;
    if (cuda_) {
      if (!(e = tx.alloc(reinterpret_cast<void**>(&p.slots[0].d_ac2), ab)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&p.slots[0].d_dep2), db)).empty() ||
          !(e = dev_upload(p.slots[0].d_ac2, ent->base_ac2.data(), ab)).empty() ||
          !(e = dev_upload(p.slots[0].d_dep2, dep2.data(), db)).empty())
        return e;
    } else {
      p.slots[0].h_ac2 = ent->base_ac2;
      p.slots[0].h_dep2 = std::move(dep2);
    }
    p.slots[0].filled = false;  // empty until the first successful solve_m1pos uploads solved state
    p.m1pos_owner = ent.get();
    parents_.emplace(name, std::move(p));
  }
  const TExecReport rep = ent->exec->report();
  if (cuda_) tx.count_external(1, static_cast<int64_t>(rep.arena_bytes));
  *o = ",\"name\":" + json_quote(name) + ",\"mcgrd\":" + std::to_string(t.mcgrd) + ",\"mdc\":" + std::to_string(t.mdc) +
       ",\"msc\":" + std::to_string(t.msc) + ",\"arena_bytes\":" + std::to_string(rep.arena_bytes) +
       ",\"load_us\":" + num(us_since(t0)) + ",\"admission\":\"" + ent->admission + "\",\"as_parent\":" +
       (as_parent ? "true" : "false") + ",\"effective\":{\"xoffs\":" +
       (ent->in.have_xoffs ? num9(ent->in.xoffs) : std::string("null")) + ",\"yoffs\":" +
       (ent->in.have_yoffs ? num9(ent->in.yoffs) : std::string("null")) + ",\"cdcap\":" +
       (ent->in.have_cdcap ? num9(ent->in.cdcap) : std::string("null")) + ",\"tcoll\":" +
       (ent->in.have_tcoll ? std::to_string(ent->in.tcoll) : std::string("null")) + "}";
  m1pos_.emplace(name, std::move(ent));
  tx.commit();
  return "";
}

std::string Server::op_solve_m1pos(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "extract_plan", "apply_token", "closed", "job"});
  if (!e.empty()) return e;
  std::string name, extract_plan, apply_tok, job;
  bool closed = true;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "extract_plan", &extract_plan, false)).empty() ||
      !(e = get_str(r, "apply_token", &apply_tok, false)).empty() || !(e = get_bool(r, "closed", &closed, false)).empty() ||
      !(e = get_str(r, "job", &job, false)).empty())
    return e;
  auto it = m1pos_.find(name);
  if (it == m1pos_.end()) return "unknown m1pos case '" + name + "'";
  M1PosEntry& ent = *it->second;

  PlanEntry* pe = nullptr;
  if (!extract_plan.empty()) {
    auto pit = plans_.find(extract_plan);
    if (pit == plans_.end()) return "unknown plan '" + extract_plan + "'";
    if (pit->second.parent != name) return "plan '" + extract_plan + "' belongs to parent '" + pit->second.parent + "', not '" + name + "'";
    pe = &pit->second;
    // bind plan ↔ m1pos case by identity and size BEFORE any token consumption or device write
    if (!ent.is_parent) return "m1pos case '" + name + "' was not loaded as_parent";
    auto par = parents_.find(name);
    if (par == parents_.end() || par->second.m1pos_owner != static_cast<const void*>(&ent))
      return "parent '" + name + "' is not owned by m1pos case '" + name + "'";
    const Parent& pp = par->second;
    const TInput& ti = ent.in.t;
    if (pp.slots.empty() || pp.g.mcgrd != ti.mcgrd || pp.g.mdc != ti.mdc || pp.g.msc != ti.msc ||
        pp.nbin != int64_t(ti.mdc) * ti.msc ||
        static_cast<size_t>(pp.g.mcgrd) * static_cast<size_t>(pp.nbin) != ent.base_ac2.size())
      return "parent '" + name + "' slot geometry does not match m1pos case '" + name + "'";
  }

  Boundary* bhit = nullptr;
  PlanEntry* bplan = nullptr;
  if (!apply_tok.empty()) {
    if (apply_tok.size() != 16 || apply_tok.find_first_not_of("0123456789abcdef") != std::string::npos)
      return "apply_token must be 16 lowercase hex digits";
    const uint64_t tok = std::strtoull(apply_tok.c_str(), nullptr, 16);
    for (auto& kv : plans_)
      if (tok != 0 && kv.second.out.token == tok) {
        bhit = &kv.second.out;
        bplan = &kv.second;
      }
    for (auto& kv : ingests_)
      if (tok != 0 && kv.second.out.token == tok) bhit = &kv.second.out;
    if (!bhit) {
      ++stale_tokens_;
      return "stale or unknown apply_token";
    }
  }

  // The published parent slot stays intact through every validation and through a refused or failed solve
  // (critic m1b-m1pos Pass 2 A2): it is emptied only when its storage is overwritten (pe branch below) or when
  // a SUCCESSFUL solve that does not upload makes it stale (after the solve).
  // Prepare fresh initial AC2 & COMPDA (optionally injecting in-memory NestBnd before solve — ZERO disk I/O!)
  ent.work_ac2 = ent.base_ac2;
  ent.work_compda = ent.base_compda;
  double t_nest_in = 0.0;
  int32_t bnd_written = 0;
  if (bhit) {
    const auto tn0 = Clock::now();
    if (!(e = boundary_host(bhit, bplan)).empty()) return e;
    const int32_t* bgp = ent.in.t.have_bgridp ? ent.in.t.bgridp : nullptr;
    const int32_t nbgp = ent.in.t.have_bgridp ? ent.in.t.nbgrpt : 0;
    if (!(e = apply_nest_bnd(ent.nest_grid, bhit->host, closed, bgp, nbgp, ent.work_ac2.data(), ent.work_compda.data(), &bnd_written)).empty())
      return e;
    bhit->token = 0;
    ++tokens_consumed_;
    t_nest_in = us_since(tn0);
  }

  const auto ts0 = Clock::now();
  M1PosSolveConfig cfg;
  M1PosSolver solver(ent.in, ent.tab, ent.exec.get(), cfg, 1);
  solver.pack_m1cols(ent.work_compda.data(), ent.work_cols.data());
  std::string err;
  if (!ent.exec->upload_state(0, ent.work_ac2.data(), nullptr, &err) ||
      !ent.exec->upload_m1cols(0, ent.work_cols.data(), &err) ||
      !ent.exec->reset_counters(&err) ||
      !solver.begin(&err) || !solver.run(&err) ||
      !ent.exec->download_state(0, ent.work_ac2.data(), nullptr, nullptr, &err) ||
      !ent.exec->download_m1cols(0, ent.work_cols.data(), &err))
    return err;
  // review m6-fullphys-speed B1 (lane m2-post29-debt): a failed materialize (e.g. the DELHS/DELTM D2H) leaves work_compda
  // at the pre-solve input; fail the request before any slot, token or CRC is published from it.
  if (!solver.materialize(0, ent.work_cols.data(), solver.iters_begun(0), solver.iters_done(0), ent.work_compda.data(), &err))
    return "m1pos materialize failed (no state published): " + (err.empty() ? std::string("unknown error") : err);
  const double t_solve = us_since(ts0);
  if (ent.is_parent && !pe) {  // a successful solve without upload: the published slot no longer is this case's latest state
    auto par = parents_.find(name);
    if (par != parents_.end() && par->second.m1pos_owner == static_cast<const void*>(&ent) && !par->second.slots.empty())
      par->second.slots[0].filled = false;
  }

  const auto& lg = solver.log(0);
  const float last_acc = lg.empty() ? 0.f : lg.back().accur;
  const size_t np = static_cast<size_t>(ent.in.t.mcgrd);
  const float* hs_col = ent.work_compda.data() + static_cast<size_t>(ent.in.t.jhs - 1) * np;
  const uint32_t hs_crc = crc32_update(0, hs_col, np * sizeof(float));
  const uint32_t ac2_crc = crc32_update(0, ent.work_ac2.data(), ent.work_ac2.size() * sizeof(float));

  double t_ext = 0.0;
  std::string tok_hex;
  if (pe) {
    const auto te0 = Clock::now();
    Parent& p = parents_.at(name);
    Slot& s = p.slots[0];
    pe->out.token = 0;
    pe->out.host_values = false;
    s.filled = false;  // its storage is overwritten now: filled again only once the new solved state is in it
    if (cuda_) {
      if (!(e = dev_upload(s.d_ac2, ent.work_ac2.data(), ent.work_ac2.size() * sizeof(float))).empty()) return e;
      s.filled = true;
      if (!(e = pe->cx->run(s.d_ac2, s.d_dep2)).empty() || !(e = pe->cx->sync()).empty() ||
          !(e = pe->cx->fetch_head(&pe->raw.status, &pe->raw.facout, &pe->raw.nonfinite)).empty() ||
          !(e = finalize_head(pe->plan, pe->raw.status, pe->raw.facout, pe->raw.nonfinite, &pe->out.host)).empty() ||
          !(e = dev_upload(pe->out.d_rfac, pe->out.host.rfac.data(), pe->out.host.rfac.size() * 4)).empty())
        return e;
    } else {
      s.h_ac2 = ent.work_ac2;
      s.filled = true;
      extract_cpu(pe->plan, s.h_ac2.data(), s.h_dep2.data(), &pe->raw);
      if (!(e = finalize(pe->plan, pe->raw, &pe->out.host)).empty()) return e;
      pe->out.host_values = true;
    }
    pe->out.token = new_token();
    pe->out.origin = "m1pos_extract:" + extract_plan + (job.empty() ? "" : ":" + job);
    ++pe->jobs;
    tok_hex = hex64(pe->out.token);
    t_ext = us_since(te0);
  }

  *o = ",\"name\":" + json_quote(name) + ",\"iterations\":" + std::to_string(lg.size()) + ",\"accur\":" + num(last_acc) +
       ",\"hs_crc32\":\"" + hex32(hs_crc) + "\",\"ac2_crc32\":\"" + hex32(ac2_crc) + "\",\"solve_us\":" + num(t_solve) +
       ",\"nest_in_us\":" + num(t_nest_in) + ",\"bnd_written\":" + std::to_string(bnd_written) +
       ",\"admission\":\"" + ent.admission + "\"";
  if (!tok_hex.empty()) *o += ",\"token\":\"" + tok_hex + "\",\"extract_us\":" + num(t_ext);
  return "";
}

// ---- lane m2-p4-operational: operational P4 (batched multi-forcing parent → nest, ROI MAT-5 outputs) ----------------

namespace {

std::string get_str_list(const JVal& r, const char* k, std::vector<std::string>* v, bool required) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kArr) return std::string("'") + k + "' must be an array of strings";
  if (x->a.empty() || x->a.size() > static_cast<size_t>(kP4MaxBatch))
    return std::string("'") + k + "' must hold 1.." + std::to_string(kP4MaxBatch) + " strings";
  v->clear();
  for (const JVal& s : x->a) {
    if (s.t != JVal::kStr || s.s.empty() || s.s.size() > 4096) return std::string("'") + k + "' entries must be non-empty strings";
    v->push_back(s.s);
  }
  return "";
}

// NestInGrid of a nest case (RESPEC/CHGBAS/SINTRP/SWBCPT inputs), exactly the fields op_load_m1pos fills
void fill_nest_grid(const M1PosInput& in, const Capsule& cap, NestInGrid* ng) {
  const TInput& t = in.t;
  float rho = 1025.f, dnorth = 90.f;
  int32_t jhsibc = 1;
  if (const Entry* er = cap.find("RHO"); er && er->bytes == 4) std::memcpy(&rho, er->data, 4);
  if (const Entry* ed = cap.find("DNORTH"); ed && ed->bytes == 4) std::memcpy(&dnorth, ed->data, 4);
  if (const Entry* ej = cap.find("JHSIBC"); ej && ej->bytes == 4) std::memcpy(&jhsibc, ej->data, 4);
  ng->mxc = t.mxc;
  ng->myc = t.myc;
  ng->mcgrd = t.mcgrd;
  ng->mdc = t.mdc;
  ng->msc = t.msc;
  ng->kspher = t.kspher;
  ng->fulcir = t.fulcir;
  ng->jhsibc = jhsibc;
  ng->pi = t.pi;
  ng->rho = rho;
  ng->grav = t.grav;
  ng->ddir = t.ddir;
  ng->frintf = t.frintf;
  ng->dnorth = dnorth;
  ng->xoffs = in.have_xoffs ? in.xoffs : 0.f;
  ng->yoffs = in.have_yoffs ? in.yoffs : 0.f;
  ng->pwtail1 = t.pwtail[0];
  ng->kgrpnt = t.kgrpnt;
  ng->xcgrid = t.xcgrid;
  ng->ycgrid = t.ycgrid;
  ng->spcsig = t.spcsig;
  ng->spcdir = t.spcdir;
}

uint32_t bnd_crc(const NestBnd& b) {
  uint32_t c = crc32_update(0, b.status.data(), b.status.size() * sizeof(int32_t));
  c = crc32_update(c, b.rfac.data(), b.rfac.size() * sizeof(float));
  return crc32_update(c, b.values.data(), b.values.size() * sizeof(float));
}

// COMPDA columns a P4 solve reads or writes (1-based, > 1): a forcing column that may differ between the capsules of
// a batch must alias none of them (lane m2-p4-operational, critic Phase-1 A1)
std::set<int32_t> p4_solve_cols(const M1PosInput& in) {
  const TInput& t = in.t;
  std::set<int32_t> s;
  for (int32_t j : {t.jdp1, t.jdp2, t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph, t.jdhs, t.jdtm, in.jaice2})
    if (j > 1) s.insert(j);
  for (int32_t i = 0; i < kM1NumTargets; ++i)
    if (in.jtgt[i] > 1) s.insert(in.jtgt[i]);
  if (in.have_jfrc2 && in.jfrc2 > 1) s.insert(in.jfrc2);
  if (in.have_jfrc3 && in.jfrc3 > 1) s.insert(in.jfrc3);
  for (int32_t j : t.zero_cols)
    if (j > 1) s.insert(j);
  return s;
}

}  // namespace

std::string Server::p4_side_bind(const P4Side& sd, bool nest, const std::vector<std::string>& paths, std::vector<P4Case>* out) {
  const TInput& t0 = sd.in0.t;
  const size_t n_ac2 = static_cast<size_t>(t0.mcgrd) * static_cast<size_t>(t0.nbins());
  const size_t n_compda = static_cast<size_t>(t0.mcgrd) * static_cast<size_t>(t0.mcmvar);
  CapsuleDiffPolicy pol;
  pol.free_entries = {"AC2", "U10", "WDIC"};
  pol.free_compda_cols = sd.free_cols;
  std::shared_ptr<const std::vector<float>> base_ac2, base_compda;  // shared copies of case-0-equal initial state
  std::vector<P4Case> v;
  v.reserve(paths.size());
  std::string e, err;
  for (size_t i = 0; i < paths.size(); ++i) {
    const std::string what = std::string(nest ? "nest" : "parent") + " capsule " + std::to_string(i) + ": ";
    std::vector<uint8_t> bytes;
    if (!(e = fs_.read_all(paths[i], opt_.max_file_bytes, &bytes)).empty()) return what + e;
    Capsule cap;
    if (!cap.parse(std::move(bytes), &err)) return what + err;
    std::string adm;
    if (!(e = admit_m1pos_capsule(cap, &adm)).empty()) return what + e;
    if (adm != sd.admission) return what + "admitted at " + adm + ", the batch at " + sd.admission;
    if (!(e = capsule_batch_diff(*sd.cap0, cap, pol)).empty()) return what + "not a distinct forcing of case 0: " + e;
    M1PosInput in;
    if (!load_m1pos_input(CapsuleSource(cap), &in, &err)) return what + err;
    if (!m1pos_admissible(in, &err)) return what + err;
    const TInput& t = in.t;
    if (t.mcgrd != t0.mcgrd || t.nbins() != t0.nbins() || t.mcmvar != t0.mcmvar || in.varwi != sd.in0.varwi ||
        in.jwx2 != sd.in0.jwx2 || in.jwy2 != sd.in0.jwy2 || t.iwind != t0.iwind)
      return what + "geometry or wind layout differs from case 0";
    {
      int32_t jx3 = 0, jy3 = 0, jhs = 0;
      if (sd.jwx3 > 1 || sd.jwy3 > 1) {
        if (!cap.get_i32("JWX3", &jx3) || !cap.get_i32("JWY3", &jy3) || jx3 != sd.jwx3 || jy3 != sd.jwy3)
          return what + "JWX3/JWY3 differ from case 0";
        // SWRBC swanmain.ftn:5229-5230: the copy must hold in every capsule (the columns are free in the diff)
        if (jx3 > 1 && std::memcmp(t.col(jx3), t.col(in.jwx2), static_cast<size_t>(t.mcgrd) * sizeof(float)) != 0)
          return what + "COMPDA(:,JWX3) != COMPDA(:,JWX2)";
        if (jy3 > 1 && std::memcmp(t.col(jy3), t.col(in.jwy2), static_cast<size_t>(t.mcgrd) * sizeof(float)) != 0)
          return what + "COMPDA(:,JWY3) != COMPDA(:,JWY2)";
      }
      if (nest && (!cap.get_i32("JHSIBC", &jhs) || jhs != sd.jhsibc)) return what + "JHSIBC differs from case 0";
    }
    P4Case pc;
    pc.capsule = paths[i];
    pc.capsule_id = cap.id();
    auto f = std::make_shared<M1PosForcing>();
    const bool varwi = t.iwind != 0 && in.varwi != 0;
    const float* wx = varwi ? t.col(in.jwx2) : nullptr;
    const float* wy = varwi ? t.col(in.jwy2) : nullptr;
    if (!build_m1pos_forcing(in, sd.tab.t, wx, wy, in.u10, in.wdic, in.varwi != 0, f.get(), &err)) return what + err;
    pc.forcing = std::move(f);
    if (std::memcmp(t.ac2, t0.ac2, n_ac2 * sizeof(float)) == 0) {
      if (!base_ac2) base_ac2 = std::make_shared<const std::vector<float>>(t0.ac2, t0.ac2 + n_ac2);
      pc.ac2 = base_ac2;
    } else {
      pc.ac2 = std::make_shared<const std::vector<float>>(t.ac2, t.ac2 + n_ac2);
    }
    if (std::memcmp(t.compda, t0.compda, n_compda * sizeof(float)) == 0) {
      if (!base_compda) base_compda = std::make_shared<const std::vector<float>>(t0.compda, t0.compda + n_compda);
      pc.compda = base_compda;
    } else {
      pc.compda = std::make_shared<const std::vector<float>>(t.compda, t.compda + n_compda);
    }
    v.push_back(std::move(pc));
  }
  *out = std::move(v);
  return "";
}

std::string Server::p4_side_roi(P4Side* sd, const JVal* spec, DevTxn* tx) {
  (void)tx;
  const TInput& t = sd->in0.t;
  std::string e;
  sd->roi = RoiRect{0, 0, t.mxc, t.myc};
  std::vector<std::string> kws = {"DEP", "HS", "TM01", "RTP", "TPS", "DIR", "PDIR", "DSPR"};
  if (spec) {
    if (spec->t != JVal::kObj) return "roi must be an object";
    if (!(e = keys_ok(*spec, {"ix0", "iy0", "nx", "ny", "qty"})).empty()) return "roi: " + e;
    int64_t ix0 = 0, iy0 = 0, nx = t.mxc, ny = t.myc;
    if (!(e = get_int(*spec, "ix0", &ix0, 0, 1000000, false)).empty() || !(e = get_int(*spec, "iy0", &iy0, 0, 1000000, false)).empty() ||
        !(e = get_int(*spec, "nx", &nx, 1, 1000000, false)).empty() || !(e = get_int(*spec, "ny", &ny, 1, 1000000, false)).empty() ||
        !(e = get_str_list(*spec, "qty", &kws, false)).empty())
      return "roi: " + e;
    sd->roi = RoiRect{static_cast<int32_t>(ix0), static_cast<int32_t>(iy0), static_cast<int32_t>(nx), static_cast<int32_t>(ny)};
  }
  if (!(e = roi_rect_check(sd->roi, t.mxc, t.myc)).empty()) return "roi: " + e;
  sd->qty.clear();
  std::set<int32_t> seen;
  for (const std::string& k : kws) {
    int32_t q = -1;
    if (!roi_qty_from_keyword(k, &q)) return "roi: unknown quantity '" + k + "'";
    if (!seen.insert(q).second) return "roi: duplicate quantity '" + k + "'";
    if (q == SWG_ROI_QB && t.jqb <= 1) return "roi: QB requested but the deck has no COMPDA(JQB)";
    if ((q == SWG_ROI_UBOT || q == SWG_ROI_URMS) && t.jubot <= 1) return "roi: " + k + " requested but the deck has no COMPDA(JUBOT)";
    sd->qty.push_back(q);
  }
  if (t.pwtail.empty()) return "roi: capsule without PWTAIL";
  float alpc = 0.f;
  if (!sd->cap0->get_f32("RHO", &sd->rho)) return "roi: capsule without RHO";
  if (!sd->cap0->get_f32("DNORTH", &sd->dnorth)) return "roi: capsule without DNORTH";
  if (!sd->cap0->get_f32("ALPC", &alpc)) return "roi: capsule without ALPC";
  if (!sd->cap0->get_i32("JDSXS", &sd->jdsxs)) sd->jdsxs = 0;
  int32_t cap_bnaut = -1;
  bool bl = false;
  if (!sd->cap0->get_i32("BNAUT", &cap_bnaut)) cap_bnaut = sd->cap0->get_logical("BNAUT", &bl) ? (bl ? 1 : 0) : -1;
  if (cap_bnaut != -1 && cap_bnaut != sd->bnaut) return "roi: BNAUT of the request differs from the capsule's";
  int32_t inrhog = 0;
  if (!sd->cap0->get_i32("INRHOG", &inrhog)) inrhog = 0;
  std::vector<int32_t> nodes;
  roi_rect_nodes(sd->roi, t.mxc, &nodes);
  SwgRoiGrid g{SWG_ROI_ABI_VERSION, t.mxc, t.myc, t.mcgrd, t.mdc, t.msc, t.kgrpnt, t.spcsig, t.spcdir};
  SwgRoiSwanParams p;
  swg_roi_default_params(&p);
  p.ddir = t.ddir;
  p.frintf = t.frintf;
  p.frinth = sd->in0.frinth;  // the capsule's own FRINTH (SWAN SSFILL), as load_m1pos_input read it
  p.pwtail1 = t.pwtail[0];
  p.pi = t.pi;
  p.dnorth = sd->dnorth;
  p.alcq = alpc;  // the extractor refuses a rotated grid
  p.depmin = t.depmin;
  p.rho = sd->rho;
  p.grav = t.grav;
  p.bnaut = sd->bnaut;
  p.inrhog = inrhog;
  p.optg = t.optg;
  p.oned = t.oned;
  p.kreptx = t.kreptx;
  p.icur = t.icur;
  p.iqcm = t.iqcm;
  p.outpar_window = 0;
  SwgRoiSelection sel{SWG_ROI_ABI_VERSION, 1, static_cast<int32_t>(nodes.size()), nodes.data(), static_cast<int32_t>(sd->qty.size()),
                      sd->qty.data(), 0, nullptr, SWG_ROI_LAYOUT_DIR_FAST, 0, 0};
  SwgRoiPlan* plan = nullptr;
  const int32_t st = swg_roi_plan_create(cuda_ ? SWG_ROI_BACKEND_CUDA : SWG_ROI_BACKEND_CPU, &g, &p, &sel, &plan);
  if (st != SWG_ROI_OK || !plan) return std::string("roi plan: ") + swg_roi_last_error(nullptr);
  sd->roi_plan.reset(plan);
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) sd->ovexcv[q] = p.ovexcv[q];
  return "";
}

std::string Server::p4_side_load(P4Side* sd, bool nest, const std::vector<std::string>& paths, int32_t tile,
                                 const std::string& executor, const std::string& mapping, DevTxn* tx) {
  std::string e, err;
  const std::string side = nest ? "nest: " : "parent: ";
  std::vector<uint8_t> bytes;
  if (!(e = fs_.read_all(paths[0], opt_.max_file_bytes, &bytes)).empty()) return side + "capsule: " + e;
  sd->cap0 = std::make_unique<Capsule>();
  if (!sd->cap0->parse(std::move(bytes), &err)) return side + "capsule: " + err;
  if (!(e = admit_m1pos_capsule(*sd->cap0, &sd->admission)).empty()) return side + e;
  if (!load_m1pos_input(CapsuleSource(*sd->cap0), &sd->in0, &err)) return side + err;
  if (!m1pos_admissible(sd->in0, &err)) return side + err;
  M1PosBuildOptions bopt;
  if (!build_m1pos_tables(sd->in0, bopt, &sd->tab, &err)) return side + err;
  const TInput& t = sd->in0.t;
  sd->free_cols.clear();
  sd->jwx3 = sd->jwy3 = sd->jhsibc = 0;
  const std::set<int32_t> solve = p4_solve_cols(sd->in0);
  auto free_col = [&](const char* nm, int32_t j) -> std::string {
    // COMPDA column 1 is SWAN's dummy alias of every unrequested column (FINDINGS S6): never a forcing column
    if (j < 2 || j > t.mcmvar) return side + nm + " = " + std::to_string(j) + " outside 2..MCMVAR";
    if (solve.count(j)) return side + nm + " = " + std::to_string(j) + " aliases a solve column";
    for (int32_t c : sd->free_cols)
      if (c == j) return side + nm + " = " + std::to_string(j) + " aliases another forcing column";
    sd->free_cols.push_back(j);
    return "";
  };
  if (t.iwind != 0 && sd->in0.varwi != 0) {
    sd->free_cols.push_back(sd->in0.jwx2);
    sd->free_cols.push_back(sd->in0.jwy2);
    // SWRBC (swanmain.ftn:5229-5230): IF (JWX3.GT.1) COMPDA(:,JWX3) = COMPDA(:,JWX2), same for JWY3 (cols 18/19,
    // swanmain.ftn:1777-1778; exported by swghost.f90:889,891). They follow the wind: free, and p4_side_bind checks
    // in every capsule that they equal JWX2/JWY2 bit for bit.
    if (!sd->cap0->get_i32("JWX3", &sd->jwx3) || !sd->cap0->get_i32("JWY3", &sd->jwy3)) return side + "capsule without JWX3/JWY3";
    if (sd->jwx3 > 1 && !(e = free_col("JWX3", sd->jwx3)).empty()) return e;
    if (sd->jwy3 > 1 && !(e = free_col("JWY3", sd->jwy3)).empty()) return e;
  }
  if (nest) {
    if (!sd->cap0->get_i32("JHSIBC", &sd->jhsibc)) return side + "nest capsule without JHSIBC";
    if (!(e = free_col("JHSIBC", sd->jhsibc)).empty()) return e;
  }
  sd->tile = tile;
  sd->exec = make_m1pos_exec(cuda_ ? "cuda" : "cpu", sd->tab.mode, false, &err);
  if (!sd->exec) return side + err;
  TExecSpec spec;
  spec.ncase = tile;
  spec.tab = &sd->tab.t;
  spec.spcsig = t.spcsig;
  spec.ac1 = false;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = m1pos_budget_bytes(tile, tile, t.mcgrd, t.mdc, t.msc, sd->tab.base.ncols_dev, sd->tab.ws_reals, sd->tab.t.max_width,
                                         !sd->tab.sbot.empty(), !sd->tab.coslat.empty(), sd->tab.base.iwind != 0,
                                         sd->tab.forcing.frozen_p_ok, sd->tab.base.itriad, sd->tab.base.triad.msc4d,
                                         static_cast<int32_t>(sd->tab.af11.size()));
  // (m1pos_budget_bytes already holds the stored DCTA QTL2 allowance under kM1Qtl2StoredSoftCapBytes, m1pos_case.cpp)
  M1PosExecOptions eopt;
  eopt.canary = kM1CanaryNone;
  eopt.frozen_p = true;
  eopt.adddis_path = kM1AdddisPathAuto;
  eopt.nforcing = tile;
  if (!sd->exec->create_m1pos(spec, sd->tab, eopt, &err)) return side + err;
  if (!(e = p4_side_bind(*sd, nest, paths, &sd->cases)).empty()) return e;
  const size_t np = static_cast<size_t>(t.mcgrd);
  const size_t n_ac2 = np * static_cast<size_t>(t.nbins());
  const size_t n_compda = np * static_cast<size_t>(t.mcmvar);
  sd->work_ac2.resize(n_ac2);
  if (cuda_) {  // D2H of the solved AC2 and H2D of the staging copy go through this buffer: page-lock it once
    if (!(e = host_pin(sd->work_ac2.data(), n_ac2 * sizeof(float))).empty()) return side + e;
    sd->work_ac2_pin.p = sd->work_ac2.data();
  }
  sd->work_cols.resize(static_cast<size_t>(sd->tab.base.ncols_dev) * np);
  sd->h_cols.assign(4 * np, 0.f);
  sd->slot_compda.assign(static_cast<size_t>(tile), std::vector<float>(n_compda));
  if (cuda_) {
    if (!(e = tx->alloc(reinterpret_cast<void**>(&sd->d_ac2), n_ac2 * sizeof(float))).empty() ||
        !(e = tx->alloc(reinterpret_cast<void**>(&sd->d_cols), 4 * np * sizeof(float))).empty())
      return side + e;
    tx->count_external(1, static_cast<int64_t>(sd->exec->report().arena_bytes));
  }
  return "";
}

std::string Server::op_load_p4(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "parents", "nests", "ngrid", "closed", "parent_tile", "nest_tile", "executor", "mapping",
                              "parent_roi", "nest_roi", "nautical"});
  if (!e.empty()) return e;
  std::string name, executor = cuda_ ? "queue" : "levels", mapping = "cta";
  std::vector<std::string> parents, nests;
  bool closed = true, naut = true;
  int64_t ptile = 0, ntile = 0;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str_list(r, "parents", &parents, true)).empty() ||
      !(e = get_str_list(r, "nests", &nests, true)).empty() || !(e = get_bool(r, "closed", &closed, false)).empty() ||
      !(e = get_bool(r, "nautical", &naut, false)).empty() || !(e = get_str(r, "executor", &executor, false)).empty() ||
      !(e = get_str(r, "mapping", &mapping, false)).empty() ||
      !(e = get_int(r, "parent_tile", &ptile, 1, kP4MaxBatch, false)).empty() ||
      !(e = get_int(r, "nest_tile", &ntile, 1, kP4MaxBatch, false)).empty())
    return e;
  if (!name_ok(name)) return "bad name";
  if (p4_.count(name)) return "p4 batch '" + name + "' exists";
  if (cuda_) {
    // run_p4 downloads every solved AC2 through the executor's download_state, which stages into a fresh host vector
    // of 214-346 MB per call (src/point). glibc serves such blocks with mmap/munmap: every call then pays first-touch
    // page faults on the whole block. Keep large blocks on the heap and never trim it, so the staging vector reuses
    // resident pages (process-wide allocator policy of this long-running server; no effect on any value).
    static const bool heap_policy = (mallopt(M_MMAP_MAX, 0) == 1) & (mallopt(M_TRIM_THRESHOLD, -1) == 1);
    (void)heap_policy;
  }
  if (parents.size() != nests.size()) return "'parents' and 'nests' must have the same length";
  const int64_t B = static_cast<int64_t>(parents.size());
  if (ptile == 0) ptile = B;
  if (ntile == 0) ntile = B;
  if (!(e = check_tile(B, ptile)).empty() || !(e = check_tile(B, ntile)).empty()) return e;
  const JVal* ng = r.get("ngrid");
  if (!ng || ng->t != JVal::kObj) return "missing 'ngrid' object";
  if (!(e = keys_ok(*ng, {"xpn", "ypn", "alpn", "xlenn", "ylenn", "mxn", "myn"})).empty()) return "ngrid: " + e;
  NestGridSpec ns;
  double a = 0, xl = 0, yl = 0;
  int64_t mx = 0, my = 0;
  if (!(e = get_num(*ng, "xpn", &ns.xpn)).empty() || !(e = get_num(*ng, "ypn", &ns.ypn)).empty() ||
      !(e = get_num(*ng, "alpn", &a)).empty() || !(e = get_num(*ng, "xlenn", &xl)).empty() ||
      !(e = get_num(*ng, "ylenn", &yl)).empty() || !(e = get_int(*ng, "mxn", &mx, 1, 1000000)).empty() ||
      !(e = get_int(*ng, "myn", &my, 1, 1000000)).empty())
    return "ngrid: " + e;
  ns.alpn = static_cast<float>(a);
  ns.xlenn = static_cast<float>(xl);
  ns.ylenn = static_cast<float>(yl);
  ns.mxn = static_cast<int32_t>(mx);
  ns.myn = static_cast<int32_t>(my);

  const auto t0 = Clock::now();
  auto pe = std::make_unique<P4Entry>();
  pe->batch = static_cast<int32_t>(B);
  pe->closed = closed;
  pe->parent.bnaut = naut ? 1 : 0;
  pe->nest.bnaut = naut ? 1 : 0;
  DevTxn tx(this);  // executors / extractor / ROI plans free their own memory when pe dies (failure)
  if (!(e = p4_side_load(&pe->parent, false, parents, static_cast<int32_t>(ptile), executor, mapping, &tx)).empty()) return e;
  if (!(e = p4_side_load(&pe->nest, true, nests, static_cast<int32_t>(ntile), executor, mapping, &tx)).empty()) return e;
  if (!(e = p4_side_roi(&pe->parent, r.get("parent_roi"), &tx)).empty()) return "parent " + e;
  if (!(e = p4_side_roi(&pe->nest, r.get("nest_roi"), &tx)).empty()) return "nest " + e;
  {  // NESTOUT plan from the parent's capsule (the same ParentGrid op_load_m1pos as_parent builds)
    ParentGrid g;
    std::vector<float> dep2;
    std::vector<uint8_t> cb(pe->parent.cap0->file());
    if (!(e = parent_from_capsule_bytes(std::move(cb), parents[0], &g, &dep2)).empty()) return "parent: " + e;
    const M1PosInput& pin = pe->parent.in0;
    g.xoffs = pin.have_xoffs ? pin.xoffs : 0.f;
    g.yoffs = pin.have_yoffs ? pin.yoffs : 0.f;
    g.bnaut = naut ? 1 : 0;
    g.vertxt = "41.51";
    if (g.mcgrd != pin.t.mcgrd || g.mdc != pin.t.mdc || g.msc != pin.t.msc) return "parent grid does not match its M1-POS input";
    if (!(e = build_plan(g, ns, &pe->plan)).empty()) return e;
  }
  const int64_t nbin = int64_t(pe->plan.mdc) * pe->plan.msc;
  pe->raw.resize(pe->plan.mip, nbin, true);
  if (cuda_) {
    pe->cx = std::make_unique<CudaExtractor>();
    if (!(e = pe->cx->prepare(pe->plan)).empty()) return e;
    tx.count_external(6, pe->cx->bytes_device());
  }
  fill_nest_grid(pe->nest.in0, *pe->nest.cap0, &pe->ng);
  if (pe->plan.mdc != pe->ng.mdc || pe->plan.msc != pe->ng.msc)
    return "the parent's NESTOUT spectra (" + std::to_string(pe->plan.mdc) + " x " + std::to_string(pe->plan.msc) +
           ") do not match the nest grid (" + std::to_string(pe->ng.mdc) + " x " + std::to_string(pe->ng.msc) + ")";
  auto shared = [](const std::vector<P4Case>& cs) {
    std::set<const void*> sa, sc;
    for (const P4Case& x : cs) {
      sa.insert(x.ac2.get());
      sc.insert(x.compda.get());
    }
    return std::to_string(sa.size()) + ",\"distinct_compda\":" + std::to_string(sc.size());
  };
  const TExecReport rp = pe->parent.exec->report(), rn = pe->nest.exec->report();
  *o = ",\"name\":" + json_quote(name) + ",\"batch\":" + std::to_string(B) + ",\"parent_tile\":" + std::to_string(ptile) +
       ",\"nest_tile\":" + std::to_string(ntile) + ",\"mip\":" + std::to_string(pe->plan.mip) + ",\"parent\":{\"mcgrd\":" +
       std::to_string(pe->parent.in0.t.mcgrd) + ",\"arena_bytes\":" + std::to_string(rp.arena_bytes) + ",\"admission\":\"" +
       pe->parent.admission + "\",\"distinct_ac2\":" + shared(pe->parent.cases) + ",\"roi_nodes\":" +
       std::to_string(int64_t(pe->parent.roi.nx) * pe->parent.roi.ny) + "},\"nest\":{\"mcgrd\":" + std::to_string(pe->nest.in0.t.mcgrd) +
       ",\"arena_bytes\":" + std::to_string(rn.arena_bytes) + ",\"admission\":\"" + pe->nest.admission + "\",\"distinct_ac2\":" +
       shared(pe->nest.cases) + ",\"roi_nodes\":" + std::to_string(int64_t(pe->nest.roi.nx) * pe->nest.roi.ny) +
       "},\"load_us\":" + num(us_since(t0));
  p4_.emplace(name, std::move(pe));
  tx.commit();
  return "";
}

// One side of a run: tiles of `tile` resident cases; per case download → materialize → (parent) NESTOUT extraction →
// ROI → MAT-5 bytes. Nest side: per case in-memory BOUNDNEST1 apply before the upload.
std::string Server::p4_solve_side(P4Entry* pe, bool nest, const std::vector<NestBnd>* bnd, std::vector<NestBnd>* bnd_out,
                                  std::vector<std::vector<uint8_t>>* mats, bool digest, std::string* rep, double* t_solve,
                                  double* t_post, double t_detail[6]) {
  // t_detail [us]: 0 download AC2+cols, 1 materialize, 2 staging upload, 3 NESTOUT extract+finalize, 4 ROI, 5 MAT+digests
  P4Side& sd = nest ? pe->nest : pe->parent;
  const TInput& t = sd.in0.t;
  const int32_t B = pe->batch, T = sd.tile;
  const size_t np = static_cast<size_t>(t.mcgrd), nb = static_cast<size_t>(t.nbins());
  const size_t n_ac2 = np * nb;
  const std::string side = nest ? "nest" : "parent";
  const int32_t* bgp = (nest && t.have_bgridp) ? t.bgridp : nullptr;
  const int32_t nbgp = (nest && t.have_bgridp) ? t.nbgrpt : 0;
  std::string e, err;
  std::vector<float> values(static_cast<size_t>(sd.roi.nx) * static_cast<size_t>(sd.roi.ny) * sd.qty.size());
  std::vector<int32_t> written(static_cast<size_t>(T), 0);
  M1PosSolveConfig cfg;
  *rep += "\"" + side + "\":[";
  for (int32_t s0 = 0; s0 < B; s0 += T) {
    const auto ts = Clock::now();
    M1PosSolver solver(sd.in0, sd.tab, sd.exec.get(), cfg, T);
    for (int32_t j = 0; j < T; ++j) {
      const P4Case& pc = sd.cases[static_cast<size_t>(s0 + j)];
      std::vector<float>& cd = sd.slot_compda[static_cast<size_t>(j)];
      cd = *pc.compda;
      const float* a2 = pc.ac2->data();
      if (nest) {
        sd.work_ac2 = *pc.ac2;
        if (!(e = apply_nest_bnd(pe->ng, (*bnd)[static_cast<size_t>(s0 + j)], pe->closed, bgp, nbgp, sd.work_ac2.data(), cd.data(),
                                 &written[static_cast<size_t>(j)]))
                 .empty())
          return side + " case " + std::to_string(s0 + j) + ": " + e;
        a2 = sd.work_ac2.data();
      }
      solver.pack_m1cols(cd.data(), sd.work_cols.data());
      if (!sd.exec->upload_state(j, a2, nullptr, &err) || !sd.exec->upload_m1cols(j, sd.work_cols.data(), &err) ||
          !sd.exec->upload_forcing(j, *pc.forcing, &err))
        return side + " case " + std::to_string(s0 + j) + ": " + err;
    }
    if (!sd.exec->reset_counters(&err) || !solver.begin(&err) || !solver.run(&err)) return side + " solve: " + err;
    *t_solve += us_since(ts);
    const auto tp = Clock::now();
    for (int32_t j = 0; j < T; ++j) {
      const int32_t c = s0 + j;
      const std::string what = side + " case " + std::to_string(c) + ": ";
      if (solver.case_failed(j)) return what + "non-finite state (fail closed)";
      std::vector<float>& cd = sd.slot_compda[static_cast<size_t>(j)];
      auto tq = Clock::now();
      auto lap = [&](int k) {
        t_detail[k] += us_since(tq);
        tq = Clock::now();
      };
      if (!sd.exec->download_state(j, sd.work_ac2.data(), nullptr, nullptr, &err) || !sd.exec->download_m1cols(j, sd.work_cols.data(), &err))
        return what + err;
      lap(0);
      if (!solver.materialize(j, sd.work_cols.data(), solver.iters_begun(j), solver.iters_done(j), cd.data(), &err))
        return what + "materialize failed (no state published): " + (err.empty() ? std::string("unknown error") : err);
      // ROI / extractor columns [DEP2 | QB | DSXS | UBOT]
      auto colp = [&](int32_t jc) { return cd.data() + static_cast<size_t>(jc - 1) * np; };
      std::memcpy(sd.h_cols.data(), colp(t.jdp2), np * sizeof(float));
      std::fill(sd.h_cols.begin() + static_cast<std::ptrdiff_t>(np), sd.h_cols.end(), 0.f);
      if (t.jqb > 1) std::memcpy(sd.h_cols.data() + np, colp(t.jqb), np * sizeof(float));
      if (sd.jdsxs > 1 && sd.jdsxs <= t.mcmvar) std::memcpy(sd.h_cols.data() + 2 * np, colp(sd.jdsxs), np * sizeof(float));
      if (t.jubot > 1) std::memcpy(sd.h_cols.data() + 3 * np, colp(t.jubot), np * sizeof(float));
      lap(1);
      const float* ac2_view = sd.work_ac2.data();
      const float* cols_view = sd.h_cols.data();
      if (cuda_) {
        if (!(e = dev_upload(sd.d_ac2, sd.work_ac2.data(), n_ac2 * sizeof(float))).empty() ||
            !(e = dev_upload(sd.d_cols, sd.h_cols.data(), 4 * np * sizeof(float))).empty())
          return what + e;
        ac2_view = sd.d_ac2;
        cols_view = sd.d_cols;
      }
      lap(2);
      std::string bjs;
      if (!nest) {  // NESTOUT of this case → in-memory boundary of nest case c
        NestBnd& nb_c = (*bnd_out)[static_cast<size_t>(c)];
        if (cuda_) {
          if (!(e = pe->cx->run(sd.d_ac2, sd.d_cols)).empty() || !(e = pe->cx->sync()).empty() || !(e = pe->cx->fetch_raw(&pe->raw)).empty())
            return what + e;
        } else {
          extract_cpu(pe->plan, sd.work_ac2.data(), sd.h_cols.data(), &pe->raw);
        }
        if (!(e = finalize(pe->plan, pe->raw, &nb_c)).empty()) return what + "nest boundary: " + e;
        int64_t nst[3] = {0, 0, 0};
        for (int32_t sv : nb_c.status)
          if (sv >= kFactor && sv <= kNoData) ++nst[sv];
        bjs = ",\"bnd_crc32\":\"" + hex32(bnd_crc(nb_c)) + "\",\"bnd_factor\":" + std::to_string(nst[kFactor]) +
              ",\"bnd_zero\":" + std::to_string(nst[kZero]) + ",\"bnd_nodata\":" + std::to_string(nst[kNoData]);
      } else {
        bjs = ",\"bnd_written\":" + std::to_string(written[static_cast<size_t>(j)]);
      }
      lap(3);
      const int64_t sstride = static_cast<int64_t>(n_ac2);
      SwgRoiState st{SWG_ROI_ABI_VERSION, ac2_view, sstride, static_cast<int64_t>(nb), SWG_ROI_LAYOUT_DIR_FAST, cols_view,
                     t.jqb > 1 ? cols_view + np : nullptr, (sd.jdsxs > 1 && sd.jdsxs <= t.mcmvar) ? cols_view + 2 * np : nullptr,
                     t.jubot > 1 ? cols_view + 3 * np : nullptr, static_cast<int64_t>(np)};
      SwgRoiOutputs host{values.data(), nullptr, nullptr, nullptr};
      const int32_t act = 0;
      int32_t rs = SWG_ROI_OK;
      if (cuda_) {
        SwgRoiOutputs dev{};
        rs = swg_roi_plan_outputs(sd.roi_plan.get(), &dev);
        if (rs == SWG_ROI_OK) {
          dev.wet_mask = nullptr;
          dev.witness = nullptr;
          dev.ac2_sparse = nullptr;
          rs = swg_roi_extract(sd.roi_plan.get(), &st, &act, 1, &dev, nullptr);
        }
        if (rs == SWG_ROI_OK) rs = swg_roi_download(sd.roi_plan.get(), &dev, 1, &host, nullptr);
      } else {
        rs = swg_roi_extract(sd.roi_plan.get(), &st, &act, 1, &host, nullptr);
      }
      if (rs != SWG_ROI_OK) return what + "roi: " + swg_roi_status_str(rs) + ": " + swg_roi_last_error(sd.roi_plan.get());
      lap(4);
      std::vector<MatVar> mv;
      if (!(e = roi_values_to_mat(sd.roi, sd.qty, sd.ovexcv, values, &mv)).empty()) return what + e;
      std::vector<uint8_t>& mb = (*mats)[static_cast<size_t>(c)];
      if (!(e = mat5_bytes(mv, "MATLAB 5.0 MAT-file, swg-serve run_p4 " + side + " case " + std::to_string(c), &mb)).empty())
        return what + e;
      const auto& lg = solver.log(j);
      const uint32_t hs_crc = crc32_update(0, colp(t.jhs), np * sizeof(float));
      const std::string a_js =
          digest ? ",\"ac2_crc32\":\"" + hex32(crc32_update(0, sd.work_ac2.data(), n_ac2 * sizeof(float))) + "\"" : std::string();
      if (c > 0) *rep += ",";
      *rep += "{\"case\":" + std::to_string(c) + ",\"capsule_id\":\"" + hex32(sd.cases[static_cast<size_t>(c)].capsule_id) +
              "\",\"iterations\":" + std::to_string(lg.size()) + ",\"accur\":" + num(lg.empty() ? 0.0 : double(lg.back().accur)) +
              a_js + ",\"hs_crc32\":\"" + hex32(hs_crc) + "\",\"mat_crc32\":\"" +
              hex32(crc32_update(0, mb.data(), mb.size())) + "\",\"mat_bytes\":" + std::to_string(mb.size()) + bjs + "}";
      lap(5);
    }
    *t_post += us_since(tp);
  }
  *rep += "]";
  return "";
}

std::string Server::op_run_p4(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "outputs", "parents", "nests", "job", "digest"});
  if (!e.empty()) return e;
  std::string name, job;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "job", &job, false)).empty()) return e;
  bool digest = false;  // per-case AC2 CRC32 (diagnostic: a host pass over every solved AC2, ~0.15 s per case)
  if (!(e = get_bool(r, "digest", &digest, false)).empty()) return e;
  auto it = p4_.find(name);
  if (it == p4_.end()) return "unknown p4 batch '" + name + "'";
  P4Entry& pe = *it->second;
  const size_t B = static_cast<size_t>(pe.batch);
  const JVal* outs = r.get("outputs");
  if (!outs || outs->t != JVal::kObj) return "missing 'outputs' object";
  if (!(e = keys_ok(*outs, {"parent", "nest"})).empty()) return "outputs: " + e;
  std::vector<std::string> out_p, out_n;
  if (!(e = get_str_list(*outs, "parent", &out_p, true)).empty() || !(e = get_str_list(*outs, "nest", &out_n, true)).empty())
    return "outputs: " + e;
  if (out_p.size() != B || out_n.size() != B) return "outputs: parent and nest must each list " + std::to_string(B) + " paths";
  {
    std::set<std::string> uniq(out_p.begin(), out_p.end());
    uniq.insert(out_n.begin(), out_n.end());
    if (uniq.size() != 2 * B) return "outputs: every output path must be distinct";
    for (const std::string& p : uniq)
      if (!(e = fs_.check_write(p)).empty()) return "outputs: " + e;
  }
  const auto t0 = Clock::now();
  // optional rebinding of new distinct-forcing capsules (same checks as load_p4); swapped in for this run and kept only
  // when the run succeeds
  std::vector<P4Case> new_p, new_n;
  std::vector<std::string> cp, cn;
  if (!(e = get_str_list(r, "parents", &cp, false)).empty() || !(e = get_str_list(r, "nests", &cn, false)).empty()) return e;
  if (!cp.empty() && cp.size() != B) return "'parents' must list " + std::to_string(B) + " capsules";
  if (!cn.empty() && cn.size() != B) return "'nests' must list " + std::to_string(B) + " capsules";
  if (!cp.empty() && !(e = p4_side_bind(pe.parent, false, cp, &new_p)).empty()) return e;
  if (!cn.empty() && !(e = p4_side_bind(pe.nest, true, cn, &new_n)).empty()) return e;
  const double t_bind = us_since(t0);
  if (!cp.empty()) std::swap(pe.parent.cases, new_p);
  if (!cn.empty()) std::swap(pe.nest.cases, new_n);
  struct Restore {  // a failed run leaves the batch's bound capsules as they were
    P4Entry* ent;
    std::vector<P4Case>* vp;
    std::vector<P4Case>* vn;
    bool sp, sn, keep;
    ~Restore() {
      if (keep) return;
      if (sp) std::swap(ent->parent.cases, *vp);
      if (sn) std::swap(ent->nest.cases, *vn);
    }
  } restore{&pe, &new_p, &new_n, !cp.empty(), !cn.empty(), false};

  std::vector<NestBnd> bnd(B);
  std::vector<std::vector<uint8_t>> mats_p(B), mats_n(B);
  std::string rep;
  double tps = 0, tpp = 0, tns = 0, tnp = 0, dp[6] = {}, dn[6] = {};
  if (!(e = p4_solve_side(&pe, false, nullptr, &bnd, &mats_p, digest, &rep, &tps, &tpp, dp)).empty()) return e;
  rep += ",";
  if (!(e = p4_solve_side(&pe, true, &bnd, nullptr, &mats_n, digest, &rep, &tns, &tnp, dn)).empty()) return e;
  SwgRoiCounters cpc{}, cnc{};
  if (swg_roi_counters(pe.parent.roi_plan.get(), &cpc) != SWG_ROI_OK || swg_roi_counters(pe.nest.roi_plan.get(), &cnc) != SWG_ROI_OK)
    return "roi counters unavailable";
  const auto tw = Clock::now();
  for (size_t c = 0; c < B; ++c) {  // publish only after every case of both sides succeeded
    if (!(e = fs_.write_atomic(out_p[c], mats_p[c].data(), mats_p[c].size())).empty()) return "publishing " + out_p[c] + ": " + e;
    if (!(e = fs_.write_atomic(out_n[c], mats_n[c].data(), mats_n[c].size())).empty()) return "publishing " + out_n[c] + ": " + e;
  }
  const double t_write = us_since(tw);
  restore.keep = true;
  ++pe.runs;
  *o = ",\"name\":" + json_quote(name) + (job.empty() ? std::string() : ",\"job\":" + json_quote(job)) + ",\"batch\":" +
       std::to_string(B) + ",\"runs\":" + std::to_string(pe.runs) + ",\"outputs_written\":" + std::to_string(2 * B) + "," + rep +
       ",\"roi_atan2_slow\":" + std::to_string(cpc.atan2_slow + cnc.atan2_slow) + ",\"roi_atan2_undecided\":" +
       std::to_string(cpc.atan2_undecided + cnc.atan2_undecided) + ",\"timing_us\":{\"bind\":" + num(t_bind) +
       ",\"parent_solve\":" + num(tps) + ",\"parent_post\":" + num(tpp) + ",\"nest_solve\":" + num(tns) + ",\"nest_post\":" +
       num(tnp) + ",\"write\":" + num(t_write) + ",\"wall\":" + num(us_since(t0)) + ",\"parent_post_detail\":[" +
       num(dp[0]) + "," + num(dp[1]) + "," + num(dp[2]) + "," + num(dp[3]) + "," + num(dp[4]) + "," + num(dp[5]) +
       "],\"nest_post_detail\":[" + num(dn[0]) + "," + num(dn[1]) + "," + num(dn[2]) + "," + num(dn[3]) + "," + num(dn[4]) + "," +
       num(dn[5]) + "]}";
  return "";
}

std::string Server::op_stats(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {});
  if (!e.empty()) return e;
  *o = ",\"jobs\":" + std::to_string(jobs_) + ",\"errors\":" + std::to_string(errors_) + ",\"device_allocs\":" +
       std::to_string(n_dev_allocs_) + ",\"device_bytes\":" + std::to_string(dev_bytes_) + ",\"tokens_issued\":" +
       std::to_string(tokens_issued_) + ",\"tokens_consumed\":" + std::to_string(tokens_consumed_) + ",\"stale_tokens\":" +
       std::to_string(stale_tokens_) + ",\"fallbacks\":" + std::to_string(fallbacks_) + ",\"parents\":" +
       std::to_string(parents_.size()) + ",\"plans\":" + std::to_string(plans_.size()) + ",\"ingests\":" +
       std::to_string(ingests_.size());
  return "";
}

#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
std::string Server::op_fault_arm(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"n"});
  if (!e.empty()) return e;
  int64_t n = 0;
  if (!(e = get_int(r, "n", &n, 0, 1000000)).empty()) return e;
  int64_t pending = 0;
  if (!(e = dev_fault_arm(n, &pending)).empty()) return e;
  *o = ",\"pending\":" + std::to_string(pending);
  return "";
}
#endif

int serve_loop(Server* s, std::FILE* in, std::FILE* out) {
  constexpr size_t kMaxLine = 1 << 20;
  std::string line;
  int c;
  bool overflow = false;
  while (!s->shutting_down()) {
    line.clear();
    overflow = false;
    while ((c = std::fgetc(in)) != EOF && c != '\n') {
      if (line.size() < kMaxLine) line += static_cast<char>(c);
      else overflow = true;
    }
    if (c == EOF && line.empty()) break;
    std::string resp;
    if (overflow) resp = "{\"id\":null,\"ok\":false,\"error\":\"request line longer than 1 MiB\"}";
    else if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    else resp = s->handle(line);
    std::fputs(resp.c_str(), out);
    std::fputc('\n', out);
    std::fflush(out);
    if (c == EOF) break;
  }
  return 0;
}

}  // namespace nest
}  // namespace swg
