// libswg C ABI — spec, gate, snapshot/restore/sync, capsule emission, run record (design §3).
// Lane m0-core: no feature row is gpu-validated, so swg_advance always hands the whole solve to the
// host's Fortran solver (SWG_CPU_PATH) or fails closed (fallback=none).
#include "abi/swg.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <initializer_list>

#include "abi/dso_guard.h"
#include "abi/gate.h"
#include "abi/hooks.h"
#include "abi/m1pos_session.h"
#include "abi/tsession.h"
#include "abi/s2_session.h"
#include "abi/unstruct_session.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "core/policy.h"

#ifndef SWG_BUILD_ID
#define SWG_BUILD_ID "unknown"
#endif
#ifndef SWG_BUILD_PRESET
#define SWG_BUILD_PRESET "unknown"
#endif

using swg::EntryMeta;

struct SpecEntry {
  EntryMeta meta;
  uint64_t count = 0, bytes = 0;
  void* data = nullptr;        // borrowed host memory (arrays)
  std::vector<uint8_t> owned;  // copied value (scalars, text)
  const void* ptr() const { return data ? data : static_cast<const void*>(owned.data()); }
};

struct swg_spec {
  std::vector<SpecEntry> entries;
  int64_t predecessor = 0;  // swg_spec_put_predecessor: token of the state the host attests as predecessor (not an entry)
  const SpecEntry* find(const std::string& name) const {
    for (const auto& e : entries)
      if (e.meta.name == name) return &e;
    return nullptr;
  }
};

struct swg_handle {
  const swg_spec* spec = nullptr;
  swg::GateVerdict gate;
  std::map<std::string, int64_t> iopt;  // integer/logical scalars of the normalized state
  std::string fallback = "cpu";
  std::string reason;
  std::string seam_test;                // validation hook of the seam test (abi/hooks.h), "" in a release target
  bool seam_norestore = false;          // ... its mutant: a restore that restores nothing
  int32_t backend = SWG_BACKEND_FORTRAN;
  int32_t advance_status = SWG_OK;
  int64_t dispatch = 0;
  int64_t epoch = 0;
  bool has_snapshot = false, restored = false, synced_from_host = false;
  std::vector<std::vector<uint8_t>> snapshot;  // one buffer per SWG_STATE entry, spec order
  int64_t snapshot_bytes = 0, scribbled_bytes = 0, restore_changed_bytes = -1;
  bool state_crc = false, have_crc_pre = false, have_crc_post = false;
  uint32_t crc_pre = 0, crc_post = 0;
  std::string capsule_path;
  std::string failure_capsule_path;
  uint32_t capsule_id = 0;
  int64_t readback_entries = -1, readback_mismatches = -1;  // capsule re-read and compared with host memory
  std::string options_json;  // scalar entries of the normalized state, captured at create
  // transport slice (lane m1a-transport)
  bool admit_implemented = false;         // validation hook SWG_ADMIT=implemented (lane validation; never in a release target)
  bool hooks_linked = false;              // this binary contains the validation hooks object (abi/hooks.h)
  bool busy = false;                      // another live handle owns the device solve: this one is refused (SWG_ERR_BUSY)
  bool transport = false;                 // the transport/coastal slice accepted this solve
  bool m1pos = false;                     // the unified M1-POS slice accepted this solve
  bool unstruct = false;                  // the OPTG=5 unstructured slice accepted this solve
  bool s2 = false;                        // the Stage-2 structured slice accepted this solve (SOLVE or SRFBEAT stage)
  bool solved = false;                    // the core solved it; the state waits for swg_sync(to host)
  bool snapshot_elided = false;           // transactional solve: the host buffers are not written before the sync
  bool have_crc_restore = false;
  uint32_t crc_restore = 0;
  bool synced_to_host = false;            // swg_sync(SWG_TO_HOST) completed on this handle
  std::vector<swg::TIterRecord> solve_log;
  std::vector<swg::S2PrintSetup> setup_log;  // S2 slice only (empty for the other slices)
  std::string solve_json;                 // run-record fragment of the solve (or of its abandonment)
  std::string error;
};

namespace {

thread_local std::string g_last_error;
std::mutex g_mutex;
std::mutex g_active_mutex;
const swg_handle* g_active_owner = nullptr;  // ADR-0002 row 1: single live GPU-admitted handle across ALL slices
std::set<const swg_spec*> g_live_specs;
int64_t g_dispatch_count = 0;
bool g_record_started = false;

int32_t fail(int32_t code, const std::string& msg) {
  g_last_error = msg;
  return code;
}
int32_t fail(swg_handle* h, int32_t code, const std::string& msg) {
  if (h) h->error = msg;
  g_last_error = msg;
  return code;
}
bool spec_live(const swg_spec* s) {
  std::lock_guard<std::mutex> lock(g_mutex);
  return s && g_live_specs.count(s) != 0;
}
std::string env(const char* name, const char* dflt = "") {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string(dflt);
}

// the live host spec as a source of named entries for the slice loaders
class SpecSource final : public swg::EntrySource {
 public:
  explicit SpecSource(const swg_spec* s) : s_(s) {}
  const void* find(const std::string& name, EntryMeta* meta) const override {
    const SpecEntry* e = s_->find(name);
    if (!e) return nullptr;
    if (meta) *meta = e->meta;
    return e->ptr();
  }
  void list_names(std::vector<std::string>* names) const override {
    names->reserve(s_->entries.size());
    for (const SpecEntry& e : s_->entries) names->push_back(e.meta.name);
  }
 private:
  const swg_spec* s_;
};

class SpecOptions final : public swg::OptionSource {
 public:
  explicit SpecOptions(const std::map<std::string, int64_t>& m) : m_(m) {}
  bool get_int(const std::string& name, int64_t* v) const override {
    auto it = m_.find(name);
    if (it == m_.end()) return false;
    *v = it->second;
    return true;
  }
 private:
  const std::map<std::string, int64_t>& m_;
};

int32_t put_scalar(swg_spec* s, const char* name, int32_t klass, int32_t dtype, const char* unit,
                   const void* value, size_t width) {
  if (!spec_live(s) || !name) return fail(SWG_ERR_ARG, "swg_spec_put: invalid spec or name");
  SpecEntry e;
  e.meta.name = name;
  e.meta.unit = unit ? unit : "";
  e.meta.klass = klass;
  e.meta.dtype = dtype;
  e.meta.rank = 0;
  std::string err;
  if (!swg::entry_extent(e.meta, &e.count, &e.bytes, &err)) return fail(SWG_ERR_ARG, err);
  if (s->find(e.meta.name)) return fail(SWG_ERR_ARG, "duplicate entry '" + e.meta.name + "'");
  e.owned.assign(static_cast<const uint8_t*>(value), static_cast<const uint8_t*>(value) + width);
  s->entries.push_back(std::move(e));
  return SWG_OK;
}

// CRC over every SWG_STATE entry of `s`, in spec order (name bytes included so that a swapped
// column cannot cancel out).
uint32_t state_crc(const swg_spec* s) {
  uint32_t c = 0;
  for (const auto& e : s->entries) {
    if (e.meta.klass != SWG_STATE) continue;
    c = swg::crc32_update(c, e.meta.name.data(), e.meta.name.size());
    c = swg::crc32_update(c, e.ptr(), e.bytes);
  }
  return c;
}

// Permanent-dry slot 1 (design §4.1): SWOMPU writes 0. to AC2(:,:,1) and COMPDA(1,JHS) from every
// task whose KGRPNT is 1 (swancom1.ftn:3289-3297). The schedule may drop those writes only if the
// values are already +0 bit patterns at solve entry. Returns 1 (all +0), 0 (not), -1 (not checkable).
int slot1_zero(const swg_handle* h) {
  const SpecEntry* ac2 = h->spec->find("AC2");
  const SpecEntry* compda = h->spec->find("COMPDA");
  auto jhs = h->iopt.find("JHS");
  if (!ac2 || !compda || jhs == h->iopt.end()) return -1;
  if (ac2->meta.dtype != SWG_F32 || compda->meta.dtype != SWG_F32) return -1;
  if (ac2->meta.rank != 3 || compda->meta.rank != 2) return -1;
  const uint64_t per_point = static_cast<uint64_t>(ac2->meta.shape[0]) * static_cast<uint64_t>(ac2->meta.shape[1]);
  if (ac2->meta.shape[2] < 1 || jhs->second < 1 || jhs->second > compda->meta.shape[1]) return -1;
  const uint8_t* a = static_cast<const uint8_t*>(ac2->ptr());
  for (uint64_t i = 0; i < per_point * 4; ++i)
    if (a[i] != 0) return 0;
  const uint8_t* c = static_cast<const uint8_t*>(compda->ptr()) +
                     4 * static_cast<uint64_t>(jhs->second - 1) * static_cast<uint64_t>(compda->meta.shape[0]);
  for (int i = 0; i < 4; ++i)
    if (c[i] != 0) return 0;
  return 1;
}

std::string json_escape(const std::string& s) {
  std::string o;
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += static_cast<char>(c);
  }
  return o;
}
std::string hex32(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}

std::string scalar_json(const SpecEntry& e) {
  char b[64];
  switch (e.meta.dtype) {
    case SWG_I32: case SWG_LOGICAL: { int32_t v; std::memcpy(&v, e.owned.data(), 4);
      if (e.meta.dtype == SWG_LOGICAL) return v ? "true" : "false";
      std::snprintf(b, sizeof b, "%d", v); return b; }
    case SWG_F32: { float v; std::memcpy(&v, e.owned.data(), 4);
      if (!(v == v) || v - v != 0.0f) return "null";
      std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v)); return b; }
    case SWG_F64: { double v; std::memcpy(&v, e.owned.data(), 8);
      if (!(v == v) || v - v != 0.0) return "null";
      std::snprintf(b, sizeof b, "%.17g", v); return b; }
    default: return "null";
  }
}

bool write_capsule(swg_handle* h, const std::string& path, std::string* err) {
  swg::FileSink sink(path);
  if (!sink.ok()) { *err = "cannot create " + path; return false; }
  swg::CapsuleWriter w(sink);
  if (!w.begin()) { *err = "write failed"; return false; }
  // provenance first (deterministic: no clock, no host name)
  if (!w.put_text("meta.schema", SWG_META, "swg-capsule/1", err)) return false;
  // exact identity of the reference this state belongs to (cmake/oracle_pin.txt, compiled in)
  if (!w.put_text("meta.reference", SWG_META,
                  "SWAN 41.51 serial oracle; tarball sha256 " SWG_ORACLE_TARBALL_SHA256 "; exe sha256 " SWG_ORACLE_EXE_SHA256 "; " SWG_ORACLE_BUILD, err))
    return false;
  if (!w.put_text("meta.producer", SWG_META, std::string("libswg ") + SWG_BUILD_ID + " abi " + std::to_string(SWG_ABI_VERSION), err)) return false;
  if (!w.put_text("meta.byte_order", SWG_META, "little", err)) return false;
  if (!w.put_text("meta.epoch", SWG_META, "dispatch-entry", err)) return false;
  for (const auto& e : h->spec->entries)
    if (!w.put(e.meta, e.ptr(), err)) return false;
  if (!w.finish() || !sink.close()) { *err = "write failed: " + path; return false; }
  h->capsule_id = w.id();
  // Round trip: read the file back and compare every entry (meta and payload bytes) with what the
  // host handed over. A mismatch is counted and reported, never ignored.
  swg::Capsule back;
  if (!back.load(path, err)) return false;
  h->readback_entries = 0;
  h->readback_mismatches = 0;
  for (const auto& e : h->spec->entries) {
    const swg::Entry* b = back.find(e.meta.name);
    ++h->readback_entries;
    const bool same = b && b->meta.klass == e.meta.klass && b->meta.dtype == e.meta.dtype && b->meta.rank == e.meta.rank &&
                      b->meta.unit == e.meta.unit && b->meta.has_sentinel == e.meta.has_sentinel && b->meta.sentinel == e.meta.sentinel &&
                      std::memcmp(b->meta.shape, e.meta.shape, sizeof e.meta.shape) == 0 &&
                      std::memcmp(b->meta.lbound, e.meta.lbound, sizeof e.meta.lbound) == 0 && b->bytes == e.bytes &&
                      (e.bytes == 0 || std::memcmp(b->data, e.ptr(), e.bytes) == 0);
    if (!same) ++h->readback_mismatches;
  }
  if (back.id() != h->capsule_id) ++h->readback_mismatches;
  if (h->readback_mismatches != 0) { *err = "read-back of " + path + " differs from host memory"; return false; }
  return true;
}

void write_run_record(const swg_handle* h) {
  const std::string path = env("SWG_RUN_RECORD", "swg_run.jsonl");
  if (path == "none" || path == "off") return;
  std::lock_guard<std::mutex> lock(g_mutex);
  std::FILE* f = std::fopen(path.c_str(), g_record_started ? "ab" : "wb");
  if (!f) return;
  if (!g_record_started) {
    std::fprintf(f, "{\"type\":\"run\",\"record_version\":1,\"libswg\":\"%s\",\"preset\":\"%s\",\"fp_profile\":\"%s\",\"abi\":%d}\n",
                 json_escape(SWG_BUILD_ID).c_str(), json_escape(SWG_BUILD_PRESET).c_str(), swg::ActiveFpProfile::name(), SWG_ABI_VERSION);
    g_record_started = true;
  }
  static const char* const kBackend[] = {"fortran", "cpu", "cuda"};
  std::string s = "{\"type\":\"dispatch\",\"n\":" + std::to_string(h->dispatch);
  s += ",\"backend\":\"" + std::string(kBackend[h->backend]) + "\"";
  s += ",\"fallback\":\"" + json_escape(h->fallback) + "\"";
  s += ",\"advance_status\":" + std::to_string(h->advance_status);
  s += ",\"gpu_admitted\":" + std::string(h->gate.gpu_admitted ? "true" : "false");
  s += ",\"reason\":\"" + json_escape(h->reason) + "\"";
  s += ",\"gate_rows\":[";
  for (size_t i = 0; i < h->gate.rows.size(); ++i) {
    const auto& r = h->gate.rows[i];
    s += (i ? "," : "") + std::string("{\"id\":\"") + json_escape(r.id) + "\",\"value\":\"" +
         json_escape(r.value) + "\",\"status\":\"" + swg::feature_status_name(r.status) + "\"}";
  }
  s += "],\"blockers\":[";
  for (size_t i = 0; i < h->gate.blockers.size(); ++i)
    s += (i ? "," : "") + std::string("\"") + json_escape(h->gate.blockers[i]) + "\"";
  s += "],\"options\":{";
  s += h->options_json;
  s += "},\"epoch\":" + std::to_string(h->epoch);
  s += ",\"synced_from_host\":" + std::string(h->synced_from_host ? "true" : "false");
  s += ",\"snapshot_bytes\":" + std::to_string(h->snapshot_bytes);
  s += ",\"restored\":" + std::string(h->restored ? "true" : "false");
  s += ",\"restore_changed_bytes\":" + std::to_string(h->restore_changed_bytes);
  s += ",\"test_hooks\":[" + (h->seam_test.empty() ? std::string() : "\"seam-" + json_escape(h->seam_test) + "\"") + "]";
  s += ",\"scribbled_bytes\":" + std::to_string(h->scribbled_bytes);
  s += ",\"state_crc_pre\":" + (h->have_crc_pre ? "\"" + hex32(h->crc_pre) + "\"" : std::string("null"));
  s += ",\"state_crc_post\":" + (h->have_crc_post ? "\"" + hex32(h->crc_post) + "\"" : std::string("null"));
  s += ",\"capsule\":" + (h->capsule_path.empty() ? std::string("null") : "\"" + json_escape(h->capsule_path) + "\"");
  s += ",\"failure_capsule\":" + (h->failure_capsule_path.empty() ? std::string("null") : "\"" + json_escape(h->failure_capsule_path) + "\"");
  s += ",\"capsule_id\":" + (h->capsule_path.empty() ? std::string("null") : "\"" + hex32(h->capsule_id) + "\"");
  s += ",\"capsule_readback_entries\":" + std::to_string(h->readback_entries);
  s += ",\"capsule_readback_mismatches\":" + std::to_string(h->readback_mismatches);
  s += ",\"admission\":\"" + std::string(h->admit_implemented ? "gpu-implemented" : "gpu-validated") + "\"";
  s += ",\"binary\":\"" + std::string(h->hooks_linked ? "validation" : "release") + "\"";
  s += ",\"fp_profile\":\"" + std::string(swg::ActiveFpProfile::name()) + "\"";
  s += ",\"snapshot_elided\":" + std::string(h->snapshot_elided ? "true" : "false");
  s += ",\"state_crc_restore\":" + (h->have_crc_restore ? "\"" + hex32(h->crc_restore) + "\"" : std::string("null"));
  s += ",\"solve\":" + (h->solve_json.empty() ? std::string("null") : h->solve_json);
  s += ",\"error\":" + (h->error.empty() ? std::string("null") : "\"" + json_escape(h->error) + "\"");
  s += "}\n";
  std::fwrite(s.data(), 1, s.size(), f);
  std::fclose(f);
}

}  // namespace

extern "C" {

int32_t swg_abi_version(void) { return SWG_ABI_VERSION; }
const char* swg_last_error(void) { return g_last_error.c_str(); }

int32_t swg_spec_new(swg_spec** out) {
  if (!out) return fail(SWG_ERR_ARG, "swg_spec_new: null out");
  std::string dso_err;
  if (!swg::check_single_dso_in_process(&dso_err)) return fail(SWG_ERR_STATE, dso_err);
  swg_spec* s = new swg_spec();
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_live_specs.insert(s);
  }
  *out = s;
  return SWG_OK;
}

int32_t swg_spec_free(swg_spec* s) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!s || g_live_specs.erase(s) == 0) return fail(SWG_ERR_ARG, "swg_spec_free: not a live spec");
  }
  delete s;
  return SWG_OK;
}

int32_t swg_spec_put_i32(swg_spec* s, const char* name, int32_t klass, int32_t value) {
  return put_scalar(s, name, klass, SWG_I32, "", &value, 4);
}
int32_t swg_spec_put_logical(swg_spec* s, const char* name, int32_t klass, int32_t value) {
  if (value != 0 && value != 1) return fail(SWG_ERR_ARG, "swg_spec_put_logical: value must be 0 or 1");
  return put_scalar(s, name, klass, SWG_LOGICAL, "", &value, 4);
}
int32_t swg_spec_put_f32(swg_spec* s, const char* name, int32_t klass, const char* unit, float value) {
  return put_scalar(s, name, klass, SWG_F32, unit, &value, 4);
}
int32_t swg_spec_put_f64(swg_spec* s, const char* name, int32_t klass, const char* unit, double value) {
  return put_scalar(s, name, klass, SWG_F64, unit, &value, 8);
}

int32_t swg_spec_put_text(swg_spec* s, const char* name, int32_t klass, const char* text) {
  if (!spec_live(s) || !name || !text) return fail(SWG_ERR_ARG, "swg_spec_put_text: invalid argument");
  SpecEntry e;
  e.meta.name = name;
  e.meta.klass = klass;
  e.meta.dtype = SWG_CHAR;
  e.meta.rank = 1;
  e.meta.shape[0] = static_cast<int64_t>(std::strlen(text));
  std::string err;
  if (!swg::entry_extent(e.meta, &e.count, &e.bytes, &err)) return fail(SWG_ERR_ARG, err);
  if (s->find(e.meta.name)) return fail(SWG_ERR_ARG, "duplicate entry '" + e.meta.name + "'");
  e.owned.assign(text, text + e.bytes);
  s->entries.push_back(std::move(e));
  return SWG_OK;
}

int32_t swg_spec_put_array(swg_spec* s, const char* name, int32_t klass, int32_t dtype, int32_t rank,
                           const int64_t* shape, const int64_t* lbound, const char* unit,
                           int32_t has_sentinel, int64_t sentinel, void* data) {
  if (!spec_live(s) || !name) return fail(SWG_ERR_ARG, "swg_spec_put_array: invalid spec or name");
  if (rank < 1 || rank > SWG_MAX_RANK || !shape || !lbound)
    return fail(SWG_ERR_ARG, std::string("swg_spec_put_array: invalid rank/shape for '") + name + "'");
  SpecEntry e;
  e.meta.name = name;
  e.meta.unit = unit ? unit : "";
  e.meta.klass = klass;
  e.meta.dtype = dtype;
  e.meta.rank = rank;
  for (int i = 0; i < rank; ++i) { e.meta.shape[i] = shape[i]; e.meta.lbound[i] = lbound[i]; }
  e.meta.has_sentinel = has_sentinel != 0;
  e.meta.sentinel = has_sentinel ? sentinel : 0;
  std::string err;
  if (!swg::entry_extent(e.meta, &e.count, &e.bytes, &err)) return fail(SWG_ERR_ARG, err);
  if (s->find(e.meta.name)) return fail(SWG_ERR_ARG, "duplicate entry '" + e.meta.name + "'");
  if (e.bytes != 0 && !data) return fail(SWG_ERR_ARG, "null data for '" + e.meta.name + "'");
  e.data = e.bytes ? data : nullptr;
  s->entries.push_back(std::move(e));
  return SWG_OK;
}

int32_t swg_spec_put_predecessor(swg_spec* s, int64_t token) {
  if (!spec_live(s)) return fail(SWG_ERR_ARG, "swg_spec_put_predecessor: not a live spec");
  s->predecessor = token;
  return SWG_OK;
}

int32_t swg_state_token(const swg_handle* h, int64_t* token) {
  if (!h || !token) return fail(SWG_ERR_ARG, "swg_state_token: null argument");
  *token = (h->synced_to_host && h->transport) ? swg::TransportSession::get().issue_token(h) : 0;
  return SWG_OK;
}

int32_t swg_create(const swg_spec* spec, swg_handle** out) {
  if (!out) return fail(SWG_ERR_ARG, "swg_create: null out");
  *out = nullptr;
  std::string dso_err;
  if (!swg::check_single_dso_in_process(&dso_err)) return fail(SWG_ERR_STATE, dso_err);
  if (!spec_live(spec)) return fail(SWG_ERR_ARG, "swg_create: not a live spec");
  swg_handle* h = new swg_handle();
  h->spec = spec;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    h->dispatch = ++g_dispatch_count;
  }
  for (const auto& e : spec->entries) {
    if (e.meta.rank != 0 || (e.meta.dtype != SWG_I32 && e.meta.dtype != SWG_LOGICAL)) continue;
    int32_t v;
    std::memcpy(&v, e.owned.data(), 4);
    h->iopt[e.meta.name] = v;
  }
  for (const auto& e : spec->entries) {
    if (e.meta.rank != 0 || e.meta.dtype == SWG_CHAR) continue;
    h->options_json += (h->options_json.empty() ? "" : ",") + std::string("\"") + json_escape(e.meta.name) + "\":" + scalar_json(e);
  }
  const int s1 = slot1_zero(h);
  if (s1 >= 0) h->iopt["SLOT1.ZERO"] = s1;
  // Validation targets only (abi/hooks.h): SWG_ADMIT=implemented lets a lane validate rows it has
  // implemented but that are not yet gpu-validated (recorded as "admission" and "binary" in the run
  // record). A release target has no hooks object: production rule, whatever the environment says.
  std::string hook_error;
  {
    swg::ValidationHooks vh;
    h->hooks_linked = swg::validation_hooks(&vh);
    h->admit_implemented = vh.admit_implemented;
    h->seam_test = vh.seam;
    h->seam_norestore = vh.seam_norestore;
    hook_error = vh.error;
  }
  h->gate = swg::evaluate_gate(SpecOptions(h->iopt), h->admit_implemented ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated);
  {
    std::lock_guard<std::mutex> active_lock(g_active_mutex);
    if (h->gate.gpu_admitted) {
      // ADR-0002 row 1: enforce the single-live-solve invariant globally BEFORE selecting a slice,
      // so a second live solve is refused with SWG_ERR_BUSY regardless of slice order.
      if (g_active_owner != nullptr && g_active_owner != h) {
        // swg.h:69-78: a predecessor token is valid only for the ONE next swg_create of the process;
        // expire any armed/eligible transport token without disturbing the active live solve.
        swg::TransportSession::get().expire_token();
        const std::string msg = "another live solve owns the device (destroy that handle first)";
        h->busy = true;
        h->gate.gpu_admitted = false;
        h->gate.blockers.push_back(msg);
        h->gate.reason = msg;
      } else {
        // every reachable row is admitted: the combination must also be accepted by a slice predicate
        std::string why;
        if (swg::TransportSession::get().admit(h, SpecSource(spec), spec->predecessor, &why, &h->busy)) {
          h->transport = true;
          g_active_owner = h;
          swg::M1PosSession::get().not_on_device(h);
          swg::UnstructSession::get().not_on_device(h);
          swg::S2Session::get().not_on_device(h);
        } else if (!h->busy) {
          std::string m1why;
          if (swg::M1PosSession::get().admit(h, SpecSource(spec), &m1why, &h->busy)) {
            h->m1pos = true;
            g_active_owner = h;
            swg::TransportSession::get().not_on_device(h);
            swg::UnstructSession::get().not_on_device(h);
            swg::S2Session::get().not_on_device(h);
          } else if (!h->busy) {
            std::string uwhy;
            std::string s2why;
            // lane v24-unstruct-promo: a release create (no SWG_ADMIT=implemented) of an OPTG=5 case reaches the
            // unstruct session only after the gate admitted every reachable row (grid.type=unstructured is still
            // gpu-implemented in v2.4.0 Wave-1, so the gate refuses first); the session then admits ONLY the promoted
            // scope (unstruct_release_admissible, src/unstruct/unstruct_case.h). Non-OPTG=5 release creates never
            // enter the unstruct session (their refusal reasons stay exactly as before).
            const auto it_optg5 = h->iopt.find("OPTG");
            const bool optg5 = (it_optg5 != h->iopt.end() && it_optg5->second == 5);
            if ((h->admit_implemented || optg5) &&
                swg::UnstructSession::get().admit(h, SpecSource(spec), &uwhy, &h->busy, !h->admit_implemented)) {
              h->unstruct = true;
              g_active_owner = h;
              swg::TransportSession::get().not_on_device(h);
              swg::M1PosSession::get().not_on_device(h);
              swg::S2Session::get().not_on_device(h);
            } else if (!h->busy &&
                       swg::S2Session::get().admit(h, SpecSource(spec), &s2why, &h->busy, !h->admit_implemented)) {
              // lane stage2-s2-session-glue (M-S2G): 4th slice, after the unchanged Transport -> M1Pos -> Unstruct.
              // lane v23-s2-obs-diffr: without SWG_ADMIT=implemented (release) the session admits ONLY the promoted
              // OBSTACLE / DIFFRACTION scope (s2_release_admissible, src/s2/s2_case.h); the gate above has already
              // required every reachable row (obstacles.numobs, diffraction.idiffr, ...) to be gpu-validated.
              h->s2 = true;
              g_active_owner = h;
              swg::TransportSession::get().not_on_device(h);
              swg::M1PosSession::get().not_on_device(h);
              swg::UnstructSession::get().not_on_device(h);
            } else {
              const auto it_optg = h->iopt.find("OPTG");
              const bool is_unstruct = (it_optg != h->iopt.end() && it_optg->second == 5);
              const bool prefer_transport = m1why.find("use transport slice") != std::string::npos;
              std::string pick = h->busy ? (s2why.empty() ? uwhy : s2why)
                                         : (is_unstruct ? (uwhy.empty() ? "unstruct slice is gpu-implemented" : uwhy)
                                                        : (prefer_transport ? why : m1why));
              // release: the s2 reason is reported only for the cases the release S2 scope considers at all
              // (OBSTACLE / DIFFRACTION), so every other release refusal reason stays as before
              const auto it_nobs = h->iopt.find("NUMOBS");
              const auto it_difr = h->iopt.find("IDIFFR");
              const bool s2_scope_case = (it_nobs != h->iopt.end() && it_nobs->second > 0) ||
                                         (it_difr != h->iopt.end() && it_difr->second == 1);
              if (!h->busy && !is_unstruct && !s2why.empty() && (h->admit_implemented || s2_scope_case))
                pick += " | s2: " + s2why;
              h->gate.gpu_admitted = false;
              h->gate.blockers.push_back(pick);
              h->gate.reason = pick;
            }
          } else {
            h->gate.gpu_admitted = false;
            h->gate.blockers.push_back(m1why);
            h->gate.reason = m1why;
          }
        } else {
          h->gate.gpu_admitted = false;
          h->gate.blockers.push_back(why);
          h->gate.reason = why;
        }
      }
    }
    // a solve that does not run on the device ends the device ownership of the state
    if (!h->gate.gpu_admitted && !h->busy) {
      swg::TransportSession::get().not_on_device(h);
      swg::M1PosSession::get().not_on_device(h);
      swg::UnstructSession::get().not_on_device(h);
      swg::S2Session::get().not_on_device(h);
    }
  }
  h->reason = h->gate.reason;
  h->fallback = env("SWG_FALLBACK", "cpu");
  h->state_crc = env("SWG_STATE_CRC", "0") == "1";
  *out = h;  // from here on the host owns the handle and must destroy it, also after an error
  if (h->fallback != "cpu" && h->fallback != "none")
    return fail(h, SWG_ERR_ARG, "SWG_FALLBACK must be cpu or none, got '" + h->fallback + "'");
  if (!hook_error.empty()) return fail(h, SWG_ERR_ARG, hook_error);
  if (h->state_crc) { h->crc_pre = state_crc(spec); h->have_crc_pre = true; }

  const std::string prefix = env("SWG_CAPSULE");
  const long max_caps = std::strtol(env("SWG_CAPSULE_MAX", "1").c_str(), nullptr, 10);
  if (!prefix.empty() && h->dispatch <= max_caps) {
    char num[32];
    std::snprintf(num, sizeof num, ".%04lld.swgc", static_cast<long long>(h->dispatch));
    const std::string path = prefix + num;
    std::string err;
    if (!write_capsule(h, path, &err)) return fail(h, SWG_ERR_IO, "capsule: " + err);
    h->capsule_path = path;
  }
  // ADR-0002 row 1: a second live solve is refused explicitly; the handle exists only to be destroyed
  if (h->busy) return fail(h, SWG_ERR_BUSY, "swg_create: " + h->reason);
  return SWG_OK;
}

int32_t swg_admitted(const swg_handle* h) {
  if (!h) return 0;
  // the seam test (validation targets only) pretends admission so that snapshot → progress → restore runs through the host
  return (h->gate.gpu_admitted || !h->seam_test.empty()) ? 1 : 0;
}

int32_t swg_snapshot(swg_handle* h) {
  if (!h) return fail(SWG_ERR_ARG, "swg_snapshot: null handle");
  if (!spec_live(h->spec)) return fail(h, SWG_ERR_STATE, "swg_snapshot: host buffers are not bound");
  h->snapshot.clear();
  h->snapshot_bytes = 0;
  if ((h->transport || h->m1pos || h->unstruct || h->s2) && h->seam_test.empty()) {
    // Transport, M1-POS, and Unstruct solves are transactional: they read the host buffers at the start and the core
    // writes them only in swg_sync(to host) after the solve completed. No copy is needed to be able
    // to hand the untouched state back (verified in the gate through SWG_STATE_CRC).
    h->has_snapshot = true;
    h->snapshot_elided = true;
    return SWG_OK;
  }
  for (const auto& e : h->spec->entries) {
    if (e.meta.klass != SWG_STATE) continue;
    const uint8_t* p = static_cast<const uint8_t*>(e.ptr());
    h->snapshot.emplace_back(p, p + e.bytes);
    h->snapshot_bytes += static_cast<int64_t>(e.bytes);
  }
  h->has_snapshot = true;
  return SWG_OK;
}

int32_t swg_restore(swg_handle* h) {
  if (!h) return fail(SWG_ERR_ARG, "swg_restore: null handle");
  if (!h->has_snapshot) return fail(h, SWG_ERR_STATE, "swg_restore: no snapshot");
  if (!spec_live(h->spec)) return fail(h, SWG_ERR_STATE, "swg_restore: host buffers are not bound");
  if (h->snapshot_elided) {
    if (h->state_crc) { h->crc_restore = state_crc(h->spec); h->have_crc_restore = true; }
    h->restored = true;
    return SWG_OK;
  }
  int64_t changed = 0;
  size_t i = 0;
  for (const auto& e : h->spec->entries) {
    if (e.meta.klass != SWG_STATE) continue;
    const std::vector<uint8_t>& snap = h->snapshot[i++];
    uint8_t* dst = static_cast<uint8_t*>(e.data);
    if (!dst) continue;  // scalar state is owned by the spec and cannot have changed
    for (uint64_t b = 0; b < e.bytes; ++b) changed += dst[b] != snap[b];
    if (!h->seam_norestore)  // mutant hook (validation targets only): a restore that restores nothing
      std::memcpy(dst, snap.data(), e.bytes);
  }
  h->restore_changed_bytes = changed;
  h->restored = true;
  return SWG_OK;
}

int32_t swg_advance(swg_handle* h, int32_t until, int32_t* backend) {
  if (!h || !backend) return fail(SWG_ERR_ARG, "swg_advance: null argument");
  std::string dso_err;
  if (!swg::check_single_dso_in_process(&dso_err)) {
    h->advance_status = SWG_ERR_STATE;
    return fail(h, SWG_ERR_STATE, dso_err);
  }
  if (until < SWG_UNTIL_SWEEP || until > SWG_UNTIL_SOLVE) return fail(h, SWG_ERR_ARG, "swg_advance: invalid boundary");
  *backend = SWG_BACKEND_FORTRAN;
  h->backend = SWG_BACKEND_FORTRAN;
  if (h->busy) {
    h->advance_status = SWG_ERR_BUSY;
    return fail(h, SWG_ERR_BUSY, "swg_advance: " + h->reason);
  }
  if (h->gate.gpu_admitted && h->seam_test.empty()) {
    if (!h->transport && !h->m1pos && !h->unstruct && !h->s2) {
      h->advance_status = SWG_ERR_INTERNAL;
      return fail(h, SWG_ERR_INTERNAL, "gate admitted the device path but no slice accepted the solve");
    }
    if (until != SWG_UNTIL_SOLVE) return fail(h, SWG_ERR_ARG, "swg_advance: the admitted slice runs whole solves only");
    if (!spec_live(h->spec)) return fail(h, SWG_ERR_STATE, "swg_advance: host buffers are not bound");
    bool ok = false;
    std::string out_backend, out_why, out_json;
    std::vector<swg::TIterRecord> out_log;
    std::vector<swg::S2PrintSetup> out_setup;
    if (h->transport) {
      swg::TransportOutcome o;
      ok = swg::TransportSession::get().solve(h, h->dispatch, &o);
      out_backend = std::move(o.backend);
      out_why = std::move(o.why);
      out_json = std::move(o.json);
      out_log = std::move(o.log);
    } else if (h->m1pos) {
      swg::M1PosOutcome o;
      ok = swg::M1PosSession::get().solve(h, h->dispatch, &o);
      out_backend = std::move(o.backend);
      out_why = std::move(o.why);
      out_json = std::move(o.json);
      out_log = std::move(o.log);
    } else if (h->unstruct) {
      swg::UnstructOutcome o;
      ok = swg::UnstructSession::get().solve(h, h->dispatch, &o);
      out_backend = std::move(o.backend);
      out_why = std::move(o.why);
      out_json = std::move(o.json);
      out_log = std::move(o.log);
    } else {
      swg::S2Outcome o;
      ok = swg::S2Session::get().solve(h, h->dispatch, &o);
      out_backend = std::move(o.backend);
      out_why = std::move(o.why);
      out_json = std::move(o.json);
      out_log = std::move(o.log);
      out_setup = std::move(o.setup_log);
    }
    h->solve_json = out_json;
    if (ok) {
      h->backend = out_backend == "cuda" ? SWG_BACKEND_CUDA : SWG_BACKEND_CPU;
      *backend = h->backend;
      h->solved = true;
      h->solve_log = std::move(out_log);
      h->setup_log = std::move(out_setup);
      h->advance_status = SWG_OK;
      return SWG_OK;
    }
    // the device path could not complete; the host state is untouched (transactional solve)
    h->reason = out_why;
    // D1 automatic failure capsule emission on abort / uncovered guard (ADR-0002 §5 row 13)
    const std::string fail_cap = env("SWG_FAIL_CAPSULE");
    if (!fail_cap.empty() && spec_live(h->spec)) {
      std::string cap_err;
      if (write_capsule(h, fail_cap, &cap_err)) h->failure_capsule_path = fail_cap;
    }
    if (h->fallback == "none") {
      h->advance_status = SWG_ERR_NO_FALLBACK;
      return fail(h, SWG_ERR_NO_FALLBACK, "device solve abandoned and fallback=none: " + out_why);
    }
    h->advance_status = SWG_CPU_PATH;
    return SWG_CPU_PATH;
  }
  if (!h->seam_test.empty()) {
    // Validation hook (abi/hooks.h; never set in a release target; reported in the run record): simulate
    // device progress that then meets an unvalidated path — perturb the mutable state the host sees;
    // the host must restore it.
    if (!h->has_snapshot) return fail(h, SWG_ERR_STATE, "seam test needs a snapshot before advance");
    if (!spec_live(h->spec)) return fail(h, SWG_ERR_STATE, "swg_advance: host buffers are not bound");
    for (const auto& e : h->spec->entries) {
      if (e.meta.klass != SWG_STATE || !e.data) continue;
      uint8_t* p = static_cast<uint8_t*>(e.data);
      for (uint64_t b = 0; b < e.bytes; b += 97) { p[b] ^= 0x5A; ++h->scribbled_bytes; }
    }
    h->reason = "seam test: unvalidated path met after simulated device progress; " + h->gate.reason;
  }
  if (h->fallback == "none") {
    h->advance_status = SWG_ERR_NO_FALLBACK;
    return fail(h, SWG_ERR_NO_FALLBACK, "no gpu-validated path and fallback=none: " + h->gate.reason);
  }
  h->advance_status = SWG_CPU_PATH;
  return SWG_CPU_PATH;
}

int32_t swg_sync(swg_handle* h, const swg_spec* host, const char* columns, int32_t direction, int64_t* epoch) {
  if (!h || !columns) return fail(SWG_ERR_ARG, "swg_sync: null argument");
  if (!spec_live(host)) return fail(h, SWG_ERR_ARG, "swg_sync: not a live host spec");
  if (direction != SWG_TO_HOST && direction != SWG_FROM_HOST) return fail(h, SWG_ERR_ARG, "swg_sync: invalid direction");
  if (direction == SWG_TO_HOST) {
    if (!h->solved) return fail(h, SWG_ERR_STATE, "swg_sync(to host): the core owns no solve state on the Fortran path");
    if (h->s2 && swg::S2Session::get().owns_srfbeat(h)) {
      // SwanIEMsrfbeat dispatch seam (host/src/swghost.f90 SWGSRFB): exactly Ebig(MDC, NTF, MCGRD), nothing else
      if (std::string(columns) != "SRFB.EBIG")
        return fail(h, SWG_ERR_ARG, "swg_sync(to host): the SRFBEAT stage hands over exactly SRFB.EBIG");
      const SpecEntry* eb = host->find("SRFB.EBIG");
      const auto it_mdc = h->iopt.find("MDC");
      const auto it_mcgrd = h->iopt.find("MCGRD");
      if (!eb || !eb->data || eb->meta.dtype != SWG_F32 || eb->meta.rank != 3 || eb->meta.klass != SWG_STATE ||
          eb->meta.lbound[0] != 1 || eb->meta.lbound[1] != 1 || eb->meta.lbound[2] != 1 || it_mdc == h->iopt.end() ||
          it_mcgrd == h->iopt.end() || eb->meta.shape[0] != it_mdc->second || eb->meta.shape[2] != it_mcgrd->second)
        return fail(h, SWG_ERR_ARG, "swg_sync(to host): SRFB.EBIG of the host spec is not an F32 SWG_STATE array "
                                    "Ebig(MDC, NTF, MCGRD) of the admitted stage");
      std::string err;
      if (!swg::S2Session::get().srfb_to_host(h, static_cast<float*>(eb->data), eb->meta.shape[0], eb->meta.shape[1],
                                              eb->meta.shape[2], &err))
        return fail(h, SWG_ERR_ARG, err);
      h->solved = false;
      h->synced_to_host = true;
      ++h->epoch;
      if (h->state_crc) { h->crc_post = state_crc(host); h->have_crc_post = true; }
      if (epoch) *epoch = h->epoch;
      return SWG_OK;
    }
    if (std::string(columns) != "*") return fail(h, SWG_ERR_ARG, "swg_sync(to host): the transport slice hands over the whole state class");
    const SpecEntry* ac2 = host->find("AC2");
    const SpecEntry* compda = host->find("COMPDA");
    // destination shapes (ADR-0002 row 5): kind, rank, ordered extents and lower bounds of the solve that
    // was admitted — AC2(MDC,MSC,MCGRD), COMPDA(MCGRD,MCMVAR) — checked unconditionally
    auto shaped = [&](const SpecEntry* e, std::initializer_list<const char*> dims) {
      if (!e || !e->data || e->meta.dtype != SWG_F32 || e->meta.rank != static_cast<int32_t>(dims.size())) return false;
      int32_t i = 0;
      for (const char* d : dims) {
        const auto it = h->iopt.find(d);
        if (it == h->iopt.end() || e->meta.shape[i] != it->second || e->meta.lbound[i] != 1) return false;
        ++i;
      }
      return true;
    };
    if (!shaped(ac2, {"MDC", "MSC", "MCGRD"}) || !shaped(compda, {"MCGRD", "MCMVAR"}))
      return fail(h, SWG_ERR_ARG, "swg_sync(to host): the host spec's AC2/COMPDA do not have the shapes AC2(MDC,MSC,MCGRD), "
                                  "COMPDA(MCGRD,MCMVAR) of the admitted solve");
    // destination state class and column mapping (second-pass critic, finding E): the solved state is
    // materialised with the mapping of the admitted solve, so the destination must DECLARE the same one —
    // dimensions and every COMPDA column index of the slice, by value. A map that differs or is not
    // declared is refused before anything is written; the solve result stays for a valid sync.
    if (ac2->meta.klass != SWG_STATE || compda->meta.klass != SWG_STATE)
      return fail(h, SWG_ERR_ARG, "swg_sync(to host): AC2/COMPDA of the host spec are not in the SWG_STATE class");
    const std::vector<const char*>& map_names =
        h->m1pos ? swg::m1pos_state_map_names()
                 : (h->unstruct ? swg::unstruct_state_map_names()
                                : (h->s2 ? swg::s2_state_map_names() : swg::transport_state_map_names()));
    for (const char* name : map_names) {
      const SpecEntry* e = host->find(name);
      const auto admitted = h->iopt.find(name);
      int32_t v = 0;
      const bool declared = e && e->meta.rank == 0 && e->meta.dtype == SWG_I32 && e->owned.size() == 4;
      if (declared) std::memcpy(&v, e->owned.data(), 4);
      if (!declared || admitted == h->iopt.end() || v != admitted->second)
        return fail(h, SWG_ERR_ARG, std::string("swg_sync(to host): the host spec's state mapping differs from the admitted solve: ") + name +
                                        (declared ? " = " + std::to_string(v) : std::string(" is not declared")) + ", admitted solve " +
                                        (admitted == h->iopt.end() ? std::string("has none") : std::to_string(admitted->second)));
    }
    std::string err;
    const bool synced = h->m1pos
                            ? swg::M1PosSession::get().to_host(h, static_cast<float*>(ac2->data), static_cast<float*>(compda->data), &err)
                            : (h->unstruct
                                   ? swg::UnstructSession::get().to_host(h, static_cast<float*>(ac2->data), static_cast<float*>(compda->data), &err)
                                   : (h->s2 ? swg::S2Session::get().to_host(h, static_cast<float*>(ac2->data), static_cast<float*>(compda->data), &err)
                                            : swg::TransportSession::get().to_host(h, static_cast<float*>(ac2->data), static_cast<float*>(compda->data), &err)));
    if (!synced) return fail(h, SWG_ERR_INTERNAL, err);
    h->solved = false;
    h->synced_to_host = true;
    ++h->epoch;
    if (h->state_crc) { h->crc_post = state_crc(host); h->have_crc_post = true; }
    if (epoch) *epoch = h->epoch;
    return SWG_OK;
  }
  // FROM_HOST: the host solved and hands the named state columns back; the core records the epoch.
  const std::string cols(columns);
  size_t n = 0;
  if (cols == "*") {
    for (const auto& e : host->entries) n += e.meta.klass == SWG_STATE;
  } else {
    size_t pos = 0;
    while (pos <= cols.size()) {
      const size_t comma = cols.find(',', pos);
      const std::string name = cols.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      const SpecEntry* e = host->find(name);
      if (!e || e->meta.klass != SWG_STATE) return fail(h, SWG_ERR_ARG, "swg_sync: '" + name + "' is not a state column of the host spec");
      ++n;
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  if (n == 0) return fail(h, SWG_ERR_ARG, "swg_sync: no state column selected");
  ++h->epoch;
  h->synced_from_host = true;
  if (h->state_crc) { h->crc_post = state_crc(host); h->have_crc_post = true; }
  if (epoch) *epoch = h->epoch;
  return SWG_OK;
}

int32_t swg_solve_iterations(const swg_handle* h) { return h ? static_cast<int32_t>(h->solve_log.size()) : 0; }

int32_t swg_solve_iteration(const swg_handle* h, int32_t iter, float* accur) {
  if (!h || !accur || iter < 1 || iter > static_cast<int32_t>(h->solve_log.size())) return SWG_ERR_ARG;
  *accur = h->solve_log[static_cast<size_t>(iter - 1)].accur;
  return SWG_OK;
}

int32_t swg_solve_setup(const swg_handle* h, int32_t iter, int32_t* ran, int32_t* nit, int32_t* iconv, int32_t* iamout,
                        float* resm0, float* resm, float* reps) {
  if (!h || !ran || !nit || !iconv || !iamout || !resm0 || !resm || !reps || iter < 1 ||
      iter > static_cast<int32_t>(h->solve_log.size())) {
    return SWG_ERR_ARG;
  }
  *ran = 0;
  *nit = 0;
  *iconv = 0;
  *iamout = 0;
  *resm0 = 0.f;
  *resm = 0.f;
  *reps = 0.f;
  if (h->setup_log.size() == h->solve_log.size()) {
    const swg::S2PrintSetup& s = h->setup_log[static_cast<size_t>(iter - 1)];
    if (s.ran != 0) {
      *ran = 1;
      *nit = s.it;
      *iconv = s.iconv;
      *iamout = s.iamout;
      *resm0 = s.resm0;
      *resm = s.resm;
      *reps = s.reps;
    }
  }
  return SWG_OK;
}

int32_t swg_reason(const swg_handle* h, char* buf, int32_t len) {
  if (!h || !buf || len < 1) return SWG_ERR_ARG;
  const std::string& s = h->error.empty() ? h->reason : h->error;
  const size_t n = s.size() < static_cast<size_t>(len - 1) ? s.size() : static_cast<size_t>(len - 1);
  std::memcpy(buf, s.data(), n);
  buf[n] = '\0';
  return SWG_OK;
}

int32_t swg_destroy(swg_handle* h) {
  if (!h) return fail(SWG_ERR_ARG, "swg_destroy: null handle");
  write_run_record(h);
  {
    std::lock_guard<std::mutex> active_lock(g_active_mutex);
    swg::TransportSession::get().release(h);
    swg::M1PosSession::get().release(h);
    swg::UnstructSession::get().release(h);
    swg::S2Session::get().release(h);
    if (g_active_owner == h) g_active_owner = nullptr;
  }
  delete h;
  return SWG_OK;
}

}  // extern "C"
