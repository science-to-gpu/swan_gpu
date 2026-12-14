// Unit tests for Stage-21 persistent multi-hour coastal batch helpers and serve ops (lane m2-stage21-serve).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#include "nest/json.h"
#include "nest/nest_bnd.h"
#include "nest/nest_in.h"
#include "nest/p4_batch.h"
#include "nest/serve.h"
#include "nest/stage21_batch.h"

namespace {

int g_fail = 0;
void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

uint32_t bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

void test_wlev() {
  using namespace swg::nest;
  const int32_t mcgrd = 6, mcmvar = 5;
  std::vector<float> bot = {-999.f, 0.2f, 1.5f, 5.25f, 12.75f, 0.01f};
  std::vector<float> compda(static_cast<size_t>(mcgrd * mcmvar), 0.f);
  // Slot 0 sentinel in JDP1(col 2), JDP2(col 3), JDP3(col 4)
  compda[1 * mcgrd + 0] = -99.f;
  compda[2 * mcgrd + 0] = -99.f;
  compda[3 * mcgrd + 0] = -99.f;

  std::string e = stage21_apply_wlev(bot.data(), mcgrd, 0.85f, 2, 3, 4, compda.data());
  check(e.empty(), "wlev positive apply succeeds");
  check(bits(compda[1 * mcgrd + 0]) == bits(-99.f), "wlev preserves JDP1 slot 0");
  check(bits(compda[2 * mcgrd + 0]) == bits(-99.f), "wlev preserves JDP2 slot 0");
  check(bits(compda[3 * mcgrd + 0]) == bits(-99.f), "wlev preserves JDP3 slot 0");
  for (int32_t k = 1; k < mcgrd; ++k) {
    const size_t uk = static_cast<size_t>(k);
    const size_t unp = static_cast<size_t>(mcgrd);
    const float exp_v = bot[uk] + 0.85f;
    check(bits(compda[1 * unp + uk]) == bits(exp_v), "JDP1 exact bitwise match");
    check(bits(compda[2 * unp + uk]) == bits(exp_v), "JDP2 exact bitwise match");
    check(bits(compda[3 * unp + uk]) == bits(exp_v), "JDP3 exact bitwise match");
  }

  // Negative tide with jdp1 = 1, jdp3 = 1 (unused dummy column 1 must stay untouched)
  compda[0 * mcgrd + 2] = 42.f;
  e = stage21_apply_wlev(bot.data(), mcgrd, -0.5f, 1, 3, 1, compda.data());
  check(e.empty(), "wlev negative apply succeeds");
  check(bits(compda[0 * mcgrd + 2]) == bits(42.f), "wlev does not touch dummy column 1");
  check(bits(compda[2 * mcgrd + 2]) == bits(1.0f), "wlev negative updates JDP2");

  // Non-finite refusals
  check(!stage21_apply_wlev(bot.data(), mcgrd, std::numeric_limits<float>::quiet_NaN(), 2, 3, 4, compda.data()).empty(),
        "wlev NaN refused");
  check(!stage21_apply_wlev(bot.data(), mcgrd, std::numeric_limits<float>::infinity(), 2, 3, 4, compda.data()).empty(),
        "wlev +Inf refused");
  check(!stage21_apply_wlev(bot.data(), mcgrd, -std::numeric_limits<float>::infinity(), 2, 3, 4, compda.data()).empty(),
        "wlev -Inf refused");
  std::vector<float> big_bot = {0.f, 3.0e38f, 1.f, 1.f, 1.f, 1.f};
  check(!stage21_apply_wlev(big_bot.data(), mcgrd, 3.0e38f, 2, 3, 4, compda.data()).empty(), "wlev overflow to Inf refused");
}

void test_wind() {
  using namespace swg::nest;
  // 3x2 regular grid with 1 land point (k=1) and 5 computational points (k=2..6 -> mcgrd=6)
  const int32_t mxc = 3, myc = 2, mcgrd = 6;
  const int32_t kgrpnt[6] = {1, 2, 3, 4, 5, 6};  // ix + iy*mxc
  const float grid_f[12] = {
      0.f,  1.5f, -2.5f, 3.0f, -4.0f, 5.25f,  // u[MYC][MXC]
      0.f, -0.5f,  1.25f, 2.0f, 3.5f, -1.75f  // v[MYC][MXC]
  };
  const float mcgrd_f[12] = {
      99.f,  1.5f, -2.5f, 3.0f, -4.0f, 5.25f,  // wx[MCGRD] (slot 0 replaced by base)
      99.f, -0.5f,  1.25f, 2.0f, 3.5f, -1.75f  // wy[MCGRD]
  };
  std::vector<float> wx_g, wy_g, wx_m, wy_m;
  std::string eg = stage21_unpack_wind(Stage21WindFormat::kGrid, reinterpret_cast<const uint8_t*>(grid_f), sizeof(grid_f),
                                       mxc, myc, mcgrd, kgrpnt, -7.f, -8.f, &wx_g, &wy_g);
  std::string em = stage21_unpack_wind(Stage21WindFormat::kMcgrd, reinterpret_cast<const uint8_t*>(mcgrd_f), sizeof(mcgrd_f),
                                       mxc, myc, mcgrd, kgrpnt, -7.f, -8.f, &wx_m, &wy_m);
  check(eg.empty(), "wind grid unpack ok");
  check(em.empty(), "wind mcgrd unpack ok");
  check(wx_g == wx_m && wy_g == wy_m, "wind grid and mcgrd unpack match bitwise");
  check(bits(wx_g[0]) == bits(-7.f) && bits(wy_g[0]) == bits(-8.f), "wind preserves base slot 0");

  // Size mismatch & non-finite refusals
  check(!stage21_unpack_wind(Stage21WindFormat::kMcgrd, reinterpret_cast<const uint8_t*>(mcgrd_f), sizeof(mcgrd_f) - 4,
                             mxc, myc, mcgrd, kgrpnt, 0.f, 0.f, &wx_m, &wy_m)
             .empty(),
        "wind mcgrd short buffer refused");
  float bad_f[12];
  std::memcpy(bad_f, grid_f, sizeof(grid_f));
  bad_f[7] = std::numeric_limits<float>::quiet_NaN();
  check(!stage21_unpack_wind(Stage21WindFormat::kGrid, reinterpret_cast<const uint8_t*>(bad_f), sizeof(bad_f),
                             mxc, myc, mcgrd, kgrpnt, 0.f, 0.f, &wx_g, &wy_g)
             .empty(),
        "wind NaN refused");
  bad_f[7] = std::numeric_limits<float>::infinity();
  check(!stage21_unpack_wind(Stage21WindFormat::kMcgrd, reinterpret_cast<const uint8_t*>(bad_f), sizeof(bad_f),
                             mxc, myc, mcgrd, kgrpnt, 0.f, 0.f, &wx_m, &wy_m)
             .empty(),
        "wind Inf refused");

  // Write to COMPDA JWX2/JWY2/JWX3/JWY3
  std::vector<float> compda(static_cast<size_t>(mcgrd * 6), 0.f);
  stage21_write_wind_compda(wx_m.data(), wy_m.data(), mcgrd, 2, 3, 4, 5, compda.data());
  for (int32_t k = 0; k < mcgrd; ++k) {
    const size_t uk = static_cast<size_t>(k);
    const size_t unp = static_cast<size_t>(mcgrd);
    check(bits(compda[1 * unp + uk]) == bits(wx_m[uk]), "JWX2 written");
    check(bits(compda[2 * unp + uk]) == bits(wy_m[uk]), "JWY2 written");
    check(bits(compda[3 * unp + uk]) == bits(wx_m[uk]), "JWX3 mirrored");
    check(bits(compda[4 * unp + uk]) == bits(wy_m[uk]), "JWY3 mirrored");
  }
}

void test_spc_and_snexti() {
  using namespace swg::nest;
  // Build a valid 3-location NestBnd and split it into 3 single-location ASCII .spc files (BOUNDSPEC style)
  const int32_t msc = 4, mdc = 6, mcgrd = 8, mcmvar = 4;
  const float pi = 3.14159265f;
  const float spcsig[4] = {2.f * pi * 0.05f, 2.f * pi * 0.10f, 2.f * pi * 0.20f, 2.f * pi * 0.40f};
  float spcdir[6 * 6] = {};
  for (int32_t id = 0; id < mdc; ++id) {
    const float th = static_cast<float>(id) * (2.f * pi / static_cast<float>(mdc));
    spcdir[0 * mdc + id] = th;
    spcdir[1 * mdc + id] = std::cos(th);
    spcdir[2 * mdc + id] = std::sin(th);
  }
  const int32_t kgrpnt[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  const float xc[8] = {0, 1, 2, 3, 0, 1, 2, 3};
  const float yc[8] = {0, 0, 0, 0, 1, 1, 1, 1};
  NestInGrid ng{};
  ng.mxc = 4;
  ng.myc = 2;
  ng.mcgrd = mcgrd;
  ng.mdc = mdc;
  ng.msc = msc;
  ng.kspher = 0;
  ng.fulcir = 1;
  ng.jhsibc = 3;
  ng.pi = pi;
  ng.rho = 1025.f;
  ng.grav = 9.81f;
  ng.ddir = 2.f * pi / static_cast<float>(mdc);
  ng.frintf = std::log(spcsig[3] / spcsig[0]) / 3.f;
  ng.dnorth = 90.f;
  ng.pwtail1 = 4.f;
  ng.kgrpnt = kgrpnt;
  ng.xcgrid = xc;
  ng.ycgrid = yc;
  ng.spcsig = spcsig;
  ng.spcdir = spcdir;

  NestBnd multi;
  multi.resize(3, msc, mdc);
  multi.coord_kind = kLocations;
  multi.freq_kind = kRFreq;
  multi.dir_kind = kNDir;
  multi.quant_kind = kVaDens;
  multi.exc_value = -99.f;
  for (int32_t i = 0; i < 3; ++i) {
    multi.xy[2 * static_cast<size_t>(i)] = static_cast<double>(i);
    multi.xy[2 * static_cast<size_t>(i) + 1] = 0.0;
    multi.status[static_cast<size_t>(i)] = kFactor;
    multi.rfac[static_cast<size_t>(i)] = 1.0e-4f * static_cast<float>(i + 1);
    e8_digits(multi.rfac[static_cast<size_t>(i)], &multi.fac_digits[static_cast<size_t>(i)], &multi.fac_e10[static_cast<size_t>(i)]);
    for (int32_t k = 0; k < msc * mdc; ++k)
      multi.values[static_cast<size_t>(i * msc * mdc + k)] = static_cast<float>((i + 1) * (k + 1));
  }
  for (int32_t is = 0; is < msc; ++is) multi.freq_hz[static_cast<size_t>(is)] = spcsig[is] / (2.f * pi);
  for (int32_t id = 0; id < mdc; ++id) multi.dir_deg[static_cast<size_t>(id)] = 30.f + 60.f * static_cast<float>(id);

  std::string multi_txt;
  check(write_ascii(multi, &multi_txt).empty(), "write multi-loc ascii");

  std::vector<std::string> single_txts(3);
  for (int32_t i = 0; i < 3; ++i) {
    NestBnd one;
    one.resize(1, msc, mdc);
    one.coord_kind = multi.coord_kind;
    one.freq_kind = multi.freq_kind;
    one.dir_kind = multi.dir_kind;
    one.quant_kind = multi.quant_kind;
    one.exc_value = multi.exc_value;
    one.xy = {multi.xy[2 * static_cast<size_t>(i)], multi.xy[2 * static_cast<size_t>(i) + 1]};
    one.freq_hz = multi.freq_hz;
    one.dir_deg = multi.dir_deg;
    one.status[0] = multi.status[static_cast<size_t>(i)];
    one.rfac[0] = multi.rfac[static_cast<size_t>(i)];
    one.fac_digits[0] = multi.fac_digits[static_cast<size_t>(i)];
    one.fac_e10[0] = multi.fac_e10[static_cast<size_t>(i)];
    one.values.assign(multi.values.begin() + i * msc * mdc, multi.values.begin() + (i + 1) * msc * mdc);
    check(write_ascii(one, &single_txts[static_cast<size_t>(i)]).empty(), "write single-loc ascii");
  }

  std::vector<float> bs_multi, bs_split;
  Stage21BndCoords c_multi, c_split;
  NestBnd parsed_single;
  check(stage21_parse_spc_files(ng, {multi_txt}, 3, &bs_multi, &c_multi, &parsed_single).empty(),
        "parse 1 multi-loc spc");
  check(stage21_parse_spc_files(ng, single_txts, 3, &bs_split, &c_split).empty(),
        "parse 3 single-loc spcs (BOUNDSPEC style)");
  check(bs_multi == bs_split, "multi-file BOUNDSPEC parse matches multi-loc file bitwise");
  check(c_multi == c_split && c_multi.xy.size() == 6, "parsed boundary coords match between multi and split");

  // Reordered spc files yield different Stage21BndCoords
  Stage21BndCoords c_reord;
  std::vector<float> bs_reord;
  check(stage21_parse_spc_files(ng, {single_txts[1], single_txts[0], single_txts[2]}, 3, &bs_reord, &c_reord).empty(),
        "reordered split parses individually");
  check(c_reord != c_split, "reordered split coords differ from original coords");

  // KSPHER vs coord_kind mismatch refused
  NestInGrid ng_sph = ng;
  ng_sph.kspher = 1;
  check(!stage21_parse_spc_files(ng_sph, {multi_txt}, 3, &bs_reord).empty(), "LOCATIONS refused when KSPHER==1");

  // SWBCPT BOUNDNEST1 BGRIDP verification: matching vs reordered locations
  {
    std::vector<int32_t> bn_bg;
    check(swbcpt_bgridp(ng, parsed_single, true, &bn_bg).empty(), "swbcpt_bgridp on synthetic grid");
    const int32_t nb = static_cast<int32_t>(bn_bg.size() / 6);
    check(stage21_check_boundnest_bgridp(ng, parsed_single, bn_bg.data(), nb).empty(),
          "stage21_check_boundnest_bgridp accepts matching BOUNDNEST1");
    NestBnd reord_b = parsed_single;
    std::swap(reord_b.xy[0], reord_b.xy[4]);
    std::swap(reord_b.xy[1], reord_b.xy[5]);
    check(!stage21_check_boundnest_bgridp(ng, reord_b, bn_bg.data(), nb).empty(),
          "stage21_check_boundnest_bgridp refuses reordered BOUNDNEST1");
  }

  // Mismatched n_spc refusals
  check(!stage21_parse_spc_files(ng, {single_txts[0], single_txts[1]}, 3, &bs_split).empty(), "too few spcs refused");
  check(!stage21_parse_spc_files(ng, single_txts, 2, &bs_split).empty(), "too many spcs refused");
  check(!stage21_parse_spc_files(ng, {}, 3, &bs_split).empty(), "empty spc list refused");

  // SNEXTI bit-identity vs apply_nest_bnd
  const int32_t bgridp[18] = {
      2, 1, 1000, 1,    0, 2,
      3, 1,  400, 1,  600, 2,
      4, 1,  250, 2,  750, 3,
  };
  std::vector<float> ac2_a(static_cast<size_t>(mcgrd * msc * mdc), 0.f), ac2_b(ac2_a);
  std::vector<float> cd_a(static_cast<size_t>(mcgrd * mcmvar), 0.f), cd_b(cd_a);
  int32_t nw_a = 0, nw_b = 0;
  check(apply_nest_bnd(ng, multi, true, bgridp, 3, ac2_a.data(), cd_a.data(), &nw_a).empty(), "apply_nest_bnd ok");
  check(stage21_apply_bspecs_bgridp(ng, bs_split.data(), 3, bgridp, 3, ac2_b.data(), cd_b.data(), &nw_b).empty(),
        "stage21_apply_bspecs_bgridp ok");
  check(nw_a == 3 && nw_b == 3, "boundary point count == 3");
  check(ac2_a == ac2_b && cd_a == cd_b, "stage21 SNEXTI matches apply_nest_bnd bit-for-bit");
  check(cd_b[2 * mcgrd + 2] > 0.f, "JHSIBC populated at boundary point");

  // Sparse boundary SNEXTI bit-identity vs dense
  std::vector<int32_t> sp_k0;
  std::vector<float> sp_vals;
  std::vector<float> cd_s(static_cast<size_t>(mcgrd * mcmvar), 0.f);
  int32_t nw_s = 0;
  check(stage21_apply_bspecs_bgridp_sparse(ng, bs_split.data(), 3, bgridp, 3, cd_s.data(), &sp_k0, &sp_vals, &nw_s).empty(),
        "sparse SNEXTI ok");
  check(nw_s == 3 && sp_k0.size() == 3, "sparse SNEXTI deduplicated count == 3");
  std::vector<float> ac2_s(static_cast<size_t>(mcgrd * msc * mdc), 0.f);
  for (size_t u = 0; u < sp_k0.size(); ++u) {
    std::memcpy(ac2_s.data() + static_cast<size_t>(sp_k0[u]) * static_cast<size_t>(msc * mdc),
                sp_vals.data() + u * static_cast<size_t>(msc * mdc),
                static_cast<size_t>(msc * mdc) * sizeof(float));
  }
  check(ac2_s == ac2_b && cd_s == cd_b, "sparse SNEXTI matches dense bit-for-bit");
  check(stage21_ac2_interior_is_zero(ac2_s.data(), mcgrd, msc * mdc, bgridp, 3), "cold-start interior zero detected");
  ac2_s[static_cast<size_t>(5) * static_cast<size_t>(msc * mdc)] = 1.0f;
  check(!stage21_ac2_interior_is_zero(ac2_s.data(), mcgrd, msc * mdc, bgridp, 3), "non-zero interior detected");

  // #27 dried coastal endpoint: slot 3 (0-based 2) inactive in KGRPNT_h -> entry skipped (== SWAN BGRIDP without it)
  {
    std::vector<uint8_t> on(static_cast<size_t>(mcgrd), 1);
    on[0] = 0;
    on[2] = 0;
    const int32_t bg_wo[12] = {2, 1, 1000, 1, 0, 2, 4, 1, 250, 2, 750, 3};  // SWBCPT list without the endpoint
    std::vector<float> ac2_m(static_cast<size_t>(mcgrd * msc * mdc), 0.f), ac2_r(ac2_m);
    std::vector<float> cd_m(static_cast<size_t>(mcgrd * mcmvar), 0.f), cd_r(cd_m);
    int32_t nw_m = 0, nsk_m = -1, nw_r = 0;
    check(stage21_apply_bspecs_bgridp(ng, bs_split.data(), 3, bgridp, 3, ac2_m.data(), cd_m.data(), &nw_m, on.data(),
                                      &nsk_m).empty() &&
              stage21_apply_bspecs_bgridp(ng, bs_split.data(), 3, bg_wo, 2, ac2_r.data(), cd_r.data(), &nw_r).empty(),
          "masked-endpoint SNEXTI ok");
    check(nw_m == 2 && nsk_m == 1 && ac2_m == ac2_r && cd_m == cd_r,
          "masked BGRIDP endpoint skipped: bit-identical to SWBCPT list without it (dense)");
    std::vector<int32_t> k0m;
    std::vector<float> vm;
    std::vector<float> cd_ms(static_cast<size_t>(mcgrd * mcmvar), 0.f);
    int32_t nws = 0, nsks = -1;
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 3
    const bool sp_ok = stage21_apply_bspecs_bgridp_sparse(ng, bs_split.data(), 3, bgridp, 3, cd_ms.data(), &k0m, &vm,
                                                           &nws, nullptr, on.data(), &nsks).empty();
#else
    const bool sp_ok = stage21_apply_bspecs_bgridp_sparse(ng, bs_split.data(), 3, bgridp, 3, cd_ms.data(), &k0m, &vm,
                                                           &nws, on.data(), &nsks).empty();
#endif
    bool none_on_masked = true;
    for (int32_t k : k0m) none_on_masked = none_on_masked && on[static_cast<size_t>(k)];
    check(sp_ok && nws == 2 && nsks == 1 && k0m.size() == 2 && none_on_masked && cd_ms == cd_r,
          "masked BGRIDP endpoint skipped (sparse): no AC2 scatter to masked slot");
  }
}

void test_tiling_and_defaults() {
  using namespace swg::nest;
  std::vector<float> wlevs = {0.0f, 0.5f, -0.0f, 0.5f, 0.5f, -0.25f, 0.0f, 0.5f};
  std::vector<Stage21TilePlan> tiles;
  int32_t ngroups = 0;
  stage21_plan_tiles(wlevs, 3, true, &tiles, &ngroups);
  check(ngroups == 3, "grouped: 3 distinct WLEV groups (-0.0 merged with +0.0)");
  // Group 0.0: [0,2,6] (1 tile of 3); Group 0.5: [1,3,4,7] (tile of 3 + tile of 1); Group -0.25: [5] (1 tile of 1)
  check(tiles.size() == 4, "grouped: 4 tiles with max_tile=3");
  check(tiles[0].hour_indices == std::vector<int32_t>({0, 2, 6}), "tile 0 = [0,2,6]");
  check(tiles[1].hour_indices == std::vector<int32_t>({1, 3, 4}), "tile 1 = [1,3,4]");
  check(tiles[2].hour_indices == std::vector<int32_t>({7}), "tile 2 = [7]");
  check(tiles[3].hour_indices == std::vector<int32_t>({5}), "tile 3 = [5]");

  stage21_plan_tiles(wlevs, 3, false, &tiles, &ngroups);
  check(ngroups == 3, "ungrouped: still 3 distinct WLEVs");
  check(tiles.size() == wlevs.size(), "ungrouped: 1 tile per hour");
  for (size_t i = 0; i < wlevs.size(); ++i)
    check(tiles[i].hour_indices == std::vector<int32_t>({static_cast<int32_t>(i)}), "ungrouped order preserved");

  const auto q_no = stage21_default_qty(false, true);
  const auto q_yes = stage21_default_qty(true, true);
  const auto q_nobrk = stage21_default_qty(false, false);
  const auto q_nobrk_ds = stage21_default_qty(true, false);
  check(q_no.size() == 7 && q_yes.size() == 8 && q_yes.back() == "DISSURF", "default qty 7 vs 8 with DISSURF");
  check(q_nobrk.size() == 6 && q_nobrk_ds.size() == 7 && q_nobrk_ds.back() == "DISSURF",
        "default qty omits QB when ISURF == 0 (A1)");
  for (const std::string& k : q_nobrk) check(k != "QB", "ISURF==0 default qty contains no QB");
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT != 0
  check(false, "unit test must link release swgnest without Stage-21 mutants");
#endif
}

void test_serve_refusals() {
  using namespace swg::nest;
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("swg_test_s21_" + std::to_string(static_cast<unsigned long long>(::getpid())));
  fs::create_directories(tmp);
  ServeOptions opt;
  opt.backend = "cpu";
  opt.allow_roots = {tmp.string()};
  Server srv(opt);
  check(srv.init().empty(), "server cpu init ok");

  auto call = [&](const std::string& req) {
    JVal j;
    const std::string resp = srv.handle(req);
    check(parse_json(resp, &j).empty(), "server reply valid json");
    return j;
  };

  {
    JVal j = call(R"({"op":"stats"})");
    check(j.get("ok") && j.get("ok")->b, "stats ok");
    check(j.get("stage21_basins") && j.get("stage21_basins")->n == 0.0, "stats reports stage21_basins=0");
  }
  {
    JVal j = call(R"({"op":"hello"})");
    check(j.get("ok") && j.get("ok")->b, "hello ok");
    check(j.get("stage21_mutant") == nullptr, "release hello has no stage21_mutant key");
  }
  {
    JVal j = call(R"({"op":"load_stage21","name":"b0","capsule":"/etc/passwd"})");
    check(j.get("ok") && !j.get("ok")->b, "outside allow-root capsule refused");
  }
  {
    JVal j = call(R"({"op":"load_stage21","name":"b0","capsule":"/tmp/x","bogus":1})");
    check(j.get("ok") && !j.get("ok")->b, "unknown key on load_stage21 refused");
  }
  {
    JVal j = call(R"({"op":"run_stage21","name":"missing","hours":[]})");
    check(j.get("ok") && !j.get("ok")->b, "unknown basin on run_stage21 refused");
  }
  {
    JVal j = call(R"({"op":"unload_stage21","name":"missing"})");
    check(j.get("ok") && !j.get("ok")->b, "unknown basin on unload_stage21 refused");
  }
  {
    JVal j = call(R"({"op":"unload_stage21","name":"missing","extra":true})");
    check(j.get("ok") && !j.get("ok")->b, "unknown key on unload_stage21 refused");
  }
  {
    // R2 A3: a nested payload object ({path, bytes, crc32}: wet_mask / bottom / binary) must refuse smuggled "op"/"id"
    const fs::path pf = tmp / "payload.bin";
    {
      std::FILE* f = std::fopen(pf.c_str(), "wb");
      check(f != nullptr, "payload file created");
      if (f) {
        const char b[4] = {1, 2, 3, 4};
        std::fwrite(b, 1, 4, f);
        std::fclose(f);
      }
    }
    for (const char* smuggled : {R"("op":"smuggled")", R"("id":7)"}) {
      const std::string req = std::string(R"({"op":"ingest","name":"nb","binary":{"path":")") + pf.string() +
                              R"(","bytes":4,"crc32":"b63cfbcd",)" + smuggled + "}}";
      JVal j = call(req);
      const JVal* err = j.get("error");
      check(j.get("ok") && !j.get("ok")->b && err && err->t == JVal::kStr &&
                err->s.find("payload: unknown key") != std::string::npos,
            "nested payload refuses smuggled op/id (payload: unknown key)");
    }
  }

  fs::remove_all(tmp);
}


// Oracle fixture: pinned serial SWAN 41.51 (bbd80445) CGBOUN removals ("Point with index (ix,iy) was removed", PRINT
// order) for 6 crafted masks (1-D tips, WNP==3 corners, border cells, multi-component pockets, isolated cells,
// diagonal links) + 72 random masks (5..18 x 4..16, p_land 0.1..0.5, seed 20261209). Mask string: [MYC][MXC] ix fastest.
struct CgCase {
  const char* name;
  int32_t mx, my;
  const char* mask;
  const char* removed;  // "ix,iy ix,iy ..." 1-based, SWAN PRINT order
};
const CgCase kCgOracle[] = {
    {"tip1d", 10, 7, "1111111111111111111111111000001111110000111110000011111111111111111111", "6,4"},
    {"wnp3corner", 8, 7, "11111111111111111110011111101111111111111101111111111111", "3,7"},
    {"border_tips", 9, 7, "101010101111111111111111111111111110111111111101111111110111111", "1,1 3,1 5,1 7,1 1,6 1,7 2,7 9,1"},
    {"pockets", 10, 7, "1111001111111100111100000000001110101110111000111011110111101101110111", "4,6 4,7 5,4 5,7 6,6 6,7 10,7"},
    {"isolated", 7, 7, "1011111000111101011110001111111111111101111111111", "1,1 2,3 3,1 4,7"},
    {"diag", 7, 6, "111111111110011110101110110110111011111111", "1,5 1,6 2,6 5,1 5,3 6,1 6,6 7,1 7,2 7,3 7,4 7,5 7,6"},
    {"rnd00", 9, 16, "111111100110000110111111111100010000111110111110101111001101110110111110101000101100111111110111111111111100001111111110010110111111111111010011", "1,4 1,8 1,9 1,10 2,8 3,1 3,3 3,5 3,7 3,9 7,9 4,1 4,3 4,5 4,6 4,7 4,8 4,15 5,1 5,3 5,4 5,5 5,8 5,14 5,15 5,16 6,1 6,3 6,15 7,1 9,3 9,9 9,13"},
    {"rnd01", 16, 9, "111111001111000110011010110100010101011101001010111000000010000111001101001000001111001001110010000011110111111011101000101111000011011110010010", "1,1 1,2 2,3 3,4 1,8 2,1 2,8 3,1 3,6 3,8 3,9 4,3 4,6 4,9 5,5 5,7 5,8 6,1 6,3 6,5 6,7 6,9 7,2 7,3 7,6 7,7 7,9 8,3 8,5 8,7 8,9 9,8 9,9 10,3 11,5 12,9 11,1 11,4 12,1 12,2 13,3 15,3 15,6 15,7 15,9 16,1 16,2 16,4"},
    {"rnd02", 7, 6, "111111011111101110110111011111001101101111", "7,4 4,6 7,6"},
    {"rnd03", 10, 5, "11111011111111111111110111101111111111111111111111", ""},
    {"rnd04", 17, 11, "1111111101111111111111111011100111111010111111101011111111001111001101110011110111111111011111110110111110111111101101111111110101111011111001111101101111111111101111111111110111111010110", "5,3 4,8 5,4 9,8 5,10 6,4 7,4 9,3 9,9 9,11 14,10 13,11 10,9 11,8 13,1 14,1 15,3 15,5 17,3"},
    {"rnd05", 13, 5, "11110111110111101111111101111111101110111100111001011011011111000", "1,5 3,1 3,5 4,1 4,5 9,5 10,5 11,4 12,1 13,1 13,2 13,3 13,4"},
    {"rnd06", 7, 13, "1101110011111010100001111100010110111100110010101110111011110111100111111111111100100110010", "1,1 1,3 1,4 1,6 3,9 2,1 2,2 2,4 2,5 2,6 3,2 3,3 3,4 3,6 3,7 4,8 4,9 4,11 5,7 5,8 6,12 6,6 6,8 6,13 7,5 7,6 7,7"},
    {"rnd07", 11, 15, "111011001110001100010000100110110110100101011111010110011110011111011111111101101111000111101111011110000101110101101111111100111111001100111000000100111110010111001", "1,1 3,9 1,12 1,15 2,1 2,11 2,12 3,1 3,3 3,12 3,13 4,2 4,4 4,11 4,13 4,15 5,1 5,2 5,11 5,14 6,1 6,3 6,5 6,12 6,15 7,3 7,4 7,10 7,15 8,9 8,15 9,1 9,2 9,3 9,4 10,1 10,3 10,14 11,1 11,4 11,6 11,8 11,14 11,15"},
    {"rnd08", 6, 6, "011111111011110111011110111111011100", "1,5 4,1 6,5"},
    {"rnd09", 14, 10, "10011110101111101011101110111101111111111111011110111110111110111111111111110111100111111011111111101111101111011111111111110100111001111111", "1,1 1,2 8,3 6,6 2,9 1,8 1,9 3,2 4,1 7,5 7,7 9,1 11,1 12,1 13,7 13,10 14,5 14,6 14,7 14,8 14,9 14,10"},
    {"rnd10", 18, 14, "111100111110101111111111000000111011010110001011100111101111001001111111111100011101101110101111110111111111011101001011111001101101000110110111111110011111111001101000010110111101111011101101001011111111111111111110110001110010111000110111011011000111", "5,6 3,10 2,9 2,7 2,5 1,4 1,5 1,6 1,8 1,9 1,10 2,3 4,12 4,14 5,9 5,14 6,2 6,4 6,6 6,7 6,8 6,14 7,1 7,6 8,1 8,5 8,6 8,9 8,10 8,14 9,1 9,3 9,4 9,5 9,7 9,9 9,14 10,1 10,5 10,6 12,9 11,1 11,3 14,4 11,12 11,13 11,14 12,11 12,12 12,14 13,1 13,2 15,11 16,12 14,2 15,1 15,2 16,1 16,8 16,10 16,14 17,8 17,11 17,12 17,14 18,6 18,7 18,8 18,9 18,10 18,11 18,14"},
    {"rnd11", 11, 7, "11100000111100011011101000011000111011101110111111111100011101111111110110100", "1,1 1,2 1,3 1,7 2,1 2,7 3,1 5,2 6,2 6,3 6,7 7,3 9,7 7,7 8,2 11,1 11,3 11,6"},
    {"rnd12", 15, 7, "111010100111111111111110111011111111110110100111110101111111101011011110111111111101110010111111111101111", "5,1 7,1 7,4 3,5 1,5 8,5 8,7 12,4 12,7 13,1 13,3 14,6 13,7 14,7 15,7"},
    {"rnd13", 5, 15, "111010110111111101111010110001111000011111100011001110101011011110111010100", "1,1 1,3 1,4 1,5 1,6 1,7 1,9 1,11 1,15 2,7 2,12 3,5 3,7 3,8 3,15 4,8 5,1 5,2 5,5 5,6 5,8 5,11"},
    {"rnd14", 16, 14, "10011011001110011101100011001111111100110111010101000010110100111101111110011111100111111001111101100000111010010001000011011000010001100011111111111111110110010000101001001111101110011001110101000011011110111011010100111100", "1,1 3,3 2,4 1,5 1,6 1,10 1,12 1,14 2,5 2,7 2,9 2,10 2,13 3,7 3,10 3,12 3,14 4,3 7,4 4,8 4,10 4,12 4,14 5,10 5,11 5,12 8,10 7,11 6,14 7,1 7,3 7,13 8,1 8,3 8,12 8,13 8,14 9,2 9,4 9,10 9,12 10,2 10,3 10,4 10,10 10,11 10,13 11,1 11,3 11,7 11,9 12,1 12,3 12,4 13,7 14,9 13,1 13,2 14,2 14,3 14,14 15,2 15,9 15,11 15,13 16,1 16,2 16,3 16,7 16,9 16,10 16,11 16,12 16,13"},
    {"rnd15", 18, 7, "001111111111110111011101100110111110110111110001101101111010101101110011001010110011111101111001000101010101111100011111011101", "2,2 3,4 3,5 4,3 4,7 5,1 5,3 5,4 5,5 8,3 7,4 6,6 7,5 8,1 8,5 8,7 9,1 9,4 9,7 10,4 10,6 10,7 11,5 11,7 12,1 15,5 14,6 12,6 12,7 14,7 15,7 16,5 16,6 16,7 17,4 18,1 18,3 18,4 18,5 18,6 18,7"},
    {"rnd16", 8, 16, "10101111111111111111100111001011111110001100101100111100000011011110101111001011110111110111111110111101111001110111000101111011", "1,1 3,1 1,13 1,14 2,12 3,5 3,7 3,9 5,10 4,5 4,7 5,4 5,5 5,6 5,9 5,16 6,14 7,4 7,6 7,14 7,16 8,3 8,4 8,6 8,8 8,13 8,14 8,15 8,16"},
    {"rnd17", 13, 7, "1111111101011111011111101111011111101111111111111101110111101001010111111011111110111111110", "3,4 1,6 1,7 2,7 3,6 3,7 4,1 10,4 9,5 9,7 10,1 10,2 12,5 13,6 11,3 11,4 13,4"},
    {"rnd18", 5, 16, "01010001100110010110010100100011000011111111110101100011011010111010001000100011", "1,4 1,7 1,9 1,10 1,11 1,12 1,13 1,15 2,1 2,3 2,5 2,6 2,7 3,10 2,14 3,2 3,3 3,4 4,1 4,2 4,4 4,5 4,16 5,10 5,11 5,13 5,15 5,16"},
    {"rnd19", 11, 4, "10101111110111111110111111011111111001011111", "1,1 3,1 5,4 9,1 10,1"},
    {"rnd20", 7, 15, "101011111010010111101110010001011110111100011111010101110110010000011000101011000000000010100101010110010", "1,1 1,2 1,4 1,8 1,12 2,2 2,3 2,4 2,5 5,4 6,5 7,8 6,9 2,9 2,15 3,1 3,3 3,8 3,9 3,11 3,14 3,15 4,2 4,3 5,1 5,3 5,10 5,11 5,13 5,14 6,1 6,10 6,15 7,1 7,2 7,3 7,5 7,11 7,13 7,14"},
    {"rnd21", 15, 15, "111101111010111111101111011011110011001011011000111001000000110011100011011110000001110110101011111110110011001111101001001100001111011011001110010111011010101111011110011100100011110111101010110111101011111011110100100111111", "1,7 3,14 2,8 3,7 3,8 3,9 4,4 4,9 4,13 4,14 4,15 5,7 5,11 6,14 6,10 7,5 7,10 7,11 7,15 8,10 8,14 9,3 9,4 9,11 9,13 9,14 10,11 10,12 11,13 11,1 11,5 11,9 11,10 11,11 12,5 12,8 12,9 12,11 13,1 13,10 13,13 13,15 14,5 14,13 15,5 15,8"},
    {"rnd22", 9, 4, "100010011001010101010111111110001110", "1,1 1,4 2,3 2,4 3,2 4,3 5,1 5,2 5,3 7,2 8,1 9,1 9,2 9,3"},
    {"rnd23", 8, 4, "11111111011100000111111100011110", "1,1 5,1 6,1 7,1 8,1 8,3"},
    {"rnd24", 7, 7, "1111111111100111111110111111111111111111111111111", "5,1 6,1 7,1 7,2"},
    {"rnd25", 16, 13, "0100010001101010010110110011111101011010110011101010001111011011111111100111011101110100010000001110011101111111111111001110111110010110110101111011101010000100101110100111111001000100011011000111011111110001", "1,4 1,5 3,4 1,9 1,10 1,11 2,1 2,2 2,3 2,12 2,13 4,9 3,13 4,8 4,13 5,5 5,8 6,1 6,5 6,6 6,7 6,8 6,9 6,12 6,13 7,2 7,3 7,4 7,5 7,7 7,9 7,10 7,11 7,13 8,2 8,4 8,7 8,13 9,10 9,13 10,1 10,5 10,6 11,1 11,2 11,5 12,2 12,4 12,5 12,7 12,9 12,11 12,13 13,1 15,1 16,2 13,4 14,10 15,11 14,5 16,13"},
    {"rnd26", 14, 6, "111111111111111011101111111111111111111111001111111111110111111011011111111101111111", "1,1 1,2 1,3 1,6 2,1 2,3 6,1 8,6 11,6"},
    {"rnd27", 5, 16, "01010011011001101000001111100101010000111111101000011100111000010101001101011111", "1,3 1,6 1,9 1,14 2,1 2,2 2,4 2,6 2,7 2,9 2,10 3,2 3,5 3,9 3,14 3,16 4,1 4,3 4,5 4,7 4,13 4,15 4,16 5,2 5,3 5,5 5,6 5,16"},
    {"rnd28", 15, 9, "011111011111111110101111111111001111101110011111101111101011101001011001011110000111100110111010111111011111101101110111110101101111001", "1,2 1,4 1,5 2,1 2,2 2,4 3,1 4,2 5,3 3,5 4,1 4,8 4,9 5,1 5,7 6,1 6,5 12,4 12,5 12,7 12,9 13,6 13,8 14,6 15,9"},
    {"rnd29", 13, 10, "1000000111111110011110111111011101110101101111000011111110111101100111111101111111111110011100011011111110101110011111100111010011", "1,1 1,7 1,8 1,9 1,10 2,7 2,10 3,9 7,2 7,4 8,1 8,2 8,3 9,1 9,3 9,10 12,3 10,3 10,5 11,6"},
    {"rnd30", 13, 13, "1111111111111111111110111101111111100111110111111111101111111111111011011111101111101111111111111111110111111111111111101111111111100111001111111111111111111111011111111", "1,4 1,5 1,11 3,5 9,1 13,7 13,8"},
    {"rnd31", 15, 5, "110011111110110101111111011110111111111111001111111110100010011111111011111", "1,1 1,2 2,1 9,5 10,1 10,3 10,4 11,1 11,5 12,5 13,5 14,4 14,5 15,3 15,5"},
    {"rnd32", 11, 12, "110110100011100110011101111010000101100111011010010011100010010101111111101111110001110111111101001011011101101010001110000110101110", "1,4 1,5 4,9 1,11 2,3 3,5 3,11 3,12 4,1 4,6 4,7 4,12 5,1 5,2 5,3 5,7 6,2 6,5 6,7 6,12 7,1 7,3 7,4 7,6 7,7 7,8 7,10 7,11 8,4 8,8 8,9 9,2 9,4 9,5 9,6 9,7 9,8 9,10 10,2 10,5 10,7 10,10 10,12 11,1 11,2 11,4 11,5 11,6 11,7 11,8 11,9"},
    {"rnd33", 8, 11, "1110110010000110011111011001110001000101111110111110011011011111011101100111001000111100", "1,1 1,2 1,4 2,5 2,1 2,3 3,1 3,3 4,6 4,8 5,1 5,6 5,8 5,11 6,1 6,2 6,5 8,8 6,11 7,2 7,6 7,10 8,3 8,5 8,6"},
    {"rnd34", 6, 8, "110010100111001111101101011101110100010000100111", "1,1 1,2 1,4 1,6 1,8 2,1 2,5 2,6 2,7 5,1 4,6 4,8 5,8 6,4 6,5 6,8"},
    {"rnd35", 17, 4, "11111111111111111111111111111111111111110101011111111111111111111101", "10,3 8,3 7,4 8,4 9,4 10,4 11,4 17,4"},
    {"rnd36", 18, 15, "100100101101010101010001001010111100010000001101110001110010110110010110101111101100000111010001011011111101101010001101001011001001111110001011001100100101001010101100101101101000111011110011110011001000101000101000110000000111001111101110110100111000101010011011011011", "1,1 1,4 1,5 1,7 1,10 1,11 1,13 1,14 1,15 2,2 2,3 2,4 2,6 2,11 2,13 3,5 3,7 3,8 3,11 3,12 3,14 3,15 4,1 4,5 4,14 5,4 5,5 5,7 5,11 5,14 5,15 6,2 6,5 6,6 6,8 6,11 7,1 7,4 7,5 7,8 7,9 7,10 7,11 7,12 7,14 8,4 8,6 8,8 8,11 8,14 8,15 9,1 9,2 9,3 9,5 9,6 11,8 10,9 9,10 9,12 9,15 10,1 10,3 10,4 10,5 10,10 10,13 10,14 11,2 11,4 11,6 11,11 11,13 11,15 12,1 12,3 12,6 12,7 12,9 14,11 13,12 12,13 12,15 14,1 15,2 13,6 13,14 14,4 14,6 15,6 15,7 15,8 15,9 15,10 15,12 15,13 16,1 16,2 16,6 16,13 17,9 17,11 17,13 17,15 18,1 18,3 18,5 18,6 18,11 18,13 18,15"},
    {"rnd37", 7, 10, "1111100101010001111010000110111110111111010001111000110011111011100000", "1,1 1,2 6,7 2,1 2,3 3,1 3,2 3,3 3,9 4,1 4,3 5,1 5,2 5,3 5,4 6,4 7,3 7,5 7,6 7,7 7,9"},
    {"rnd38", 7, 5, "11101111011110000011000001011110010", "1,1 1,2 1,5 2,1 2,5 3,1 3,2 3,5 4,2 5,4 6,5 7,1 7,4"},
    {"rnd39", 6, 14, "100101111110001111101101111111110011111001010100100111010011001110001111100110101101", "1,1 1,2 1,4 3,7 2,8 1,9 1,13 1,14 2,2 2,10 4,1 6,12 3,14 4,8 4,9 4,14 6,1 6,3 6,4 6,7 6,14"},
    {"rnd40", 8, 15, "001111011110011010001011001110000101011011111010100011010010111000111011000101011101101011111101111110111100111101001110", "1,2 1,3 1,6 1,7 6,12 2,2 2,5 2,6 2,15 3,1 3,2 3,4 3,6 3,8 3,9 4,1 4,4 4,5 4,6 4,9 4,10 5,1 5,3 5,4 5,6 5,9 6,1 6,2 6,5 6,10 7,2 7,3 7,5 7,6 7,8 7,9 7,11 8,1 8,3 8,7 8,9 8,10 8,12"},
    {"rnd41", 13, 14, "11111111101101111011110111111111111111111011111101111111111111111111111111111111110111111111111111111111111110101001111111111111111101111111101111011011111111111111100101111111111111", "10,3 9,9 7,9 5,1 10,14 11,14 12,12 12,13 12,14 13,11 13,12 13,14"},
    {"rnd42", 16, 5, "11011111111101111111111111011111101100010011111111111101011101011111101001111011", "1,3 8,3 6,4 7,5 8,4 14,4 11,1 12,1 13,5 15,5 16,4 16,5"},
    {"rnd43", 15, 4, "011111011111111110011010011100111111111000011110111011100011", "3,3 2,1 3,1 4,1 7,3 8,1 8,2 9,1 10,1 10,4 14,1 15,1"},
    {"rnd44", 7, 4, "1010111100101110101010011111", "1,1 1,2 1,3 3,1 3,3 3,4 4,2 4,4 5,1 5,3 5,4 6,4 7,3 7,4"},
    {"rnd45", 13, 8, "11111111111111110110011111111101011111111111111111111111111111011111111111111111101111011101111111111101", "6,3 4,1 4,8 7,1 8,1 9,8 13,8"},
    {"rnd46", 15, 10, "011111111110110101111111001100101011011110100100001010101011111100101011010001111111001101010101110101010000110010101001001000111100100000100010000110", "1,2 1,3 1,4 1,5 2,1 2,5 2,7 3,3 5,6 4,7 3,9 4,8 4,10 5,8 6,4 7,5 7,9 8,4 8,8 8,9 8,10 9,5 9,6 9,9 10,1 10,3 10,4 10,7 10,8 10,9 11,1 11,3 11,5 12,2 12,4 12,5 12,6 12,7 12,8 13,1 13,2 13,3 13,6 13,9 13,10 14,1 14,4 14,5 14,7 14,10 15,4 15,6 15,8"},
    {"rnd47", 8, 15, "111011110111101010111111101110111111111101111101111111111111111111011111111110111111111111111100111111111111111111110110", "1,1 1,3 1,4 1,5 5,1 6,1 6,3 7,1 7,2 8,1 8,6"},
    {"rnd48", 15, 11, "101101111111111101111111111111111111100111110111100111111111111111111111011111111111111010111101111011111111111011111111111111111111111111111111011011111111111101101", "1,1 1,2 10,11 12,11 13,11 14,6 15,11"},
    {"rnd49", 6, 5, "111111110111111111011111101111", "1,5 3,1"},
    {"rnd50", 17, 8, "1100011010011101001101110010011011100000101111010111100101101010100111011010011110111110011011111111111111111101110111000101110110011111", "1,1 1,3 2,1 2,2 3,2 3,7 3,8 4,5 4,7 5,2 5,4 5,5 7,3 7,4 7,5 8,4 8,6 8,7 9,1 9,3 9,6 9,8 10,2 10,3 10,4 12,4 10,8 11,3 12,1 12,3 13,8 14,3 14,4 16,1 17,4 17,8"},
    {"rnd51", 8, 13, "01110001111101011111100110100001000000101001101101000111010111001111110011101001010101111101110010110110", "3,4 1,4 1,6 2,8 2,11 1,12 1,13 2,7 2,12 3,13 4,6 5,10 4,11 4,12 4,13 5,3 5,6 5,12 6,2 6,7 6,11 6,12 6,13 7,5 7,11 7,13 8,1 8,2 8,3 8,4 8,10 8,11"},
    {"rnd52", 12, 8, "001110011010011011100100100000110110101000000110001000011101011001000100111001011001000111000001", "1,3 1,4 1,7 2,2 3,1 3,2 3,4 3,5 4,1 4,8 5,1 5,2 5,8 6,2 6,6 6,7 6,8 7,2 7,3 8,1 8,3 8,5 8,7 9,1 9,5 9,7 10,2 10,5 10,6 11,1 12,5 12,7 12,8"},
    {"rnd53", 17, 15, "111011111111101001110111111011101111101111111101111111111110111011001111110110101000111110111111110000101110111011111011110011000110011111110111100101101111111101111111110111011111111101111111111001111100111111010100111111011111111111111111110110111110111", "11,5 1,7 5,10 8,9 1,14 1,15 2,15 5,7 6,6 10,6 8,13 8,14 9,9 12,9 10,13 11,1 13,5 14,2 14,7 15,1 15,7 15,8 16,8 17,5 17,7 17,8 17,9"},
    {"rnd54", 7, 10, "0101100110111110010111111110011101001110011110111111011111111011110111", "1,2 1,3 1,4 4,3 5,4 4,9 2,1 2,2 5,9 5,10 6,4 6,5 6,10 7,6 7,9 7,10"},
    {"rnd55", 14, 7, "10100010001001101110100100100100101010111111110101101001110101110011011110011101110001011011011111", "1,1 1,2 2,3 3,4 3,6 2,7 3,1 3,2 4,2 4,4 4,5 4,7 5,2 5,3 5,7 6,4 7,1 7,2 7,3 8,4 9,3 9,4 10,2 11,1 11,3 11,4 12,3 13,2 13,3 13,7 14,1 14,3 14,4 14,5 14,7"},
    {"rnd56", 10, 11, "11111111111111111111111100111011111111111011011101101111111111110111111100111111111110111111001111111111111111", "5,6 5,4 1,5 1,6 3,9 3,11 4,9 4,11 5,8 5,9 10,4 10,5"},
    {"rnd57", 13, 8, "11111101111111111011011110111111110111101111111111011100111011101011111111101111101111111110110111111110", "1,5 1,7 2,5 4,6 5,1 6,1 8,1 13,1 13,3 13,4 13,5"},
    {"rnd58", 14, 4, "11111101110000010011111100110011110011010011001111111011", "1,1 1,4 2,1 2,2 2,4 3,1 3,3 4,1 4,3 7,2 7,4 8,4 11,4 12,3 13,2 13,4 14,2 14,4"},
    {"rnd59", 8, 13, "11111011111101110110100110111101101011110110110101111111001011111111101110110111101101101101101111010110", "1,4 1,5 1,9 1,10 1,11 4,7 3,8 2,9 3,4 3,5 4,4 4,12 4,13 5,1 5,3 7,5 5,9 5,12 6,2 6,13 7,12 7,13 8,3 8,4 8,5 8,6 8,12"},
    {"rnd60", 9, 13, "111110110111111011111010111110101100101101101111110111111111111111111111111111111111011111111101110111101111011001111", "6,2 5,3 1,5 4,4 7,1 7,3 8,1 9,5"},
    {"rnd61", 11, 16, "11110111111111101111111110111101110111110011111111111111111111111111110111100111110111111111111111111111111110111101111111111111111111111110111111111111101111011111111111110111", "1,4 5,16"},
    {"rnd62", 12, 10, "010011111101111110111001101110111111101011001111011110101110111011011101111111110111010110010001001111001100110111011100", "1,2 1,3 1,4 3,4 4,5 2,8 1,10 2,1 2,2 2,10 3,9 5,1 5,4 5,5 6,1 6,4 7,5 7,7 8,6 8,7 8,8 8,10 10,1 10,7 11,7 12,1 12,2 12,6 12,7 12,8"},
    {"rnd63", 5, 9, "011110110011111101111110110100111001101001110", "1,3 1,4 1,5 1,6 2,5 2,9 3,5 3,6 3,7 3,9 4,1 4,8 4,9 5,1 5,5"},
    {"rnd64", 7, 13, "0110011110001101101100001101000001110110010011110110110000000110001010010000101010110110001", "1,2 1,6 1,8 2,1 2,2 2,3 2,8 2,11 2,12 2,13 3,1 3,3 3,13 4,4 4,10 4,12 5,3 5,4 6,3 6,5 6,7 6,9 6,10 6,12 7,4 7,5 7,6 7,9 7,11 7,12 7,13"},
    {"rnd65", 13, 12, "010110110111111111111111110110111110011100110101111111010111110101100101111110101111111100011110010111111110101111111111111100111011101111111111011010111100", "1,2 1,4 1,7 1,12 2,1 3,12 7,4 4,4 4,5 4,10 4,12 5,4 5,6 5,7 5,9 6,12 6,5 6,7 11,6 7,8 7,9 8,9 12,5 11,4 12,6 13,11"},
    {"rnd66", 14, 7, "01011110101110100111100000111011111011010011111111111011101111011111101111110111110011111000001011", "1,2 1,3 1,4 1,5 2,4 2,1 9,1 11,7 11,1 12,1 12,3 13,1 13,2 13,4 13,5 13,7 14,2 14,4 14,7"},
    {"rnd67", 12, 12, "111011101111111111101000111011110110111111111111111011111111101101011101000111111111110010001111111101011111101111111111111111010111110111110100", "4,2 4,4 1,6 1,10 3,6 4,6 4,7 8,11 7,10 6,6 5,7 5,8 6,7 6,9 7,7 7,12 8,12 9,1 9,2 10,1 10,12 11,1 12,1 12,6"},
    {"rnd68", 8, 13, "11111111111111100111111111111111111111111111111111010011001110111111101111111111111111100111111110111111", "4,7 1,13 8,1"},
    {"rnd69", 11, 10, "00111101110011111100101111101010110011011111011110111100110111110111111110010010011001011110101110001011001011", "1,3 1,4 1,7 1,9 2,8 2,9 2,10 3,9 4,7 4,10 9,3 5,9 5,10 7,2 7,3 7,9 8,1 8,9 8,10 9,1 9,8 9,9 10,1 10,2 10,7 10,10 11,3 11,4 11,6 11,8 11,10"},
    {"rnd70", 5, 14, "0110110111111101100011111011111111110110011111001101010110011100111111", "1,2 1,7 1,8 1,10 2,1 2,9 2,11 3,1 3,14 4,11 4,14 5,1 5,2 5,12 5,13 5,14"},
    {"rnd71", 13, 13, "1111010101111101011001110011101000110111111001110000110111111011000101101111111001111110101000100111110001110111111111101111110001111101110111100111110111101111111111010", "1,1 1,2 1,7 1,13 2,1 2,9 2,13 3,1 3,2 3,6 3,9 4,1 4,4 4,5 4,7 4,8 4,9 4,10 5,2 5,3 5,10 6,1 6,2 10,6 8,1 8,13 11,7 12,1 12,3 12,9 12,13 13,1 13,3 13,6 13,7 13,9 13,10 13,11"},
};

std::vector<int32_t> parse_pairs(const char* s) {
  std::vector<int32_t> v;
  int32_t a = 0, b = 0, n = 0;
  const char* p = s;
  while (*p) {
    if (std::sscanf(p, "%d,%d%n", &a, &b, &n) != 2) break;
    v.push_back(a);
    v.push_back(b);
    p += n;
    while (*p == ' ') ++p;
  }
  return v;
}

void test_cgboun_oracle() {
  using namespace swg::nest;
  int32_t ncase = 0, nrem = 0, nbad = 0;
  for (const CgCase& c : kCgOracle) {
    std::vector<uint8_t> m(static_cast<size_t>(c.mx * c.my));
    for (size_t i = 0; i < m.size(); ++i) m[i] = static_cast<uint8_t>(c.mask[i] - '0');
    std::vector<uint8_t> act;
    std::vector<int32_t> rem;
    const std::string e = stage21_cgboun(c.mx, c.my, m.data(), &act, &rem);
    const std::vector<int32_t> want = parse_pairs(c.removed);
    bool ok = e.empty() && rem == want;
    // active set == mask minus removed
    if (ok) {
      std::vector<uint8_t> exp = m;
      for (size_t k = 0; k + 1 < want.size(); k += 2)
        exp[static_cast<size_t>((want[k + 1] - 1) * c.mx + (want[k] - 1))] = 0;
      ok = (exp == act);
    }
    if (!ok) {
      std::fprintf(stderr, "cgboun oracle mismatch on %s (err='%s', got %zu want %zu pairs)\n", c.name, e.c_str(),
                   rem.size() / 2, want.size() / 2);
      ++nbad;
    }
    ++ncase;
    nrem += static_cast<int32_t>(want.size() / 2);
  }
  check(nbad == 0, "CGBOUN port == serial SWAN 41.51 removals (exact set AND order) on all oracle masks");
  check(ncase == 78 && nrem == 1771, "CGBOUN oracle fixture complete (78 masks, 1771 removals)");
  std::printf("cgboun oracle: %d masks, %d removals, %d mismatches\n", ncase, nrem, nbad);
  // byte > 1 refused
  std::vector<uint8_t> bad(12, 1);
  bad[5] = 2;
  std::vector<uint8_t> act;
  std::vector<int32_t> rem;
  check(!stage21_cgboun(4, 3, bad.data(), &act, &rem).empty(), "CGBOUN refuses mask byte > 1");
}

// Rising-tide sequence on one base: a 1-D tip appears at a low tide (removed) and reconnects to a 2-D area at a
// higher tide (not removed): the solver_removed count DEcreases (non-monotone, like operational h062 -> h050).
void test_wet_mask_bind() {
  using namespace swg::nest;
  const int32_t mx = 8, my = 6;
  const size_t ng = static_cast<size_t>(mx * my);
  // Base KGRPNT: all cells active except (8,6); SWDIM numbering IX outer, IY inner.
  std::vector<int32_t> kb(ng, 1);
  int32_t mc = 1;
  for (int32_t ix = 1; ix <= mx; ++ix)
    for (int32_t iy = 1; iy <= my; ++iy)
      if (!(ix == 8 && iy == 6)) kb[static_cast<size_t>((iy - 1) * mx + (ix - 1))] = ++mc;
  const int32_t mcgrd = mc;
  auto mk = [&](const char* rows_top_first[6]) {
    std::vector<uint8_t> m(ng);
    for (int32_t r = 0; r < my; ++r)
      for (int32_t ix = 0; ix < mx; ++ix) m[static_cast<size_t>((my - 1 - r) * mx + ix)] = rows_top_first[r][ix] == '#';
    return m;
  };
  const char* low[6] = {"###.....", "###.....", "#####...", "###.....", "########", "########"};
  const char* high[6] = {"###.....", "###.....", "######..", "#####...", "########", "########"};
  std::vector<uint8_t> ml = mk(low), mh = mk(high);
  // BGRIDP along iy = 1 (bottom row): entries (slot, 1, 1000, 1, 0, 1)
  std::vector<int32_t> bg;
  for (int32_t ix = 1; ix <= mx; ++ix) {
    const int32_t k = kb[static_cast<size_t>(ix - 1)];
    bg.insert(bg.end(), {k, 1, 1000, 1, 0, 1});
  }
  const int32_t nb = mx;
  Stage21WetMaskBind bl, bh;
  check(stage21_bind_wet_mask(mx, my, mcgrd, false, kb.data(), bg.data(), nb, ml.data(), &bl).empty(), "bind low tide");
  check(stage21_bind_wet_mask(mx, my, mcgrd, false, kb.data(), bg.data(), nb, mh.data(), &bh).empty(), "bind high tide");
  check(bl.removed_ixiy.size() / 2 > bh.removed_ixiy.size() / 2, "rising tide: solver_removed count decreases");
  // tip (4..5, 4) at low tide removed; at high tide (4,4),(5,4) survive
  auto removed_has = [](const Stage21WetMaskBind& b, int32_t ix, int32_t iy) {
    for (size_t k = 0; k + 1 < b.removed_ixiy.size(); k += 2)
      if (b.removed_ixiy[k] == ix && b.removed_ixiy[k + 1] == iy) return true;
    return false;
  };
  check(removed_has(bl, 5, 4) && !removed_has(bh, 5, 4), "low-tide 1-D tip removed, reconnected at high tide");
  // kgrpnt_h keeps base numbering for survivors and 1 elsewhere; active_nodes consistent
  int32_t na = 0;
  bool numbering_ok = true;
  for (size_t i = 0; i < ng; ++i) {
    if (bh.kgrpnt_h[i] > 1) {
      ++na;
      numbering_ok = numbering_ok && bh.kgrpnt_h[i] == kb[i];
    }
  }
  check(numbering_ok && na == bh.active_nodes, "kgrpnt_h keeps KGRPNT_base slot numbers; active_nodes == count");
  // inactive DEP: orphaned slots -> -999, active untouched, slot 1 untouched
  {
    const int32_t mcmvar = 4;
    std::vector<float> cd(static_cast<size_t>(mcgrd * mcmvar), 3.f);
    const int32_t n = stage21_apply_inactive_dep(bh.kgrpnt_h.data(), static_cast<int32_t>(ng), mcgrd, 2, 3, 1, cd.data());
    check(n == (mcgrd - 1) - bh.active_nodes, "apply_inactive_dep masks exactly the orphaned slots");
    bool ok = cd[static_cast<size_t>(mcgrd)] == 3.f;  // JDP1 slot 1
    for (size_t i = 0; i < ng; ++i) {
      const int32_t k = kb[i];
      if (k <= 1) continue;
      const float want = bh.kgrpnt_h[i] > 1 ? 3.f : -999.f;
      ok = ok && cd[static_cast<size_t>(mcgrd) + static_cast<size_t>(k - 1)] == want &&
           cd[2 * static_cast<size_t>(mcgrd) + static_cast<size_t>(k - 1)] == want &&
           cd[static_cast<size_t>(k - 1)] == 3.f;  // JDP3 = 1 -> column 1 untouched
    }
    check(ok, "apply_inactive_dep writes -999 to JDP1/JDP2 only for orphaned slots");
  }
  // wet count
  {
    std::vector<float> bot(static_cast<size_t>(mcgrd), 1.f);
    check(stage21_count_wet_active(bh.kgrpnt_h.data(), static_cast<int32_t>(ng), bot.data(), mcgrd, 0.f, 0.05f) ==
              bh.active_nodes,
          "count_wet_active counts wet survivors");
    check(stage21_count_wet_active(bh.kgrpnt_h.data(), static_cast<int32_t>(ng), bot.data(), mcgrd, -0.96f, 0.05f) == 0,
          "count_wet_active == 0 when all survivors dry");
  }
  // Fail-closed: survivor absent from KGRPNT_base ((8,6) unmasked)
  {
    std::vector<uint8_t> m = mh;
    m[ng - 1] = 1;
    m[ng - 2] = 1;
    m[ng - 1 - mx] = 1;
    m[ng - 2 - mx] = 1;
    Stage21WetMaskBind b;
    const std::string e = stage21_bind_wet_mask(mx, my, mcgrd, false, kb.data(), bg.data(), nb, m.data(), &b);
    check(e.find("(ix,iy)=(8,6)") != std::string::npos && b.ref_only_nodes == 1,
          "refuses survivor absent from KGRPNT_base (ref_only 1) with exact (ix,iy)");
  }
  // Dried coastal BGRIDP endpoint (SWBCPT parity): masked boundary point is skipped & counted, not refused
  {
    std::vector<uint8_t> m = mh;
    m[7] = 0;   // (8,1) dries
    m[15] = 0;  // (8,2) dries -> (8,1)... boundary endpoint inactive
    Stage21WetMaskBind b;
    const std::string e = stage21_bind_wet_mask(mx, my, mcgrd, false, kb.data(), bg.data(), nb, m.data(), &b);
    check(e.empty() && b.bnd_masked_skipped == 1 && b.bnd_active == nb - 1, "dried BGRIDP endpoint skipped & counted");
    // apply_bspecs skip: entry on an inactive slot writes nothing
    const int32_t k8 = kb[7];
    check(!b.slot_on[static_cast<size_t>(k8 - 1)] && b.slot_on[static_cast<size_t>(kb[0] - 1)], "slot_on marks endpoint");
    // all boundary points masked -> refused
    std::vector<uint8_t> m2 = mh;
    for (int32_t ix = 0; ix < mx; ++ix) m2[static_cast<size_t>(ix)] = 0;
    Stage21WetMaskBind b2;
    const std::string e2 = stage21_bind_wet_mask(mx, my, mcgrd, false, kb.data(), bg.data(), nb, m2.data(), &b2);
    check(e2.find("no active boundary") != std::string::npos && b2.bnd_active == 0 && b2.bnd_masked_skipped == nb,
          "refuses when no active BGRIDP boundary point remains");
  }
  // Fail-closed: no active cell
  {
    std::vector<uint8_t> m(ng, 0);
    Stage21WetMaskBind b;
    check(!stage21_bind_wet_mask(mx, my, mcgrd, false, kb.data(), nullptr, 0, m.data(), &b).empty(), "refuses empty mask");
    check(!stage21_bind_wet_mask(mx, my, mcgrd, true, kb.data(), nullptr, 0, mh.data(), &b).empty(), "refuses ONED");
  }
  // Masked tile plan: exact (wlev bits, mask id) grouping
  {
    std::vector<Stage21TilePlan> tiles;
    int32_t ng2 = 0;
    stage21_plan_tiles_masked({0.5f, 0.5f, 0.5f, -0.f, 0.f}, {0, 1, 0, -1, -1}, 4, true, &tiles, &ng2);
    check(ng2 == 3 && tiles.size() == 3 && tiles[0].mask_id == 0 && tiles[0].hour_indices.size() == 2 &&
              tiles[1].mask_id == 1 && tiles[2].mask_id == -1 && tiles[2].hour_indices.size() == 2,
          "plan_tiles_masked groups by exact (wlev_bits, mask_id)");
    stage21_plan_tiles_masked({0.5f, 0.5f}, {0, 0}, 4, false, &tiles, &ng2);
    check(tiles.size() == 2 && tiles[1].mask_id == 0, "plan_tiles_masked ungrouped keeps mask ids");
  }
}
}  // namespace

// #27 rev 2.2: SWRBC BOTLEV = SVALQI(masked DEPTH). A node whose XCGRID/DXG is not an exact integer carries a tiny
// bilinear weight on its +x neighbour; masking that neighbour (EXCEPTION) drops the weight and renormalises
// (SUMWREG), so BOTLEV of the WET node changes. Expected values computed with the SVALQI formula (REAL*4 ops).
void test_failure_code() {
  using namespace swg::nest;
  // R2 A2: build_transport_tables (tcase.cpp:1261/1268) non-finite errors are non_finite, never "refused"
  check(stage21_err_is_non_finite("transport tables: non-finite table or parameter value"), "tables non-finite");
  check(stage21_err_is_non_finite("transport tables: non-finite grid geometry (SWGEOM)"), "tables SWGEOM non-finite");
  check(stage21_err_is_non_finite("m1pos solve: uncovered arm taken (non_finite: 472); result not kept"),
        "uncovered non_finite");
  check(stage21_err_is_non_finite("m1pos solve: 1 of 2 case(s) failed with non-finite action (first: slot 1, 3 wet "
                                  "points in iteration 2)"),
        "case non-finite action");
  check(!stage21_err_is_non_finite("m1pos solve: uncovered arm taken (emax_clamp: 3); result not kept"),
        "emax_clamp is not non_finite");
  check(!stage21_err_is_non_finite("transport tables: the level schedule is not proven against the conflict set (x)"),
        "schedule refusal is not non_finite");
}

void test_botlev_svalqi() {
  using namespace swg::nest;
  const int32_t mx = 4, my = 3;
  const size_t ng = static_cast<size_t>(mx * my);
  std::vector<float> raw = {1.0f, 3.0f, 5.0f, 7.0f, 2.0f, 4.0f, 6.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  Stage21InBottom b;
  check(stage21_inbottom_make(-16.82, 27.99, 0.0, mx - 1, my - 1, 0.5, 0.5, -999.0, static_cast<float>(-16.82),
                              static_cast<float>(27.99), mx, my, raw, &b).empty(), "inbottom_make ok");
  check(b.xpg == 0.0f && b.ypg == 0.0f && b.dxg == 0.5f && b.excfld == -999.0f, "inbottom READXY origin 0");
  Stage21InBottom bx;
  check(!stage21_inbottom_make(-16.82, 27.99, 0.0, mx - 1, my - 1, 0.5, 0.5, 1e300, -16.82f, 27.99f, mx, my, raw, &bx)
             .empty(), "inbottom refuses excval overflowing REAL*4");
  check(!stage21_inbottom_make(-16.82, 27.99, 10.0, mx - 1, my - 1, 0.5, 0.5, -999.0, -16.82f, 27.99f, mx, my, raw, &bx)
             .empty(), "inbottom refuses alpinp != 0");
  check(!stage21_inbottom_make(-16.82, 27.99, 0.0, mx, my - 1, 0.5, 0.5, -999.0, -16.82f, 27.99f, mx, my, raw, &bx)
             .empty(), "inbottom refuses mxinp != MXC-1");
  check(!stage21_inbottom_make(-16.82, 27.99, 0.0, mx - 1, my - 1, 0.5, 0.5, -999.0, -16.82f, 27.99f, mx, my,
                               std::vector<float>(ng - 1, 1.0f), &bx).empty(), "inbottom refuses short bottom");
  std::vector<int32_t> kg(ng);
  for (size_t i = 0; i < ng; ++i) kg[i] = static_cast<int32_t>(i) + 2;
  const int32_t mcgrd = static_cast<int32_t>(ng) + 1;
  std::vector<float> xc(ng), yc(ng);
  for (int32_t iy = 0; iy < my; ++iy)
    for (int32_t ix = 0; ix < mx; ++ix) {
      xc[static_cast<size_t>(iy * mx + ix)] = 0.5f * static_cast<float>(ix);
      yc[static_cast<size_t>(iy * mx + ix)] = 0.5f * static_cast<float>(iy);
    }
  // node (ix,iy) = (2,1): XCGRID nudged by 2^-10 -> SXB2 = 2^-9 on corner (3,1)
  const size_t n21 = 1;
  xc[n21] = 0.5f + 0.0009765625f;
  std::vector<float> bot(static_cast<size_t>(mcgrd), -1.0f), scr;
  check(stage21_botlev_svalqi(b, nullptr, mx, my, mcgrd, kg.data(), xc.data(), yc.data(), bot.data(), &scr).empty(),
        "botlev unmasked ok");
  const float s2 = 0.001953125f, s1 = 1.0f - s2;
  const float want_unmasked = s1 * raw[1] + s2 * raw[2];  // SYB2 = 0: WF2 = WF4 = 0
  check(bot[n21 + 1] == want_unmasked && bot[n21 + 1] != raw[1], "unmasked BOTLEV carries the +x neighbour weight");
  check(bot[0 + 1] == raw[0] && bot[5 + 1] == raw[5], "exact nodes keep DEPTH");
  std::vector<uint8_t> mask(ng, 1);
  mask[2] = 0;  // (3,1) dried
  std::vector<int32_t> kgm(kg);
  kgm[2] = 1;
  std::vector<float> botm(static_cast<size_t>(mcgrd), -1.0f);
  check(stage21_botlev_svalqi(b, mask.data(), mx, my, mcgrd, kgm.data(), xc.data(), yc.data(), botm.data(), &scr)
            .empty(), "botlev masked ok");
  const float want_masked = (s1 * raw[1]) / (1.0f - s2);  // SUMWEXC = SXB2, SUMWREG = 1 - SUMWEXC
  check(botm[n21 + 1] == want_masked && botm[n21 + 1] != want_unmasked, "masked BOTLEV renormalised (SVALQI)");
  check(botm[2 + 1] == -1.0f, "inactive slot untouched");
  // an active node whose own corner is EXCEPTION -> fail closed
  check(!stage21_botlev_svalqi(b, mask.data(), mx, my, mcgrd, kg.data(), xc.data(), yc.data(), botm.data(), &scr).empty(),
        "active node interpolating to EXCEPTION refused");
}

float fbits(uint32_t u) {
  float v = 0.f;
  std::memcpy(&v, &u, 4);
  return v;
}

// INPGRID WIND geometry helper: regular grid (IGTYPE 1) with explicit origin, rotation, spacing and EXCFLD
swg::nest::Stage21WindInGrids wind_grids(int32_t mxg, int32_t myg, float xpg, float ypg, float cospg, float sinpg,
                                         float dxg, float dyg, float excfld, float coswc, float sinwc) {
  swg::nest::Stage21WindInGrids w;
  w.g5.igtype = 1;
  w.g5.mxg = mxg;
  w.g5.myg = myg;
  w.g5.xpg = xpg;
  w.g5.ypg = ypg;
  w.g5.cospg = cospg;
  w.g5.sinpg = sinpg;
  w.g5.dxg = dxg;
  w.g5.dyg = dyg;
  w.g5.excfld = excfld;
  w.g6 = w.g5;
  w.coswc = coswc;
  w.sinwc = sinwc;
  return w;
}

// lane stage21-h115-fix (D-S21-H115): raw INPGRID WIND -> SWAN 41.51 SWRBC (swanmain.ftn:5224-5231) SVALQI + COSWC/SINWC
// on the capsule's real INPGRID WIND geometry (WIND.G5/WIND.G6).
// Minimised real fixture: operational la-caleta-adeje h115 wind.grid.f32 (== wind.dat token '-0.00000') at the 2x2 nodes
// (ix,iy) = (438..439, 116..117) and the JWX2/JWY2 bits SWAN 41.51 wrote there (E2 capsule captured by swangpu_val from
// the h115 deck, [M]). The pre-fix 'grid' copy kept v = -0.0 at (438,116); SWAN has +0.0 (SVALQI: -0 + 0*(+9e-5) = +0).
void test_wind_inpgrid_swrbc() {
  using namespace swg::nest;
  const int32_t mxc = 2, myc = 2, mcgrd = 5;
  const int32_t kgrpnt[4] = {2, 3, 4, 5};
  const float xcg[4] = {2185.f, 2190.f, 2185.f, 2190.f}, ycg[4] = {575.f, 575.f, 580.f, 580.f};
  const float sinwc0 = fbits(0x80000000u);  // capsule COSWC/SINWC: COS/SIN(-ALPG(5)) with ALPG(5) = 0
  // INPGRID WIND == the 2x2 slice of CGRID (origin at node (438,116) of the h115 deck, 5 m spacing, default EXCFLD)
  const Stage21WindInGrids w = wind_grids(2, 2, 2185.f, 575.f, 1.f, 0.f, 5.f, 5.f, -1.E20f, 1.f, sinwc0);
  const float raw[8] = {fbits(0xc030b2c0u), fbits(0xc030b94eu), fbits(0xc030aa11u), fbits(0xc030b09fu),   // u
                        fbits(0x80000000u), fbits(0x38bcbe62u), fbits(0x39980b24u), fbits(0x39cc78eau)};  // v
  const uint32_t swan_wx[4] = {0xc030b2c0u, 0xc030b94eu, 0xc030aa11u, 0xc030b09fu};
  const uint32_t swan_wy[4] = {0x00000000u, 0x38bcbe62u, 0x39980b24u, 0x39cc78eau};
  auto run = [&](const float* r, size_t nb, const Stage21WindInGrids& g, const float* xc, const float* yc,
                 const int32_t* kg, std::vector<float>* wx, std::vector<float>* wy) {
    return stage21_wind_inpgrid_swrbc(reinterpret_cast<const uint8_t*>(r), nb, mxc, myc, mcgrd, kg, xc, yc, g, -7.f,
                                      -8.f, wx, wy);
  };
  // R3 (a) MXG x MYG overflow: 1518500250^2 * 8 wraps int64/size_t to 290948384 bytes
  {
    Stage21WindInGrids big = w;
    big.g5.mxg = big.g5.myg = big.g6.mxg = big.g6.myg = 1518500250;
    check(!stage21_wind_ingrids_validate(big).empty(), "R3a validate refuses MXG=MYG=1518500250");
    std::vector<float> ox, oy;
    check(!stage21_wind_inpgrid_swrbc(reinterpret_cast<const uint8_t*>(raw), 290948384u, mxc, myc, mcgrd, kgrpnt,
                                      xcg, ycg, big, -7.f, -8.f, &ox, &oy)
               .empty(),
          "R3a swrbc refuses MXG=MYG=1518500250 at wrapped byte count");
  }
  // R3 (b) |COSWC|,|SINWC| > 1
  {
    Stage21WindInGrids bc = w;
    bc.coswc = 1.5f;
    check(!stage21_wind_ingrids_validate(bc).empty(), "R3b validate refuses |COSWC| > 1");
    bc = w;
    bc.sinwc = -1.0001f;
    check(!stage21_wind_ingrids_validate(bc).empty(), "R3b validate refuses |SINWC| > 1");
  }
  // R3 (c) NaN CGRID coordinate refused before SVALQI's float->int32 cast
  {
    float xn[4] = {xcg[0], xcg[1], xcg[2], xcg[3]};
    xn[2] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> ox, oy;
    check(!run(raw, sizeof(raw), w, xn, ycg, kgrpnt, &ox, &oy).empty(), "R3c swrbc refuses NaN XCGRID");
  }
  // R3 (d) finite 3e38 wind rotated by 45 deg overflows to +inf -> refused
  {
    Stage21WindInGrids r45 = w;
    r45.coswc = 0.70710677f;
    r45.sinwc = 0.70710677f;
    const float hr[8] = {3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f};
    std::vector<float> ox, oy;
    check(!run(hr, sizeof(hr), r45, xcg, ycg, kgrpnt, &ox, &oy).empty(), "R3d swrbc refuses rotated +inf wind");
  }
  std::vector<float> wx, wy;
  check(stage21_wind_ingrids_validate(w).empty(), "inpgrid h115 geometry admitted");
  std::string e = run(raw, sizeof(raw), w, xcg, ycg, kgrpnt, &wx, &wy);
  check(e.empty(), "inpgrid h115 slice accepted");
  bool exact = wx.size() == 5 && wy.size() == 5 && bits(wx[0]) == bits(-7.f) && bits(wy[0]) == bits(-8.f);
  for (size_t k = 0; exact && k < 4; ++k) exact = bits(wx[k + 1]) == swan_wx[k] && bits(wy[k + 1]) == swan_wy[k];
  check(exact, "inpgrid h115 slice == SWAN 41.51 JWX2/JWY2 bits (incl. -0.0 -> +0.0 at (438,116))");
  // the pre-fix path ('grid' = verbatim copy) is NOT SWAN-exact on raw INPGRID data: it keeps -0.0
  std::vector<float> gx, gy;
  check(stage21_unpack_wind(Stage21WindFormat::kGrid, reinterpret_cast<const uint8_t*>(raw), sizeof(raw), mxc, myc,
                            mcgrd, kgrpnt, -7.f, -8.f, &gx, &gy)
                .empty() &&
            bits(gy[1]) == 0x80000000u,
        "grid copy keeps raw -0.0 (post-SVALQI contract: caller must supply SWAN's values)");

  // SWAN keeps -0.0 when every SVALQI term is -0 (neighbours negative) and -UU*SINWC = -0 (UU < 0):
  // VV = -0 + 0*(-a) + 0*(-b) + 0*(-c) = -0;  WY2 = -(UU*(-0)) + VV = -(+0) + (-0) = -0
  const float raw_n[8] = {-2.f, -2.f, -2.f, -2.f, fbits(0x80000000u), -1e-4f, -2e-4f, -3e-4f};
  check(run(raw_n, sizeof(raw_n), w, xcg, ycg, kgrpnt, &wx, &wy).empty() && bits(wy[1]) == 0x80000000u &&
            bits(wx[1]) == bits(-2.f),
        "inpgrid keeps -0.0 when all SVALQI terms are -0");
  // u = -0 with u neighbours > 0 -> UU = +0; WX2 = UU*COSWC + VV*SINWC = +0 + (VV>0)*(-0) = +0 + -0 = +0
  const float raw_u[8] = {fbits(0x80000000u), 1.f, 1.f, 1.f, 0.5f, 0.5f, 0.5f, 0.5f};
  check(run(raw_u, sizeof(raw_u), w, xcg, ycg, kgrpnt, &wx, &wy).empty() && bits(wx[1]) == 0u &&
            bits(wy[1]) == bits(0.5f),
        "inpgrid u = -0.0 with positive neighbours -> +0.0");
  // edge nodes (IXB/IYB >= MXG-1/MYG-1: SXB2/SYB2 = 1) return their own value
  check(bits(wx[4]) == bits(1.f) && bits(wy[4]) == bits(0.5f), "inpgrid upper-right edge node = own value");

  // offset + coarser INPGRID WIND (XPG = 2180, YPG = 570, DXG = DYG = 10, 3x3): CGRID node (2185,575) sits at
  // IXB = IYB = 0.5 -> WF1..4 = 0.25 (bilinear mean of the 4 corners); (2190,575) at IXB = 1, IYB = 0.5 ...
  {
    const Stage21WindInGrids wo = wind_grids(3, 3, 2180.f, 570.f, 1.f, 0.f, 10.f, 10.f, -1.E20f, 1.f, 0.f);
    // u(ix,iy) = 1 + ix + 4*iy (0-based), v = 2*u
    float r[18];
    for (int iy = 0; iy < 3; ++iy)
      for (int ix = 0; ix < 3; ++ix) {
        r[ix + 3 * iy] = static_cast<float>(1 + ix + 4 * iy);
        r[9 + ix + 3 * iy] = 2.f * static_cast<float>(1 + ix + 4 * iy);
      }
    // bilinear values (all exact in binary32): (0.5,0.5) -> 3.5, (1,0.5) -> 4, (0.5,1) -> 5.5, (1,1) -> 6
    check(run(r, sizeof(r), wo, xcg, ycg, kgrpnt, &wx, &wy).empty() && wx[1] == 3.5f && wx[2] == 4.f &&
              wx[3] == 5.5f && wx[4] == 6.f && wy[1] == 7.f && wy[4] == 12.f,
          "inpgrid offset/coarser INPGRID WIND = SVALQI bilinear weights");
    check(!run(r, sizeof(raw), wo, xcg, ycg, kgrpnt, &wx, &wy).empty(),
          "inpgrid refuses MXC*MYC bytes when MXG*MYG differs (byte count from WIND.G5)");
    // custom EXCFLD 99: corner (0,0) = 99 -> node (2185,575) re-weights the 3 regular corners:
    // (0.25*2 + 0.25*5 + 0.25*6) / 0.75 = 4.333..; corner (1,1) = 99 too -> SUMWEXC 0.5 >= SUMWREG 0.5 -> EXCFLD -> refused
    const Stage21WindInGrids we = wind_grids(3, 3, 2180.f, 570.f, 1.f, 0.f, 10.f, 10.f, 99.f, 1.f, 0.f);
    float rx[18];
    std::memcpy(rx, r, sizeof(r));
    rx[0] = 99.f;
    const float want = (0.25f * 2.f + 0.25f * 5.f + 0.25f * 6.f) / 0.75f;
    check(run(rx, sizeof(rx), we, xcg, ycg, kgrpnt, &wx, &wy).empty() && bits(wx[1]) == bits(want) && wx[4] == 6.f,
          "inpgrid EXCEPTION corner re-weighted by SUMWREG (custom EXCFLD)");
    rx[4] = 99.f;
    check(!run(rx, sizeof(rx), we, xcg, ycg, kgrpnt, &wx, &wy).empty(),
          "inpgrid refuses a node that interpolates to EXCFLD (SUMWEXC >= SUMWREG)");
    // CGRID node outside the INPGRID WIND (ZERO = 0 in SWRBC -> SVALQI = 0)
    const float xfar[4] = {2185.f, 2190.f, 2185.f, 2300.f};
    check(run(r, sizeof(r), wo, xfar, ycg, kgrpnt, &wx, &wy).empty() && bits(wx[4]) == 0u && bits(wy[4]) == 0u,
          "inpgrid node outside INPGRID WIND -> 0 (SVALQI ZERO = 0)");
  }
  // rotated INPGRID WIND (COSPG = 0, SINPG = 1: x_inp along +y): IXB = (YP-YPG)/DXG, IYB = -(XP-XPG)/DYG,
  // and the wind frame rotation COSWC = 0, SINWC = 1: WX2 = VV, WY2 = -UU
  {
    const Stage21WindInGrids wr = wind_grids(2, 2, 2190.f, 575.f, 0.f, 1.f, 5.f, 5.f, -1.E20f, 0.f, 1.f);
    const float r[8] = {1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f};
    // node (2185,575): IXB = 0, IYB = 1 -> corner (1,2) = 3 / 30;  node (2190,580): IXB = 1, IYB = 0 -> (2,1) = 2 / 20
    check(run(r, sizeof(r), wr, xcg, ycg, kgrpnt, &wx, &wy).empty() && wx[1] == 30.f && wy[1] == -3.f &&
              wx[4] == 20.f && wy[4] == -2.f,
          "inpgrid rotated INPGRID WIND + COSWC/SINWC rotation");
  }

  // refusals: IGTYPE != 1, MYG < 2, G5/G6 extent mismatch, non-finite geometry/COSWC, |SINPG| > 1, DXG <= 0, NaN data,
  // short buffer, bad KGRPNT coverage
  Stage21WindInGrids bad = w;
  bad.g5.igtype = 2;
  check(!stage21_wind_ingrids_validate(bad).empty() && !run(raw, sizeof(raw), bad, xcg, ycg, kgrpnt, &wx, &wy).empty(),
        "inpgrid refuses curvilinear IGTYPE != 1");
  bad = w;
  bad.g6.myg = 1;
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses MYG < 2");
  bad = w;
  bad.g6.mxg = 3;
  bad.g6.myg = 3;
  bad.g5.mxg = 3;
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses G5/G6 extent mismatch");
  bad = w;
  bad.g5.xpg = std::numeric_limits<float>::infinity();
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses non-finite XPG");
  bad = w;
  bad.g6.excfld = std::numeric_limits<float>::quiet_NaN();
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses NaN EXCFLD");
  bad = w;
  bad.sinwc = std::numeric_limits<float>::quiet_NaN();
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses NaN SINWC");
  bad = w;
  bad.g5.sinpg = 1.5f;
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses |SINPG| > 1");
  bad = w;
  bad.g6.dyg = 0.f;
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses DYG <= 0");
  bad = w;
  bad.g5.ypg = 2e17f;
  check(!stage21_wind_ingrids_validate(bad).empty(), "inpgrid refuses |YPG| > 1e17");
  float raw_nan[8];
  std::memcpy(raw_nan, raw, sizeof(raw));
  raw_nan[6] = std::numeric_limits<float>::quiet_NaN();
  check(!run(raw_nan, sizeof(raw_nan), w, xcg, ycg, kgrpnt, &wx, &wy).empty(), "inpgrid refuses NaN");
  raw_nan[6] = std::numeric_limits<float>::infinity();
  check(!run(raw_nan, sizeof(raw_nan), w, xcg, ycg, kgrpnt, &wx, &wy).empty(), "inpgrid refuses Inf");
  check(!run(raw, sizeof(raw) - 4, w, xcg, ycg, kgrpnt, &wx, &wy).empty(), "inpgrid refuses a short buffer");
  const int32_t kg_gap[4] = {2, 3, 1, 5};  // slot 4 never populated
  check(!run(raw, sizeof(raw), w, xcg, ycg, kg_gap, &wx, &wy).empty(), "inpgrid refuses an unpopulated computational slot");
}

void test_v4_hetero_tiling_and_budget() {
  using namespace swg::nest;
  // Heterogeneous tiling: 10 hours with 10 distinct wlevs and 3 masks -> max_tile=4 yields 3 tiles (4, 4, 2)
  // with truthful n_groups == 10 and deterministic (mask_id, wlev_bits, hour_idx) sort when group_by_wlev=true.
  const std::vector<float> wlevs = {0.5f, -0.2f, 0.1f, -0.0f, 0.9f, -0.5f, 0.3f, 0.0f, 0.2f, -0.1f};
  const std::vector<int32_t> mids = {1, 0, 1, -1, 0, 1, -1, 0, 1, 0};
  std::vector<Stage21TilePlan> tiles;
  int32_t ng = 0;
  stage21_plan_tiles_hetero(wlevs, mids, 4, true, &tiles, &ng);
  check(ng == 10, "hetero tiles reports truthful distinct (wlev, mask) count == 10");
  check(tiles.size() == 3 && tiles[0].hour_indices.size() == 4 && tiles[1].hour_indices.size() == 4 &&
            tiles[2].hour_indices.size() == 2,
        "hetero tiles packs 10 distinct hours into [4, 4, 2]");
  // Verify exact sort order: mask -1 (hours 3, 6) first, then mask 0 (1, 4, 7, 9), then mask 1 (0, 2, 5, 8)
  std::vector<int32_t> flat;
  for (const auto& t : tiles) flat.insert(flat.end(), t.hour_indices.begin(), t.hour_indices.end());
  check(flat.size() == 10 && mids[static_cast<size_t>(flat[0])] == -1 && mids[static_cast<size_t>(flat[1])] == -1 &&
            mids[static_cast<size_t>(flat[2])] == 0 && mids[static_cast<size_t>(flat[6])] == 1,
        "hetero grouped tiles sort by (mask_id, wlev_bits, hour_idx)");
  // Sequential packing when group_by_wlev=false
  stage21_plan_tiles_hetero(wlevs, mids, 4, false, &tiles, &ng);
  check(tiles.size() == 3 && tiles[0].hour_indices == std::vector<int32_t>({0, 1, 2, 3}) &&
            tiles[1].hour_indices == std::vector<int32_t>({4, 5, 6, 7}) &&
            tiles[2].hour_indices == std::vector<int32_t>({8, 9}),
        "hetero ungrouped tiles chunk sequentially [0..3], [4..7], [8..9]");
  // m1pos_budget_bytes monotonicity with ndepth (ndepth=8 > ndepth=1 for same B=8)
  const uint64_t b1 = swg::m1pos_budget_bytes(8, 8, 4000, 36, 25, 7, 12000, 128, true, true, true, true, 5, 300, 0, false, false, false, 1);
  const uint64_t b8 = swg::m1pos_budget_bytes(8, 8, 4000, 36, 25, 7, 12000, 128, true, true, true, true, 5, 300, 0, false, false, false, 8);
  check(b8 > b1, "m1pos_budget_bytes accounts for ndepth=8 > ndepth=1");
}

int main() {
  test_wlev();
  test_wind();
  test_spc_and_snexti();
  test_tiling_and_defaults();
  test_serve_refusals();
  test_cgboun_oracle();
  test_wet_mask_bind();
  test_failure_code();
  test_botlev_svalqi();
  test_wind_inpgrid_swrbc();
  test_v4_hetero_tiling_and_budget();
  if (g_fail) {
    std::fprintf(stderr, "stage21_batch_unit: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("stage21_batch_unit: PASS\n");
  return 0;
}
