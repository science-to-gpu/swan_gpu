// SBOT bottom friction, IBOT = 1 (JONSWAP, constant coefficient), single-source point code.
// Provenance:
//   SWAN 41.51 swancom2.ftn:333     SBOT   CFBOT = PBOT(3) / GRAV**2            (host constant)
//   SWAN 41.51 swancom2.ftn:517-542 SBOT   DO 700 IS = 1, ISSTOP: KD = KWAVE(IS,1)*DEP2; IF (KD < 10.)
//                                          FACB = CFBOT(IS) * (SPCSIG(IS) / SINH(KD))**2 ; per sector bin
//                                          IMATDA += SBOTEO ; DISSC1(:,:,3) += SBOTEO   (SBOTEO = FACB: IBOT = 1)
// The factor depends only on (point, IS) through the frozen depth epoch: it is a host table built with the
// host libm SINH (the library the oracle uses, cmake/oracle_pin.txt) in the oracle's operation order
// (coastal_case.cpp build_sbot_facb). The device adds it — no transcendental on the device.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"

namespace swg {
namespace phys {

// Host-table encoding of one (point, IS) entry: the factor, or a NaN-free sentinel when SBOT adds nothing
// (DEP2 <= 0 or KD >= 10, swancom2.ftn:332/518). The flag is separate so that a legitimate FACB of +0 is
// still added (+0 changes -0 to +0 exactly as the oracle's addition does).
struct SbotEntry {
  real facb;
  int32_t on;  // 1: SBOT adds facb to every sector bin of this IS
};

// One sector bin (ID in the sector of IS): IMATDA(ID,IS) = IMATDA(ID,IS) + SBOTEO  (swancom2.ftn:538)
//                                           DISSC1(ID,IS,3) = DISSC1(ID,IS,3) + SBOTEO (swancom2.ftn:540)
SWG_FN void sbot_bin(real facb, real& imatda, real& dissc1_bot) {
  imatda = imatda + facb;
  dissc1_bot = dissc1_bot + facb;
}

}  // namespace phys
}  // namespace swg
