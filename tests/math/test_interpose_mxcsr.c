/* Negative regression test for MEDIUM 8: verifies LD_PRELOAD=libinterpose.so preserves
 * exact MXCSR sticky flags across powf(minsub, +0.0f) (0x1f80 -> 0x1f80, NOT 0x1f82). */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f2u(float x) {
  uint32_t u = 0;
  memcpy(&u, &x, 4);
  return u;
}

static float u2f(uint32_t u) {
  float x = 0.0f;
  memcpy(&x, &u, 4);
  return x;
}

int main(void) {
  volatile uint32_t ux = 0x00000001u; /* FLT_TRUE_MIN (minsub) */
  volatile uint32_t uy = 0x00000000u; /* +0.0f */
  _mm_setcsr(0x1f80u);
  uint32_t before = _mm_getcsr();
  float r = powf(u2f(ux), u2f(uy));
  uint32_t after = _mm_getcsr();
  uint32_t ur = f2u(r);
  printf("powf(0x%08x,0x%08x)=0x%08x MXCSR before=0x%04x after=0x%04x\n",
         (unsigned)ux, (unsigned)uy, (unsigned)ur, (unsigned)before, (unsigned)after);
  if (ur != 0x3f800000u || before != 0x1f80u || after != 0x1f80u) {
    fprintf(stderr, "FAIL: MXCSR or result corrupted!\n");
    return 1;
  }
  return 0;
}
