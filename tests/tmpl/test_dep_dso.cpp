// Helper shared library with transitive DT_NEEDED on libswg_host.so or libswg_host_prod.so
// for testing ADR-0006 §4 K8 one-DSO-per-process enforcement under transitive loads.
#include "abi/swg.h"

extern "C" __attribute__((visibility("default"))) int32_t swg_dep_probe_spec(char* errbuf, int32_t errlen) {
  swg_spec* s = nullptr;
  const int32_t rc = swg_spec_new(&s);
  if (rc == SWG_OK) {
    swg_spec_free(s);
    if (errbuf && errlen > 0) errbuf[0] = '\0';
    return SWG_OK;
  }
  const char* e = swg_last_error();
  if (errbuf && errlen > 0) {
    int32_t i = 0;
    for (; e && e[i] && i + 1 < errlen; ++i) errbuf[i] = e[i];
    errbuf[i] = '\0';
  }
  return rc;
}
