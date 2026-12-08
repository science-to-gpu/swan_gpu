// swg-serve — persistent warm-context worker for parent → nest chains (lane m1b-canairy-serve).
// usage: swg-serve [--backend auto|cuda|cpu] [--allow-root DIR]...   (protocol: src/nest/serve.h)
// Reads one JSON request per line on stdin, writes one JSON response per line on stdout.
#include <cstdio>
#include <cstring>
#include <string>

#include "nest/serve.h"

int main(int argc, char** argv) {
  swg::nest::ServeOptions o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if ((a == "--backend" || a == "--allow-root") && i + 1 < argc) {
      if (a == "--backend") o.backend = argv[++i];
      else o.allow_roots.push_back(argv[++i]);
    } else if (a == "--help" || a == "-h") {
      std::printf("usage: swg-serve [--backend auto|cuda|cpu] [--allow-root DIR]...\n");
      return 0;
    } else {
      std::fprintf(stderr, "swg-serve: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (o.allow_roots.empty()) o.allow_roots.push_back("/dev/shm");
  swg::nest::Server s(o);
  const std::string e = s.init();
  if (!e.empty()) {
    std::fprintf(stdout, "{\"id\":null,\"ok\":false,\"error\":%s}\n", swg::nest::json_quote(e).c_str());
    std::fflush(stdout);
    return 1;
  }
  return swg::nest::serve_loop(&s, stdin, stdout);
}
