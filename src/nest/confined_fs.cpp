// Confined, descriptor-relative file I/O for swg-serve (lane m1b-canairy-serve). See confined_fs.h.
#include "nest/confined_fs.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

namespace swg {
namespace nest {

namespace {
std::string sys_err(const char* what, const std::string& p) { return std::string(what) + " " + p + ": " + std::strerror(errno); }
struct Fd {  // closes on scope exit
  int fd = -1;
  ~Fd() {
    if (fd >= 0) ::close(fd);
  }
  int release() {
    const int f = fd;
    fd = -1;
    return f;
  }
};
}  // namespace

ConfinedFs::ConfinedFs() {
  std::random_device rd;
  tmp_key_ = (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^ static_cast<uint64_t>(::getpid());
}

ConfinedFs::~ConfinedFs() {
  for (Root& r : roots_)
    if (r.fd >= 0) ::close(r.fd);
}

std::string ConfinedFs::add_root(const std::string& root) {
  if (root.empty() || root[0] != '/' || root.find('\0') != std::string::npos) return "allow root must be absolute: " + root;
  char buf[PATH_MAX];
  if (!::realpath(root.c_str(), buf)) return "allow root does not exist: " + root;
  Root r;
  r.given = root;
  while (r.given.size() > 1 && r.given.back() == '/') r.given.pop_back();
  r.real = buf;
  // the descriptor is the root from now on: later renames or symlink swaps of the root's path do not matter
  r.fd = ::open(buf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (r.fd < 0) return sys_err("cannot open allow root", root);
  roots_.push_back(r);
  return "";
}

std::string ConfinedFs::open_dir(const std::string& p, int* dirfd, std::string* leaf) const {
  *dirfd = -1;
  if (p.empty() || p[0] != '/' || p.size() > 4000 || p.find('\0') != std::string::npos) return "path must be absolute";
  // longest root (given or resolved spelling) that is a directory prefix of p
  const Root* best = nullptr;
  size_t blen = 0;
  for (const Root& r : roots_) {
    for (const std::string* s : {&r.given, &r.real}) {
      const std::string pre = (*s == "/") ? std::string("/") : *s + "/";
      if (p.size() > pre.size() && p.compare(0, pre.size(), pre) == 0 && pre.size() > blen) {
        best = &r;
        blen = pre.size();
      }
    }
  }
  if (!best) return "path outside the allowed roots: " + p;
  std::vector<std::string> comp;
  size_t i = blen;
  while (i <= p.size()) {
    const size_t j = p.find('/', i);
    const size_t end = j == std::string::npos ? p.size() : j;
    comp.push_back(p.substr(i, end - i));
    if (j == std::string::npos) break;
    i = j + 1;
  }
  for (const std::string& c : comp)
    if (c.empty() || c == "." || c == ".." || c.size() > NAME_MAX) return "path must be normalised: " + p;
  Fd cur;
  cur.fd = ::fcntl(best->fd, F_DUPFD_CLOEXEC, 0);
  if (cur.fd < 0) return sys_err("cannot use root of", p);
  for (size_t k = 0; k + 1 < comp.size(); ++k) {
    const int nf = ::openat(cur.fd, comp[k].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (nf < 0) {
      if (errno == ELOOP || errno == ENOTDIR)
        return "path component '" + comp[k] + "' is not a directory below the root (symlinks are not followed): " + p;
      return sys_err("path not reachable", p);
    }
    ::close(cur.fd);
    cur.fd = nf;
  }
  *leaf = comp.back();
  *dirfd = cur.release();
  return "";
}

std::string ConfinedFs::open_read(const std::string& path, int* fd, int64_t* size) const {
  *fd = -1;
  Fd dir;
  std::string leaf;
  std::string e = open_dir(path, &dir.fd, &leaf);
  if (!e.empty()) return e;
  Fd f;
  // O_NONBLOCK: opening a fifo must not block the worker; it is refused below (not a regular file)
  f.fd = ::openat(dir.fd, leaf.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
  if (f.fd < 0) {
    if (errno == ELOOP) return "symlinks are not followed: " + path;
    return sys_err("cannot open", path);
  }
  struct stat st;
  if (::fstat(f.fd, &st) != 0) return sys_err("cannot stat", path);
  if (!S_ISREG(st.st_mode)) return "no regular file " + path;
  const int fl = ::fcntl(f.fd, F_GETFL);
  if (fl < 0 || ::fcntl(f.fd, F_SETFL, fl & ~O_NONBLOCK) != 0) return sys_err("cannot configure", path);
  *size = static_cast<int64_t>(st.st_size);
  *fd = f.release();
  return "";
}

std::string ConfinedFs::read_all(const std::string& path, int64_t max_bytes, std::vector<uint8_t>* out,
                                 int64_t exact_bytes) const {
  Fd f;
  int64_t size = 0;
  std::string e = open_read(path, &f.fd, &size);
  if (!e.empty()) return e;
  if (exact_bytes >= 0 && size != exact_bytes)
    return "file has " + std::to_string(size) + " bytes, declared " + std::to_string(exact_bytes) + " (truncated or wrong)";
  if (size > max_bytes) return "file too large (" + std::to_string(size) + " bytes): " + path;
  out->resize(static_cast<size_t>(size));
  size_t got = 0;
  while (got < out->size()) {
    const ssize_t r = ::read(f.fd, out->data() + got, out->size() - got);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) return sys_err("read error", path);
    if (r == 0) return "file shrank while read: " + path;
    got += static_cast<size_t>(r);
  }
  uint8_t extra;
  ssize_t r;
  while ((r = ::read(f.fd, &extra, 1)) < 0 && errno == EINTR) {
  }
  if (r != 0) return "file grew while read: " + path;
  return "";
}

std::string ConfinedFs::check_write(const std::string& path) const {
  Fd dir;
  std::string leaf;
  std::string e = open_dir(path, &dir.fd, &leaf);
  if (!e.empty()) return e;
  struct stat st;
  if (::fstatat(dir.fd, leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
    if (!S_ISREG(st.st_mode)) return "output target exists and is not a regular file (symlinks are never followed): " + path;
  } else if (errno != ENOENT) {
    return sys_err("cannot stat", path);
  }
  return "";
}

std::string ConfinedFs::write_atomic(const std::string& path, const void* data, size_t n) const {
  Fd dir;
  std::string leaf;
  std::string e = open_dir(path, &dir.fd, &leaf);
  if (!e.empty()) return e;
  struct stat st;
  if (::fstatat(dir.fd, leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
    if (!S_ISREG(st.st_mode)) return "output target exists and is not a regular file (symlinks are never followed): " + path;
  } else if (errno != ENOENT) {
    return sys_err("cannot stat", path);
  }
  // exclusive temporary next to the target: unpredictable name, never an existing entry, never a symlink
  std::string tmp;
  Fd f;
  for (int attempt = 0; attempt < 8 && f.fd < 0; ++attempt) {
    uint64_t x = (++tmp_ctr_) * 0x9E3779B97F4A7C15ull ^ tmp_key_;
    x ^= x >> 31;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 29;
    char hx[24];
    std::snprintf(hx, sizeof hx, "%016llx", static_cast<unsigned long long>(x));
    tmp = "." + leaf.substr(0, 200) + ".swgtmp." + hx;
    f.fd = ::openat(dir.fd, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (f.fd < 0 && errno != EEXIST) return sys_err("cannot create a temporary file for", path);
  }
  if (f.fd < 0) return "cannot create a unique temporary file for " + path;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t put = 0;
  bool ok = true;
  while (put < n) {
    const ssize_t w = ::write(f.fd, p + put, n - put);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      ok = false;
      break;
    }
    put += static_cast<size_t>(w);
  }
  const int cfd = f.release();
  if (::close(cfd) != 0) ok = false;
  if (!ok) {
    ::unlinkat(dir.fd, tmp.c_str(), 0);
    return "write error " + path;
  }
  if (::renameat(dir.fd, tmp.c_str(), dir.fd, leaf.c_str()) != 0) {
    const std::string why = sys_err("cannot rename to", path);
    ::unlinkat(dir.fd, tmp.c_str(), 0);
    return why;
  }
  return "";
}

}  // namespace nest
}  // namespace swg
