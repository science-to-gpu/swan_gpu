// Confined, descriptor-relative file I/O for swg-serve (lane m1b-canairy-serve, r1 Class-A closure).
//
// Every allowed root is opened once (O_DIRECTORY) when the server starts; afterwards a request path is
// never resolved by the kernel as a whole. The part below the root is walked component by component with
// openat(O_NOFOLLOW | O_DIRECTORY) from the root's descriptor, so a symlink anywhere below a root (leaf or
// directory) and a path swapped between check and use (TOCTOU) can never lead outside the root.
//   reads   openat(O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC), regular files only (fstat on the fd)
//   writes  an exclusive temporary file in the target's directory (O_CREAT | O_EXCL | O_NOFOLLOW, random
//           name), then renameat() onto the target; the temporary is unlinked on any error. A target that
//           exists and is not a regular file (symlink, directory, fifo) is refused; renameat() replaces a
//           directory entry and never follows a symlink, so even a target swapped in after the check is
//           replaced inside the root, never written through.
// Paths: absolute, no empty / "." / ".." components, under one of the roots (given or resolved spelling).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace swg {
namespace nest {

class ConfinedFs {
 public:
  ConfinedFs();
  ~ConfinedFs();
  ConfinedFs(const ConfinedFs&) = delete;
  ConfinedFs& operator=(const ConfinedFs&) = delete;

  std::string add_root(const std::string& root);  // absolute existing directory; "" or error
  bool empty() const { return roots_.empty(); }

  // A regular file opened for reading (caller closes *fd); *size from fstat on the descriptor.
  std::string open_read(const std::string& path, int* fd, int64_t* size) const;
  // Whole regular file; refuses files larger than max_bytes, files whose size (fstat on the descriptor) is not
  // exact_bytes when exact_bytes >= 0, and files that change size while read.
  std::string read_all(const std::string& path, int64_t max_bytes, std::vector<uint8_t>* out, int64_t exact_bytes = -1) const;
  // Early refusal for an output path: directory reachable inside a root, target absent or a regular file.
  std::string check_write(const std::string& path) const;
  // Atomic publication (exclusive temporary + renameat) inside the confined directory.
  std::string write_atomic(const std::string& path, const void* data, size_t n) const;

 private:
  struct Root {
    std::string given, real;
    int fd = -1;
  };
  // the directory holding the leaf, opened without following any symlink below the root (caller closes)
  std::string open_dir(const std::string& path, int* dirfd, std::string* leaf) const;
  std::vector<Root> roots_;
  mutable uint64_t tmp_ctr_ = 0;
  uint64_t tmp_key_ = 0;
};

}  // namespace nest
}  // namespace swg
