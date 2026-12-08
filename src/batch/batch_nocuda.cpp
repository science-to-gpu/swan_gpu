// Builds without CUDA: the cuda backend of the inverse-batch engine does not exist (fail closed at create).
#include "batch/batch_exec.h"

namespace swg {
namespace batch {

std::unique_ptr<BExec> make_bexec_cuda() { return nullptr; }
bool have_bexec_cuda() { return false; }

}  // namespace batch
}  // namespace swg
