// Query the real CUTLASS host layout. The reference formula lives in Lean.
// Usage: cutlass_sfb B N K > offsets.u16le
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include "cute/tensor.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"

static int dim(std::string_view s, int maximum) {
  int n = 0;
  auto result = std::from_chars(s.data(), s.data() + s.size(), n);
  if (result.ec != std::errc{} || result.ptr != s.data() + s.size() ||
      n <= 0 || n > maximum)
    throw std::invalid_argument("dimension outside capture bounds");
  return n;
}

int main(int argc, char** argv) try {
  if (argc != 4) throw std::invalid_argument("expected B N K");
  const int batches = dim(argv[1], 8);
  const int rows = dim(argv[2], 1024);
  const int k = dim(argv[3], 512);
  if (k % 16 != 0) throw std::invalid_argument("K must be divisible by 16");

  // The shape is (M, N, K, L). SFB only uses N, K, L.
  using Config = cutlass::detail::Sm1xxBlockScaledConfig<16>;
  auto layout = Config::tile_atom_to_shape_SFB(cute::make_shape(128, rows, k, batches));
  const int nr = cute::size<0>(layout);
  const int nk = cute::size<1>(layout);
  if (nr != (rows + 127) / 128 * 128 || nk != (k + 63) / 64 * 64 ||
      cute::size<2>(layout) != batches || nr * (nk / 16) * batches > 4096)
    throw std::runtime_error("unexpected layout domain or capture too large");

  for (int b = 0; b < batches; ++b) {
    for (int r = 0; r < nr; ++r) {
      for (int i = 0; i < nk; i += 16) {
        const auto at = layout(cute::make_coord(r, i, b));
        for (int lane = 1; lane < 16; ++lane)
          if (layout(cute::make_coord(r, i + lane, b)) != at)
            throw std::runtime_error("SFB is not constant for one group");
        if (at < 0 || at >= 65536) throw std::runtime_error("address out of range");
        if (std::putchar(at & 255) == EOF || std::putchar(at >> 8) == EOF)
          throw std::runtime_error("offset write failed");
      }
    }
  }
  return std::fflush(stdout) == 0 ? 0 : 2;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
