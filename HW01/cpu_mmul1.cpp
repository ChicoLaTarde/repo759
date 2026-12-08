// CPU-only timing driver for HW07 1(f), using the original HW02 implementation.
// Run on Euler from HW01 using sbatch taskrun.sh. The alarm covers only mmul1.
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <system_error>
#include <vector>
#include <unistd.h>

#include "../Assignments/HW02/matmul.h"

namespace {

void timed_out(int) {
    constexpr char message[] = "mmul1 computation exceeded 600 seconds (>10 minutes).\n";
    const auto ignored = ::write(STDOUT_FILENO, message, sizeof(message) - 1);
    (void)ignored;
    ::_exit(124);
}

}  // namespace

int main(int argc, char* argv[]) {
    unsigned int n = 16384;
    if (argc > 2) {
        std::fprintf(stderr, "Usage: %s [n]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2) {
        const std::string_view text(argv[1]);
        const auto result = std::from_chars(text.data(), text.data() + text.size(), n);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
            n == 0 || n > 16384) {
            std::fprintf(stderr, "n must be between 1 and 16384\n");
            return EXIT_FAILURE;
        }
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    std::vector<double> A(count), B(count), C(count);
    for (std::size_t i = 0; i < count; ++i) {
        A[i] = (static_cast<int>(i % 17) - 8) / 8.0;
        B[i] = (static_cast<int>((i * 7 + 3) % 19) - 9) / 8.0;
    }

    std::printf("Starting HW02 mmul1 at n=%u; setup is excluded from timing.\n", n);
    std::fflush(stdout);
    if (std::signal(SIGALRM, timed_out) == SIG_ERR) {
        std::perror("install timeout handler");
        return EXIT_FAILURE;
    }
    ::alarm(600);
    const auto start = std::chrono::steady_clock::now();
    mmul1(A.data(), B.data(), C.data(), n);
    const auto stop = std::chrono::steady_clock::now();
    ::alarm(0);

    for (const std::size_t index : {std::size_t{0}, count - 1}) {
        const std::size_t row = index / n;
        const std::size_t column = index % n;
        double expected = 0.0;
        for (unsigned int k = 0; k < n; ++k) {
            expected += A[row * n + k] * B[static_cast<std::size_t>(k) * n + column];
        }
        if (!std::isfinite(C[index]) || C[index] != expected) {
            std::fprintf(stderr, "CPU result verification failed\n");
            return EXIT_FAILURE;
        }
    }

    const double milliseconds =
        std::chrono::duration<double, std::milli>(stop - start).count();
    std::printf("mmul1_ms=%.6f\nfirst=%.17g\nlast=%.17g\n",
                 milliseconds, C.front(), C.back());
    return EXIT_SUCCESS;
}
