// A private test bench. Edit freely. Run ./learn mine or ./learn --san mine.
#include "tensor.hpp"
#include <iostream>
#include <stdexcept>
using namespace tl;
void expect(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
int main() {
    try {
        expect(numel({2, 5}) == 10, "two rows of five");
        // Add a boundary case. Give each failure a specific name.
        auto t = randn({10}, 42);

        for (const auto& x : t.data()) {
            std::cout << x << " ";
        }
        std::cout << '\n';
        std::cout << "Personal checks passed.\n";
    } catch (const std::exception& error) {
        std::cerr << "Personal check failed: " << error.what() << '\n';
        return 1;
    }
}
