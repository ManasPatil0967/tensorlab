#include <iostream>
#include <memory>
#include <vector>

int main() {
    using Row = std::vector<double>;
    Row signal{3, 5, 8};
    auto copy = signal;
    auto& alias = signal;
    auto owner = std::make_shared<Row>(signal);
    auto second = owner;

    copy[0] = 11;
    alias[0] = 17;
    second->at(0) = 23;
    std::cout << "signal " << signal[0] << "  copy " << copy[0]
              << "  owner " << owner->at(0) << '\n';
    std::cout << "owners of the heap row " << owner.use_count() << '\n';
}
