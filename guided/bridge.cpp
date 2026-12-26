// Three small language experiments, independent of TensorLab.
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

using Row = std::vector<double>;

std::function<double(double)> calibration(double gain) {
    // The returned operation keeps a copy of gain after this call ends.
    return [gain](double sample) { return sample * gain; };
}
int main() {
    Row first(5, 1.0);
    Row second{5, 1.0};
    Row empty;
    empty.reserve(5);
    std::cout << "sizes " << first.size() << ' ' << second.size()
              << ' ' << empty.size() << '\n';

    for (auto sample : first) {
        sample += 4;
        std::cout << "local value " << sample << '\n';
    }
    std::cout << "vector slot after copy loop " << first.at(0) << '\n';
    for (auto& sample : first) sample += 4;
    std::cout << "vector slot after reference loop " << first.at(0) << '\n';

    auto twice = calibration(2.0);
    auto half = calibration(0.5);
    std::cout << "delayed calls " << twice(7) << ' ' << half(7) << '\n';

    std::weak_ptr<Row> observer;
    {
        auto row = std::make_shared<Row>(first);
        observer = row;
        std::cout << "expired during scope " << observer.expired() << '\n';
    }
    std::cout << "expired after scope " << observer.expired() << '\n';
}
