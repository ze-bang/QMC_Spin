// Per-slot state for the threaded drivers (one slot per temperature or replica, each written by one thread at a time).
//
// A std::vector<T> packs its elements: two 32-byte random number generators share one 64-byte cache line, and the
// scalar members of neighbouring engines (operator counts, move counters, accumulators) sit on the lines where one
// element ends and the next begins. Threads that write neighbouring elements on every update then keep pulling the
// same line away from each other (false sharing). Measured on a two-socket AMD node with qmc-sse: 4 threads over 4
// temperatures took 2.4 times as long as 1 thread on 1 temperature (the same work per thread); with Slots, 1.4 times.
//
// Slots<T> keeps each element in its own block of whole 128-byte units (two lines, so the adjacent-line prefetcher
// does not couple neighbours either). It changes the memory layout only: the program's arithmetic and random streams,
// and so its output, are the same as with std::vector<T>.
#pragma once
#include <cstddef>
#include <utility>
#include <vector>

namespace qmc {

inline constexpr std::size_t kSlotAlign = 128;

template <class T>
class Slots {
    struct alignas(kSlotAlign) Cell {
        T v;
        template <class... A>
        explicit Cell(A&&... a) : v(std::forward<A>(a)...) {}
    };
    std::vector<Cell> c_;

public:
    template <class P>
    struct Iter {
        P* p;
        auto& operator*() const { return p->v; }
        auto* operator->() const { return &p->v; }
        Iter& operator++() { ++p; return *this; }
        bool operator!=(const Iter& o) const { return p != o.p; }
        bool operator==(const Iter& o) const { return p == o.p; }
    };

    Slots() = default;
    explicit Slots(std::size_t n) { c_.reserve(n); for (std::size_t i = 0; i < n; ++i) c_.emplace_back(); }
    template <class... A>
    T& emplace_back(A&&... a) { return c_.emplace_back(std::forward<A>(a)...).v; }
    void reserve(std::size_t n) { c_.reserve(n); }
    std::size_t size() const { return c_.size(); }
    bool empty() const { return c_.empty(); }
    T& operator[](std::size_t i) { return c_[i].v; }
    const T& operator[](std::size_t i) const { return c_[i].v; }
    T& back() { return c_.back().v; }
    const T& back() const { return c_.back().v; }
    Iter<Cell> begin() { return {c_.data()}; }
    Iter<Cell> end() { return {c_.data() + c_.size()}; }
    Iter<const Cell> begin() const { return {c_.data()}; }
    Iter<const Cell> end() const { return {c_.data() + c_.size()}; }
};

}  // namespace qmc
