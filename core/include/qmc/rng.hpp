// xoshiro256++ with SplitMix64 seeding and stream splitting.
// Stream (master, id): the 256-bit state is filled by SplitMix64 from a 64-bit value mixed from (master, id), so seed k
// of a campaign and replica r of a PT run get independent, reproducible streams. jump() (2^128 steps) splits one stream
// into provably disjoint sub-streams when needed. Known-answer tests pin the generator and the stream map
// (tests/cpp/test_core.cpp).
#pragma once
#include <array>
#include <cstdint>
#include <cmath>

namespace qmc {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

class Rng {
public:
    using result_type = uint64_t;
    std::array<uint64_t, 4> s{};

    Rng() { seed(0, 0); }
    Rng(uint64_t master, uint64_t stream) { seed(master, stream); }

    // Independent reproducible stream for (master seed, stream id): seed k of a campaign, replica r of a PT run.
    void seed(uint64_t master, uint64_t stream) {
        uint64_t x = master;
        uint64_t m = splitmix64(x);                 // decorrelate the master seed
        uint64_t y = m ^ (stream * 0xd1b54a32d192ed03ULL + 0x8bb84b93962eacc9ULL);
        for (auto& w : s) w = splitmix64(y);
        if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
    }
    static constexpr uint64_t min() { return 0; }
    static constexpr uint64_t max() { return ~0ULL; }

    uint64_t operator()() {
        const uint64_t r = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    // uniform in [0, 1) with 53 random bits
    double uniform() { return double((*this)() >> 11) * 0x1.0p-53; }
    // uniform in (0, 1], safe for log()
    double uniform_pos() { return double(((*this)() >> 11) + 1) * 0x1.0p-53; }
    double exponential(double rate) { return -std::log(uniform_pos()) / rate; }

    // Unbiased integer in [0, n) (Lemire 2019, "Fast random integer generation in an interval").
    uint64_t below(uint64_t n) {
        unsigned __int128 m = (unsigned __int128)(*this)() * n;
        uint64_t l = (uint64_t)m;
        if (l < n) {
            const uint64_t t = (0 - n) % n;
            while (l < t) { m = (unsigned __int128)(*this)() * n; l = (uint64_t)m; }
        }
        return (uint64_t)(m >> 64);
    }

    // Equivalent to 2^128 calls; reference constants from Blackman & Vigna (prng.di.unimi.it).
    void jump() {
        static const uint64_t J[] = {0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL, 0xa9582618e03fc9aaULL,
                                     0x39abdc4529b1661cULL};
        std::array<uint64_t, 4> t{};
        for (uint64_t j : J)
            for (int b = 0; b < 64; ++b) {
                if (j & (1ULL << b)) for (int k = 0; k < 4; ++k) t[k] ^= s[k];
                (*this)();
            }
        s = t;
    }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
};

inline const char* rng_name() { return "xoshiro256++/splitmix64-stream-v1"; }

}  // namespace qmc
