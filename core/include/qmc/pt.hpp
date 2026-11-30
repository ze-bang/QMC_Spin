// Replica exchange in temperature: one driver over any engine that reports the log ratio of a
// configuration swap between two temperatures (qmc-worm: Worm, Z sector only; qmc-sse: SseXxz, no restriction).
//
// Slots k = 0 .. R-1 hold the temperatures in ascending order (slot 0 coldest). A swap sweep tries the pairs (k, k+1)
// with k even on even rounds and odd on odd rounds; the engine's log_ratio(k) returns the log acceptance ratio, or NaN
// if the pair cannot be swapped now (counted as attempted, not tried). Labels follow the configurations, so the driver
// measures what the engines cannot:
//   swap rate per pair      acc / tried (and tried / attempted: the share of rounds where both were swappable);
//   round trips             a label that visited the hottest slot, then the coldest, and is back at the hottest; the
//                           time is counted in rounds from its last visit to the hottest slot;
//   flow fraction f(T)      n_up / (n_up + n_down) per slot, where a label is "up" if it last visited the coldest slot
//                           and "down" if it last visited the hottest (Katzgraber, Trebst, Huse and Troyer, J. Stat.
//                           Mech. P03018 (2006)): f = 1 at the coldest, 0 at the hottest slot.
// Feedback-optimized ladder (KTHT 2006): with f measured, the optimal density of temperatures is
// eta(T) ∝ sqrt((df/dT) / dT); feedback() places the inner temperatures at equal steps of the integral of eta
// (piecewise constant per interval, so interval k carries sqrt|f_k - f_k+1|), damped by averaging with the old ladder in
// log T. The end points stay fixed.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "qmc/io.hpp"
#include "qmc/rng.hpp"

namespace qmc {

struct PtDriver {
    int R = 0;
    std::vector<int> label;                       // label at slot k
    std::vector<int> dir;                         // per label: +1 last visited the hottest slot, -1 the coldest, 0 neither
    std::vector<int64_t> last_hot;                // per label: round of the last visit to the hottest slot (-1: none)
    std::vector<uint64_t> att, tried, acc;        // per pair (k, k+1)
    std::vector<uint64_t> n_up, n_down;           // per slot
    uint64_t rounds = 0, round_trips = 0, rounds0 = 0;   // rounds0: rounds at the last reset_stats()
    double rt_sum = 0, rt_sum2 = 0;               // round-trip times (rounds)

    void init(int nslots) {
        R = nslots;
        label.resize(R);
        for (int k = 0; k < R; ++k) label[k] = k;
        dir.assign(R, 0);
        last_hot.assign(R, -1);
        reset_stats();
        mark_ends();
    }
    void reset_stats() {
        att.assign(std::max(R - 1, 0), 0); tried = att; acc = att;
        n_up.assign(R, 0); n_down.assign(R, 0);
        round_trips = 0; rt_sum = rt_sum2 = 0;
        rounds0 = rounds;
    }
    // one even/odd swap pass; lr(k) -> log ratio or NaN, sw(k) swaps the configurations of slots k and k+1
    template <class LogRatio, class Swap>
    void sweep(Rng& r, LogRatio lr, Swap sw) {
        for (int k = (int)(rounds & 1); k + 1 < R; k += 2) {
            att[k]++;
            const double la = lr(k);
            if (std::isnan(la)) continue;
            tried[k]++;
            if (la >= 0 || r.uniform() < std::exp(la)) {
                sw(k);
                std::swap(label[k], label[k + 1]);
                acc[k]++;
            }
        }
        ++rounds;
        mark_ends();
        for (int k = 0; k < R; ++k) {
            const int d = dir[label[k]];
            if (d < 0) n_up[k]++;
            else if (d > 0) n_down[k]++;
        }
    }
    double flow(int k) const { const double n = double(n_up[k] + n_down[k]); return n > 0 ? n_up[k] / n : NAN; }

    // KTHT update of T (ascending, size R). Returns false (T unchanged) if some slot has no labelled visits yet.
    bool feedback(std::vector<double>& T, double damping = 0.5) const {
        if (R < 3) return false;
        std::vector<double> f(R);
        for (int k = 0; k < R; ++k) {
            f[k] = flow(k);
            if (std::isnan(f[k])) return false;
        }
        f[0] = 1.0; f[R - 1] = 0.0;
        std::vector<double> w(R - 1), A(R, 0.0);
        for (int k = 0; k + 1 < R; ++k) {
            w[k] = std::sqrt(std::max(std::abs(f[k] - f[k + 1]), 1e-3 / R));
            A[k + 1] = A[k] + w[k];
        }
        std::vector<double> nt(T);
        int k = 0;
        for (int j = 1; j + 1 < R; ++j) {
            const double a = A[R - 1] * j / (R - 1);
            while (k + 2 < R && A[k + 1] <= a) ++k;
            const double x = std::clamp((a - A[k]) / w[k], 0.0, 1.0);
            const double tn = T[k] + x * (T[k + 1] - T[k]);
            nt[j] = std::exp((1 - damping) * std::log(tn) + damping * std::log(T[j]));
        }
        for (int j = 1; j < R; ++j) if (!(nt[j] > nt[j - 1])) return false;   // keep a strictly ascending ladder
        T = nt;
        return true;
    }

    std::string csv(const std::vector<double>& T) const {
        std::ostringstream s;
        s << "slot,T,swap_attempted,swap_tried,swap_accepted,swap_rate,n_up,n_down,flow_f\n";
        for (int k = 0; k < R; ++k) {
            s << k << "," << json_num(T[k]) << ",";
            if (k + 1 < R) s << att[k] << "," << tried[k] << "," << acc[k] << "," << json_num(tried[k] ? double(acc[k]) / tried[k] : NAN);
            else s << ",,,";
            s << "," << n_up[k] << "," << n_down[k] << "," << json_num(flow(k)) << "\n";
        }
        const double m = round_trips ? rt_sum / round_trips : NAN;
        s << "# rounds " << rounds - rounds0 << " round_trips " << round_trips << " mean_round_trip_rounds " << json_num(m) << "\n";
        return s.str();
    }

    void put(Checkpoint& c, const std::string& p) const {
        c.put_vec(p + "label", label); c.put_vec(p + "dir", dir); c.put_vec(p + "last_hot", last_hot);
        c.put_vec(p + "att", att); c.put_vec(p + "tried", tried); c.put_vec(p + "acc", acc);
        c.put_vec(p + "n_up", n_up); c.put_vec(p + "n_down", n_down);
        c.put_val(p + "rounds", rounds); c.put_val(p + "round_trips", round_trips); c.put_val(p + "rounds0", rounds0);
        c.put_val(p + "rt_sum", rt_sum); c.put_val(p + "rt_sum2", rt_sum2);
    }
    void get(const Checkpoint& c, const std::string& p) {
        label = c.get_vec<int>(p + "label"); dir = c.get_vec<int>(p + "dir"); last_hot = c.get_vec<int64_t>(p + "last_hot");
        att = c.get_vec<uint64_t>(p + "att"); tried = c.get_vec<uint64_t>(p + "tried"); acc = c.get_vec<uint64_t>(p + "acc");
        n_up = c.get_vec<uint64_t>(p + "n_up"); n_down = c.get_vec<uint64_t>(p + "n_down");
        rounds = c.get_val<uint64_t>(p + "rounds"); round_trips = c.get_val<uint64_t>(p + "round_trips"); rounds0 = c.get_val<uint64_t>(p + "rounds0");
        rt_sum = c.get_val<double>(p + "rt_sum"); rt_sum2 = c.get_val<double>(p + "rt_sum2");
        R = (int)label.size();
    }

private:
    void mark_ends() {
        if (R < 2) return;
        const int hot = label[R - 1], cold = label[0];
        if (dir[hot] == -1 && last_hot[hot] >= 0) {
            const double t = double((int64_t)rounds - last_hot[hot]);
            round_trips++; rt_sum += t; rt_sum2 += t * t;
        }
        dir[hot] = +1;
        last_hot[hot] = (int64_t)rounds;
        dir[cold] = -1;
    }
};

}  // namespace qmc
