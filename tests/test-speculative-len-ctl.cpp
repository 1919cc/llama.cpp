// the adaptive draft length must get close to the best fixed draft length, and follow a change of the acceptance

#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>

// time of a round of n_par sequences with a draft length
using time_fn = std::function<double(int32_t n_par, int32_t n_draft)>;

// p_acc = acceptance of each position, given that the ones before are accepted, per sequence
static double best_rate(const std::vector<double> & p_acc, const time_fn & t_round, int32_t n_min, int32_t n_max) {
    const int32_t n_par = p_acc.size();

    double best = n_par/t_round(n_par, 0);
    for (int32_t n = n_min; n <= n_max; ++n) {
        double gain = 0.0;
        for (const double p : p_acc) {
            for (int32_t i = 0; i <= n; ++i) {
                gain += std::pow(p, i);
            }
        }
        best = std::max(best, gain/t_round(n_par, n));
    }
    return best;
}

static double run(common_speculative_len_ctl & ctl, const std::vector<double> & p_acc, const time_fn & t_round, int32_t n_max, int32_t n_rounds, std::mt19937 & rng, int32_t & n_last) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    const int32_t n_par = p_acc.size();

    std::vector<llama_seq_id> seqs;
    for (int32_t i = 0; i < n_par; ++i) {
        seqs.push_back(i);
    }

    double n_tok = 0.0;
    double t     = 0.0;
    for (int32_t r = 0; r < n_rounds; ++r) {
        const int32_t n = ctl.pick(seqs, n_max);
        for (int32_t i = 0; i < n_par; ++i) {
            int32_t n_acc = 0;
            while (n_acc < n && dist(rng) < p_acc[i]) {
                n_acc++;
            }
            ctl.observe_acc(i, n, n_acc);
            n_tok += n_acc + 1;
        }

        const double t_us = t_round(n_par, n)*(n == n_last ? 1.0 : 1.5); // a change of the length costs time
        ctl.observe_time(n_par, n, t_us*(0.95 + 0.1*dist(rng))*(r % 50 == 7 ? 5.0 : 1.0)); // noise and rare stalls

        t     += t_us;
        n_last = n;
    }
    return n_tok/t;
}

int main() {
    int n_fail = 0;

    auto check = [&](const char * name, double rate, double best, int32_t n_last) {
        const bool ok = rate > 0.90*best;
        printf("%-32s: %5.1f%% of the best fixed length, last length %d: %s\n", name, 100.0*rate/best, n_last, ok ? "OK" : "FAIL");
        n_fail += !ok;
    };

    const time_fn linear = [](int32_t n_par, int32_t n) { return 20000.0 + 4000.0*n*n_par; };
    const time_fn steps  = [](int32_t n_par, int32_t n) { return 20000.0 + 3000.0*n*n_par + (n >= 4 ? 15000.0 : 0.0); }; // a larger batch takes a slower path
    const time_fn jump   = [](int32_t n_par, int32_t n) { return 34000.0 + 3000.0*n*n_par + (n >= 2 ? 10000.0 : 0.0); };
    const time_fn slow   = [](int32_t n_par, int32_t n) { return 10000.0 + 12000.0*n*n_par; };                           // a draft costs more than it saves

    struct test {
        const char *        name;
        std::vector<double> p_acc;
        time_fn             t_round;
    };

    const std::vector<test> tests = {
        { "high acceptance",        { 0.95 },                   linear },
        { "mid acceptance",         { 0.60 },                   linear },
        { "low acceptance",         { 0.20 },                   linear },
        { "steps",                  { 0.85 },                   steps  },
        { "jump",                   { 0.53 },                   jump   },
        { "slow draft",             { 0.50 },                   slow   },
        { "4 sequences",            { 0.60, 0.60, 0.60, 0.60 }, linear },
        { "4 different sequences",  { 0.95, 0.40, 0.50, 0.90 }, linear },
        { "4 sequences slow draft", { 0.95, 0.40, 0.50, 0.90 }, slow   },
    };

    for (const int32_t n_min : { 0, 2 }) {
        for (const auto & t : tests) {
            std::mt19937 rng(42);
            common_speculative_len_ctl ctl(t.p_acc.size(), n_min, 8);

            int32_t n_last = -1;
            const double rate = run(ctl, t.p_acc, t.t_round, 8, 2000, rng, n_last);
            check((std::string(t.name) + ", n_min = " + std::to_string(n_min)).c_str(), rate, best_rate(t.p_acc, t.t_round, std::max(n_min, 1), 8), n_last);
        }
    }

    // the caller allows fewer tokens
    {
        std::mt19937 rng(42);
        common_speculative_len_ctl ctl(1, 0, 8);

        int32_t n_last = -1;
        const double rate = run(ctl, { 0.95 }, linear, 2, 1000, rng, n_last);
        check("limit of 2 tokens", rate, best_rate({ 0.95 }, linear, 1, 2), n_last);
        n_fail += n_last > 2;
    }

    // the text changes, the state of the controller is kept
    {
        std::mt19937 rng(42);
        common_speculative_len_ctl ctl(1, 0, 8);

        int32_t n_last = -1;
        for (const double p : { 0.95, 0.15, 0.95 }) {
            run(ctl, { p }, linear, 8, 300, rng, n_last); // adapt
            const double rate = run(ctl, { p }, linear, 8, 1000, rng, n_last);
            check(("change to acceptance " + std::to_string(p)).c_str(), rate, best_rate({ p }, linear, 1, 8), n_last);
        }
    }

    // values that the controller does not know are ignored
    {
        common_speculative_len_ctl ctl(1, 0, 2);
        ctl.observe_acc(0, 5, 5);
        for (int i = 0; i < 2; ++i) {
            ctl.observe_time(1, 5, 1000.0);
        }
        for (int i = 0; i < 2; ++i) {
            ctl.observe_time(1, 2, 0.0);
        }
        n_fail += ctl.t_round(1, 2) != 0.0;
    }

    return n_fail > 0 ? 1 : 0;
}
