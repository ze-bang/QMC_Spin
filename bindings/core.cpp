// nanobind bindings: the same lattice, model, sampler and RNG objects the C++ engines use.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "qmc/io.hpp"
#include "qmc/lattice.hpp"
#include "qmc/model.hpp"
#include "qmc/sse_ising.hpp"
#include "qmc/sse_general.hpp"
#include "qmc/sse_xxz.hpp"
#include "qmc/worm.hpp"

namespace nb = nanobind;
using namespace qmc;

template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> to_np(std::vector<T>&& v) {
    auto* p = new std::vector<T>(std::move(v));
    nb::capsule owner(p, [](void* q) noexcept { delete (std::vector<T>*)q; });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(p->data(), {p->size()}, owner);
}

NB_MODULE(_core, m) {
    m.def("build_info", []() {
        return nb::make_tuple(std::string(QMC_GIT_DESCRIBE), QMC_GIT_DIRTY != 0, std::string(QMC_COMPILER), std::string(QMC_FLAGS));
    });
    m.def("rng_name", []() { return std::string(rng_name()); });

    nb::class_<Rng>(m, "Rng")
        .def(nb::init<uint64_t, uint64_t>())
        .def("next", [](Rng& r) { return r(); })
        .def("uniform", &Rng::uniform)
        .def("below", &Rng::below)
        .def("jump", &Rng::jump)
        .def_prop_rw("state", [](Rng& r) { return r.s; }, [](Rng& r, std::array<uint64_t, 4> s) { r.s = s; });

    nb::class_<Loop>(m, "Loop")
        .def_ro("sites", &Loop::sites).def_ro("type", &Loop::type).def_ro("winding", &Loop::winding);

    nb::class_<Cluster>(m, "Cluster")
        .def(nb::init<const UnitCell&, const IMat3&>())
        .def_static("named", &Cluster::named)
        .def("__init__", [](Cluster* c, const std::string& lattice, const IMat3& M) { new (c) Cluster(unit_cell(lattice), M); })
        .def_ro("n", &Cluster::n).def_ro("ncell", &Cluster::ncell).def_ro("M", &Cluster::M)
        .def_prop_ro("lattice", [](const Cluster& c) { return c.uc.name; })
        .def_prop_ro("dim", [](const Cluster& c) { return c.uc.dim; })
        .def_ro("pos", &Cluster::pos).def_ro("sub", &Cluster::sub).def_ro("cell", &Cluster::cell)
        .def_ro("tets", &Cluster::tets).def_ro("site_tets", &Cluster::site_tets)
        .def("site", &Cluster::site)
        .def("min_image", &Cluster::min_image)
        .def("shell_distances", &Cluster::shell_distances)
        .def("bonds", [](const Cluster& c, int shell) {
            std::vector<std::pair<int, int>> ij; std::vector<Vec3> d;
            for (auto& b : c.bonds(shell)) { ij.push_back({b.i, b.j}); d.push_back(b.d); }
            return nb::make_tuple(ij, d);
        }, nb::arg("shell") = 1)
        .def("loops", &Cluster::loops, nb::arg("max_len") = 10)
        .def("site_order", &Cluster::site_order, nb::arg("name"));

    nb::class_<UnitCell>(m, "UnitCell");

    nb::class_<Model>(m, "Model")
        .def(nb::init<int>())
        .def_ro("n", &Model::n)
        .def_rw("constant", &Model::constant)
        .def_rw("gauge", &Model::gauge)
        .def_rw("hilbert", &Model::hilbert)
        .def_rw("n_up", &Model::n_up)
        .def("add", &Model::add)
        .def_prop_ro("terms", [](const Model& m) {
            nb::list l;
            for (auto& t : m.terms) l.append(nb::make_tuple(t.kind, t.sites, t.amp));
            return l;
        })
        .def("sign_problems", &Model::sign_problems)
        .def("is_sign_free", &Model::is_sign_free)
        .def("canonical", &Model::canonical)
        .def("hash", &Model::hash)
        // H restricted to the given basis states (sorted uint64): (diag, rows, cols, vals); states outside the list
        // are an error unless allow_leak (then dropped and counted).
        .def("matrix_elements", [](const Model& m, nb::ndarray<const uint64_t, nb::ndim<1>> states, bool allow_leak) {
            const size_t ns = states.shape(0);
            const uint64_t* s = states.data();
            std::vector<double> diag(ns), val;
            std::vector<int64_t> row, col;
            std::vector<std::pair<uint64_t, double>> out;
            size_t leak = 0;
            for (size_t k = 0; k < ns; ++k) {
                diag[k] = m.diag(s[k]);
                m.offdiag(s[k], out);
                for (auto& [y, v] : out) {
                    const uint64_t* it = std::lower_bound(s, s + ns, y);
                    if (it == s + ns || *it != y) {
                        if (!allow_leak) throw std::runtime_error("matrix_elements: H leaves the basis");
                        ++leak; continue;
                    }
                    row.push_back((int64_t)k); col.push_back(it - s); val.push_back(v);
                }
            }
            return nb::make_tuple(to_np(std::move(diag)), to_np(std::move(row)), to_np(std::move(col)), to_np(std::move(val)), leak);
        }, nb::arg("states"), nb::arg("allow_leak") = false);

    m.def("pyrochlore_xxz", &pyrochlore_xxz, nb::arg("cluster"), nb::arg("Jzz"), nb::arg("Jpm"), nb::arg("h") = 0.0, nb::arg("lam") = 0.0);
    m.def("xxz", &xxz, nb::arg("cluster"), nb::arg("shell"), nb::arg("Jz"), nb::arg("Jxy"), nb::arg("h") = 0.0);

    // SSE for transverse-field Ising models
    nb::class_<IsingMeasure>(m, "IsingMeasure")
        .def(nb::init<>())
        .def_rw("mw", &IsingMeasure::mw).def_rw("mnorm", &IsingMeasure::mnorm)
        .def_rw("group", &IsingMeasure::group).def_rw("group_names", &IsingMeasure::group_names)
        .def_rw("zzclass", &IsingMeasure::zzclass).def_rw("class_names", &IsingMeasure::class_names)
        .def_rw("cnorm", &IsingMeasure::cnorm);

    nb::class_<IsingTables>(m, "IsingTables")
        .def(nb::init<const Model&, const std::vector<std::vector<int>>&, const IsingMeasure&, double, bool>(),
             nb::arg("model"), nb::arg("plaquettes") = std::vector<std::vector<int>>{}, nb::arg("measure") = IsingMeasure(),
             nb::arg("eps") = 0.0, nb::arg("tet_pairs") = true)
        .def_ro("N", &IsingTables::N).def_ro("shift", &IsingTables::shift).def_ro("Lambda", &IsingTables::Lambda)
        .def_ro("kmax", &IsingTables::kmax).def_ro("lam", &IsingTables::lam)
        .def_prop_ro("plaquettes", [](const IsingTables& t) {
            std::vector<std::vector<int>> o;
            for (auto& q : t.plaq) o.push_back(q.sites);
            return o;
        })
        .def_prop_ro("measure", [](const IsingTables& t) { return t.meas; })
        .def("obs_names", &IsingTables::obs_names)
        .def("summary", &IsingTables::summary);

    nb::class_<SseIsing>(m, "SseIsing")
        .def(nb::init<const IsingTables&, double>(), nb::keep_alive<1, 2>())
        .def_rw("beta", &SseIsing::beta)
        .def_rw("updates", &SseIsing::updates)
        .def_ro("n", &SseIsing::n)
        .def_rw("spin", &SseIsing::spin)
        .def_prop_ro("cutoff", [](const SseIsing& s) { return s.ops.size(); })
        .def("randomize", &SseIsing::randomize, nb::arg("rng"), nb::arg("cutoff") = 64)
        .def("sweep", &SseIsing::sweep, nb::arg("rng"), nb::arg("allow_grow") = true)
        .def("measure", [](const SseIsing& s) { std::vector<double> o; s.measure(o); return o; })
        .def("check", &SseIsing::check)
        .def("swap_config", &SseIsing::swap_config)
        .def("stats", [](const SseIsing& s) {
            return nb::make_tuple(s.grow_events, s.line_try, s.line_acc, s.clusters, s.clusters_flipped, s.cluster_legs);
        })
        // sweeps updates, measuring after each: (sweeps x n_obs) samples, row-major
        .def("run", [](SseIsing& s, Rng& r, int sweeps, bool measure) {
            std::vector<double> all, o;
            {
                nb::gil_scoped_release nogil;   // other Python threads run meanwhile (do not touch s or r from them)
                for (int k = 0; k < sweeps; ++k) {
                    s.sweep(r, true);
                    if (measure) { s.measure(o); all.insert(all.end(), o.begin(), o.end()); }
                }
            }
            return to_np(std::move(all));
        }, nb::arg("rng"), nb::arg("sweeps"), nb::arg("measure") = true);

    nb::class_<DisorderSpec>(m, "DisorderSpec")
        .def(nb::init<>())
        .def_rw("dist", &DisorderSpec::dist).def_rw("W", &DisorderSpec::W).def_rw("cutoff", &DisorderSpec::cutoff)
        .def_rw("mean", &DisorderSpec::mean).def_rw("sigma", &DisorderSpec::sigma).def_rw("lo", &DisorderSpec::lo)
        .def_rw("hi", &DisorderSpec::hi).def_rw("value", &DisorderSpec::value);
    m.def("draw_disorder", &draw_disorder, nb::arg("spec"), nb::arg("n"), nb::arg("disorder_seed"), nb::arg("realization"));
    m.def("pyrochlore_local_z", &pyrochlore_local_z);
    m.def("pyrochlore_rtfim", &pyrochlore_rtfim, nb::arg("cluster"), nb::arg("Jzz"), nb::arg("h"), nb::arg("field"), nb::arg("delta"),
          nb::arg("J2") = 0.0, nb::arg("J3a") = 0.0, nb::arg("J3b") = 0.0);
    m.def("pyrochlore_rtfim_measure", &pyrochlore_rtfim_measure, nb::arg("cluster"), nb::arg("field"), nb::arg("J2") = 0.0,
          nb::arg("J3a") = 0.0, nb::arg("J3b") = 0.0);
    // (pairs, displacements) of the "J2", "J3a" or "J3b" bonds, like Cluster.bonds
    m.def("pyrochlore_further_bonds", [](const Cluster& c, const std::string& kind) {
        std::vector<std::pair<int, int>> ij; std::vector<Vec3> d;
        for (auto& b : pyrochlore_further_bonds(c, kind)) { ij.push_back({b.i, b.j}); d.push_back(b.d); }
        return nb::make_tuple(ij, d);
    }, nb::arg("cluster"), nb::arg("kind"));


    // Directed-loop SSE for U(1) XXZ models
    nb::class_<XxzMeasure>(m, "XxzMeasure")
        .def(nb::init<>())
        .def_rw("group", &XxzMeasure::group).def_rw("group_names", &XxzMeasure::group_names)
        .def_rw("stagger", &XxzMeasure::stagger).def_rw("hop_disp", &XxzMeasure::hop_disp)
        .def_rw("super", &XxzMeasure::super).def_rw("dim", &XxzMeasure::dim)
        .def_rw("pair_class", &XxzMeasure::pair_class).def_rw("nclass", &XxzMeasure::nclass)
        .def_rw("pyrochlore", &XxzMeasure::pyrochlore);

    nb::class_<XxzTables>(m, "XxzTables")
        .def(nb::init<const Model&, const XxzMeasure&, double>(), nb::arg("model"), nb::arg("measure") = XxzMeasure(),
             nb::arg("eps") = -1.0)
        .def_ro("N", &XxzTables::N).def_ro("shift", &XxzTables::shift).def_ro("Lambda", &XxzTables::Lambda)
        .def_ro("nsub", &XxzTables::nsub)
        .def_prop_ro("measure", [](const XxzTables& t) { return t.meas; })
        .def_prop_ro("class_size", [](const XxzTables& t) { return t.class_size; })
        .def_prop_ro("bonds", [](const XxzTables& t) {
            std::vector<std::tuple<int, int, int>> o;
            for (auto& b : t.bonds) o.push_back({b.i, b.j, b.type});
            return o;
        })
        .def_prop_ro("n_types", [](const XxzTables& t) { return t.types.size(); })
        // per type: (J, t, hi, hj, eps, C, bounce_weight, max_bounce)
        .def("type_info", [](const XxzTables& t, int k) {
            const auto& y = t.types.at(k);
            return nb::make_tuple(y.J, y.t, y.hi, y.hj, y.eps, y.C, y.bounce_weight, y.max_bounce);
        })
        .def("weights", [](const XxzTables& t, int k) { return std::vector<double>(t.types.at(k).W.begin(), t.types.at(k).W.end()); })
        .def("exit_probs", [](const XxzTables& t, int k, int s, int e) {
            const auto& p = t.types.at(k).P.at(s).at(e);
            return std::vector<double>(p.begin(), p.end());
        })
        .def("obs_names", &XxzTables::obs_names)
        .def("summary", &XxzTables::summary)
        .def("vertex_report", &XxzTables::vertex_report);

    nb::class_<SseXxz>(m, "SseXxz")
        .def(nb::init<const XxzTables&, double>(), nb::keep_alive<1, 2>())
        .def_rw("beta", &SseXxz::beta)
        .def_rw("adapt", &SseXxz::adapt)
        .def_rw("nloops", &SseXxz::nloops)
        .def_rw("loop_cap", &SseXxz::loop_cap)
        .def_ro("n", &SseXxz::n)
        .def_rw("spin", &SseXxz::spin)
        .def_prop_ro("cutoff", [](const SseXxz& s) { return s.ops.size(); })
        .def("randomize", &SseXxz::randomize, nb::arg("rng"), nb::arg("cutoff") = 64)
        .def("presize", &SseXxz::presize)
        .def("sweep", &SseXxz::sweep, nb::arg("rng"), nb::arg("allow_grow") = true)
        .def("measure", [](const SseXxz& s) { std::vector<double> o; s.measure(o); return o; })
        .def("check", &SseXxz::check)
        .def("swap_config", &SseXxz::swap_config)
        .def("reset_stats", &SseXxz::reset_stats)
        .def("stats", [](const SseXxz& s) {
            return nb::make_tuple(s.grow_events, s.loops, s.loop_steps, s.bounces, s.aborts, s.sweeps);
        })
        .def_ro("gsub", &SseXxz::gsub)
        // sweeps updates; returns (samples (sweeps x n_obs), class G (sweeps x nclass), class Czz) as flat arrays
        .def("run", [](SseXxz& s, Rng& r, int sweeps, bool measure, bool corr) {
            std::vector<double> all, ga, ca, o, g, c;
            {
                nb::gil_scoped_release nogil;
                for (int k = 0; k < sweeps; ++k) {
                    s.sweep(r, true);
                    if (measure) { s.measure(o); all.insert(all.end(), o.begin(), o.end()); }
                    if (corr) { s.corr(g, c); ga.insert(ga.end(), g.begin(), g.end()); ca.insert(ca.end(), c.begin(), c.end()); }
                }
            }
            return nb::make_tuple(to_np(std::move(all)), to_np(std::move(ga)), to_np(std::move(ca)));
        }, nb::arg("rng"), nb::arg("sweeps"), nb::arg("measure") = true, nb::arg("corr") = false);

    m.def("find_gauge", [](Model& mm) { return find_gauge(mm); }, nb::arg("model"));
    m.def("xxz_measure", &xxz_measure, nb::arg("cluster"), nb::arg("hop_disp") = std::vector<Vec3>{}, nb::arg("max_corr_n") = 1024);
    m.def("bond_displacements", &bond_displacements, nb::arg("cluster"), nb::arg("shell") = 1);
    m.def("min_image_displacements", &min_image_displacements, nb::arg("cluster"), nb::arg("model"));
    m.def("pyrochlore_bond_displacements", &pyrochlore_bond_displacements, nb::arg("cluster"));

    nb::class_<WormSpec>(m, "WormSpec")
        .def_rw("group", &WormSpec::group).def_rw("group_names", &WormSpec::group_names)
        .def_rw("pyrochlore", &WormSpec::pyrochlore).def_ro("hex_rejected", &WormSpec::hex_rejected)
        .def_rw("ordered", &WormSpec::ordered)
        .def_rw("mw", &WormSpec::mw).def_rw("mnorm", &WormSpec::mnorm).def_rw("nmeas", &WormSpec::nmeas)
        .def_prop_ro("n_hexes", [](const WormSpec& s) { return s.hexes.size(); })
        .def_prop_ro("hexes", [](const WormSpec& s) {
            std::vector<std::tuple<std::array<int, 6>, std::array<std::array<int, 2>, 6>>> o;
            for (auto& h : s.hexes) o.push_back({h.s, h.out});
            return o;
        })
        .def("drop_hexes", [](WormSpec& s) { s.hexes.clear(); });
    m.def("worm_spec", &worm_spec, nb::arg("cluster"), nb::arg("hexagons") = false);
    m.def("worm_spec_plain", &worm_spec_plain, nb::arg("n"));
    nb::class_<WormTables>(m, "WormTables")
        .def(nb::init<const Model&, const WormSpec&>())
        .def_ro("N", &WormTables::N).def_ro("ngroup", &WormTables::ngroup).def_ro("e_const", &WormTables::e_const)
        .def_ro("escale", &WormTables::escale).def_ro("hex_t", &WormTables::hex_t).def_ro("hex_kappa", &WormTables::hex_kappa)
        .def_ro("mu", &WormTables::mu).def_ro("lam", &WormTables::lam).def_ro("has_hop", &WormTables::has_hop)
        .def_ro("has_field", &WormTables::has_field).def_ro("gauge", &WormTables::gauge)
        .def_prop_ro("spec", [](const WormTables& t) { return t.spec; })
        .def("t_of", &WormTables::t_of)
        .def("obs_names", &WormTables::obs_names)
        .def("summary", &WormTables::summary);
    nb::class_<Worm>(m, "Worm")
        .def(nb::init<const WormTables&, double>(), nb::keep_alive<1, 2>())
        .def_ro("beta", &Worm::beta).def_rw("eta", &Worm::eta).def_rw("hex_rate", &Worm::hex_rate)
        .def_rw("lineflip_rate", &Worm::lineflip_rate)
        .def("line_stats", [](const Worm& w) { return nb::make_tuple(w.latt, w.lacc, w.lblk); })
        .def_rw("fieldmove_rate", &Worm::fieldmove_rate)
        .def("field_stats", [](const Worm& w) {
            return nb::make_tuple(w.fatt[0], w.facc[0], w.fatt[1], w.facc[1], w.fatt[2], w.facc[2]);
        })
        .def("sbar", [](const Worm& w) { std::vector<double> o; w.sbar(o); return o; })
        .def_ro("inG", &Worm::inG).def_ro("nk", &Worm::nk).def_ro("S", &Worm::S)
        .def_prop_ro("nfield", &Worm::nfield).def_prop_ro("n_events", &Worm::n_events)
        .def_ro("init_occ", &Worm::init_occ)
        .def("init", &Worm::init, nb::arg("occ"))
        .def("set_beta", &Worm::set_beta)
        .def("check", &Worm::check)
        .def("energy", &Worm::energy)
        .def("compute_S", &Worm::compute_S)
        .def("tau0_stats", &Worm::tau0_stats)
        .def("occ", &Worm::occ)
        .def("reset_stats", &Worm::reset_stats)
        .def("stats", [](const Worm& w) {
            std::vector<uint64_t> a(w.att, w.att + 8), c(w.acc, w.acc + 8), ha(w.hatt, w.hatt + 3), hc(w.hacc, w.hacc + 3), hb(w.hblk, w.hblk + 3);
            return nb::make_tuple(a, c, ha, hc, hb);
        })
        // sweeps x (steps updates); returns the raw per-sweep observables (sweeps x n_obs, flat; WormTables::obs_names).
        // check_every > 0: the structural self-test after every check_every sweeps (raises on failure)
        .def("run", [](Worm& w, Rng& r, int sweeps, int64_t steps, bool measure, int check_every) {
            std::vector<double> all, o;
            WormAcc A;
            {
                nb::gil_scoped_release nogil;
                for (int k = 0; k < sweeps; ++k) {
                    A.clear(w.T->ngroup);
                    w.run(r, steps, measure ? &A : nullptr);
                    if (measure) { w.sample(A, steps, o); all.insert(all.end(), o.begin(), o.end()); }
                    if (check_every > 0 && (k + 1) % check_every == 0) {
                        const std::string e = w.check();
                        if (!e.empty()) throw std::runtime_error("worm check failed at sweep " + std::to_string(k) + ": " + e);
                    }
                }
            }
            return to_np(std::move(all));
        }, nb::arg("rng"), nb::arg("sweeps"), nb::arg("steps"), nb::arg("measure") = true, nb::arg("check_every") = 0);

    nb::class_<IceSampler>(m, "IceSampler")
        .def(nb::init<const Cluster&>(), nb::keep_alive<1, 2>())
        .def_rw("spins", &IceSampler::spins)
        .def("set_ordered", &IceSampler::set_ordered)
        .def("is_ice", &IceSampler::is_ice)
        .def("polarization", &IceSampler::polarization)
        .def("loop_move", &IceSampler::loop_move)
        .def("sample", [](IceSampler& s, Rng& r, int sweeps, std::vector<int> sector, int max_tries) {
            if (sector.empty()) return s.sample(r, sweeps, nullptr, max_tries);
            IVec3 v{sector.at(0), sector.at(1), sector.at(2)};
            return s.sample(r, sweeps, &v, max_tries);
        }, nb::arg("rng"), nb::arg("sweeps"), nb::arg("sector") = std::vector<int>{}, nb::arg("max_tries") = 100000)
        .def("n_flippable_hexagons", &IceSampler::n_flippable_hexagons);

    // ---- stage S7: general directed-loop SSE (qmc/sse_general.hpp) ----
    nb::exception<GsseRefusal>(m, "GsseRefusal", PyExc_RuntimeError);
    nb::class_<GModel>(m, "GModel")
        .def_ro("N", &GModel::N).def_ro("twoS", &GModel::twoS).def_ro("name", &GModel::name)
        .def_ro("spin_model_hash", &GModel::spin_model_hash)
        .def_prop_ro("n_terms", [](const GModel& g) { return g.terms.size(); })
        .def("term_text", &GModel::term_text);
    m.def("read_spin_model", &read_spin_model, nb::arg("json_text"),
          "A spin_model/1 explicit-form document (JSON text) as the general SSE reads it; raises GsseRefusal for the "
          "lattice form, infinite models and shortcut terms (expand them with qmc_suite.spinmodel first)");
    nb::class_<GsseTables>(m, "GsseTables")
        .def(nb::init<const GModel&, double, const std::string&>(), nb::arg("model"), nb::arg("eps") = -1.0,
             nb::arg("pattern") = "gauge")
        .def_ro("N", &GsseTables::N).def_ro("twoS", &GsseTables::twoS).def_ro("shift", &GsseTables::shift)
        .def_ro("constant", &GsseTables::constant).def_ro("Lambda", &GsseTables::Lambda)
        .def_ro("gauge", &GsseTables::gauge).def_ro("gauge_text", &GsseTables::gauge_text).def_ro("u1", &GsseTables::u1)
        .def_ro("pattern", &GsseTables::pattern).def_ro("sectors", &GsseTables::sectors)
        .def_ro("spin_model_hash", &GsseTables::spin_model_hash)
        .def("set_pattern", &GsseTables::set_pattern).def("set_sectors", &GsseTables::set_sectors)
        .def("obs_names", &GsseTables::obs_names).def("summary", &GsseTables::summary)
        .def("vertex_report", &GsseTables::vertex_report).def("hash", &GsseTables::hash)
        .def_prop_ro("bonds", [](const GsseTables& t) {
            std::vector<std::tuple<int, int, int>> v;
            for (auto& b : t.bonds) v.push_back({b.s[0], b.s[1], b.type});
            return v;
        })
        .def_prop_ro("n_types", [](const GsseTables& t) { return t.types.size(); })
        .def("type_info", [](const GsseTables& t, int k) {
            const auto& y = t.types.at(k);
            return nb::make_tuple(y.ns, y.d[0], y.d[1], y.eps, y.C, y.Wmax, y.bounce_weight, y.max_bounce, y.nbonds);
        })
        .def("weights", [](const GsseTables& t, int k) { return t.types.at(k).W; })
        .def("exit_probs", [](const GsseTables& t, int k, int s, int e, int dir) {
            // probabilities (not cumulative) of the 2 nleg exits (x, dir') of state s entered at leg e with dir
            const auto& y = t.types.at(k);
            const int L = y.nleg;
            const double* P = &y.Pc.at(((size_t(s) * L + e) * 2 + dir) * 2 * L);
            std::vector<double> p(2 * L);
            double prev = 0;
            for (int x = 0; x < 2 * L; ++x) { p[x] = P[x] - prev; prev = P[x]; }
            return p;
        })
        .def("open_exit_probs", [](const GsseTables& t, int k, int s, int e, int dir) {
            // open loops: the 2 nleg exits and death (last) of state s entered at leg e with dir
            const auto& y = t.types.at(k);
            const int L = y.nleg;
            const double* P = &y.Pd.at(((size_t(s) * L + e) * 2 + dir) * (2 * L + 1));
            std::vector<double> p(2 * L + 1);
            double prev = 0;
            for (int x = 0; x <= 2 * L; ++x) { p[x] = P[x] - prev; prev = P[x]; }
            return p;
        })
        .def("birth_probs", [](const GsseTables& t, int k, int s) {
            // open loops: birth from state s at the 2 nleg exits, last = no loop
            const auto& y = t.types.at(k);
            const int L = y.nleg;
            const double* P = &y.Pb.at(size_t(s) * (2 * L + 1));
            std::vector<double> p(2 * L + 1);
            double prev = 0;
            for (int x = 0; x <= 2 * L; ++x) { p[x] = P[x] - prev; prev = P[x]; }
            return p;
        })
        .def_ro("has_odd", &GsseTables::has_odd);
    nb::class_<SseGeneral>(m, "SseGeneral")
        .def(nb::init<const GsseTables&, double>(), nb::keep_alive<1, 2>())
        .def_rw("beta", &SseGeneral::beta).def_rw("adapt", &SseGeneral::adapt).def_rw("nloops", &SseGeneral::nloops)
        .def_rw("loop_cap", &SseGeneral::loop_cap).def_ro("n", &SseGeneral::n).def_rw("q", &SseGeneral::q)
        .def_prop_ro("cutoff", [](const SseGeneral& s) { return s.ops.size(); })
        .def_prop_ro("undo_capacity", &SseGeneral::undo_capacity)
        .def("randomize", &SseGeneral::randomize, nb::arg("rng"), nb::arg("cutoff") = 64)
        .def("sweep", &SseGeneral::sweep, nb::arg("rng"), nb::arg("allow_grow") = true)
        .def("measure", [](const SseGeneral& s) { std::vector<double> o; s.measure(o); return o; })
        .def("check", &SseGeneral::check).def("reset_stats", &SseGeneral::reset_stats)
        .def("stats", [](const SseGeneral& s) {
            return nb::make_tuple(s.grow_events, s.loops, s.loop_steps, s.bounces, s.aborts, s.sweeps, s.nostart);
        })
        // sweeps updates; returns the samples (sweeps x n_obs) as a flat array
        .def("run", [](SseGeneral& s, Rng& r, int sweeps, bool measure) {
            std::vector<double> all, o;
            {
                nb::gil_scoped_release nogil;
                for (int k = 0; k < sweeps; ++k) {
                    s.sweep(r, true);
                    if (measure) { s.measure(o); all.insert(all.end(), o.begin(), o.end()); }
                }
            }
            return to_np(std::move(all));
        }, nb::arg("rng"), nb::arg("sweeps"), nb::arg("measure") = true);
}
