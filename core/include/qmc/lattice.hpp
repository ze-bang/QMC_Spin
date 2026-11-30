// Lattice layer: unit cells, integer supercells, bonds by neighbour shell, and for the pyrochlore its tetrahedra,
// contractible loops (classified by type) and two site orders common in other pyrochlore codes.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace qmc {

using Vec3 = std::array<double, 3>;
using IVec3 = std::array<int, 3>;
using IMat3 = std::array<IVec3, 3>;

struct UnitCell {
    std::string name;
    int dim = 3;
    std::array<Vec3, 3> a{};          // primitive vectors (rows); unused dimensions get a unit vector
    std::vector<Vec3> basis;          // basis positions (cartesian)
};

// chain, square, triangular, honeycomb, kagome, pyrochlore (cubic lattice constant 1, fcc primitive vectors)
UnitCell unit_cell(const std::string& name);

struct Bond {
    int i, j;
    Vec3 d;                           // displacement r_j - r_i of this image
};

// Loop type codes: 0 hexagon, 1 eight-site, 2 two-hexagon (site-sharing) ten-site, 3 irreducible (chain) ten-site,
// -1 unclassified.
struct Loop {
    std::vector<int> sites;           // cyclic order, consecutive sites share a tetrahedron
    int type = -1;
    bool winding = false;
};

class Cluster {
public:
    Cluster(const UnitCell& uc, const IMat3& M);
    // "pyrochlore:L=2" (L^3 conventional cubes, N = 16 L^3), "pyrochlore:N=64" (the cubic-symmetric clusters
    // with 16/32/64/128 sites, or 16 L^3), "<lattice>:L=6" (L x L [x L] diagonal), "<lattice>:M=a,b,c;d,e,f;g,h,i".
    static Cluster named(const std::string& spec);

    UnitCell uc;
    IMat3 M{};
    int ncell = 0, n = 0;
    std::vector<IVec3> cell;          // integer primitive coordinates of each cell (reduced)
    std::vector<Vec3> pos;            // site positions
    std::vector<int> sub;             // basis index of each site; site = cell_index * nbasis + sub

    int site(IVec3 c, int b) const;   // any integer cell -> site index (periodic)
    Vec3 min_image(Vec3 d) const;
    std::vector<double> shell_distances(int nshell) const;
    std::vector<Bond> bonds(int shell) const;   // each (pair, image) once; throws on self-bonds

    // pyrochlore only
    std::vector<std::array<int, 4>> tets;       // up tetrahedra (cell order), then down tetrahedra
    std::vector<std::array<int, 2>> site_tets;  // {up, down}
    std::vector<Loop> loops(int max_len) const; // all simple cycles of the tetrahedron graph up to max_len sites
    // Site orders used by other pyrochlore codes: p[k] = the index here of site k of that order.
    //   "cubic":          the L^3 conventional cubes (cx, cy, cz, outermost first), then the 4 fcc points of the cube,
    //                     then the 4 sublattices (needs an L^3 conventional-cube cluster);
    //   "primitive_scan": the primitive cells in the order a box scan i, j, k = -R..R first reaches them, then the 4
    //                     sublattices (any cluster).
    std::vector<int> site_order(const std::string& name) const;
    bool is_pyrochlore() const { return uc.name == "pyrochlore"; }

private:
    std::array<std::array<double, 3>, 3> Minv_{};   // inverse of M (real)
    std::array<Vec3, 3> T_{}, Tinv_{};             // superlattice vectors (rows) and inverse
    std::map<IVec3, int> cell_index_;
    IVec3 reduce(IVec3 c) const;
    void build_pyrochlore();
};

// Ice manifold sampler for the pyrochlore: short-loop algorithm on the tetrahedron graph. Uniform over
// all 2-in-2-out states when winding loops are allowed; with allow_winding = false the polarization sector is kept.
class Rng;
class IceSampler {
public:
    explicit IceSampler(const Cluster& c);
    const Cluster& cl;
    std::vector<int8_t> spins;        // S^z = spins / 2

    void set_ordered();               // sublattices 0,1 up and 2,3 down: an ice state
    bool is_ice() const;
    IVec3 polarization() const;       // sum_i s_i e_sub(i), e = 8 (SUB_b - (1,1,1)/8), integer
    // One loop update. Returns the loop length if flipped, 0 if rejected (winding loop with allow_winding false).
    int loop_move(Rng& rng, bool allow_winding);
    // sweeps x N/2 loop moves (with winding loops), then, if a sector is given, continue until it is reached and
    // decorrelate inside it with contractible loops only. Returns false if max_tries sweeps did not reach it.
    bool sample(Rng& rng, int sweeps, const IVec3* sector = nullptr, int max_tries = 100000);
    int n_flippable_hexagons(const std::vector<Loop>& hexes) const;

private:
    std::vector<int> visit_;          // scratch: index on the path of each tetrahedron, -2 if unvisited
};

}  // namespace qmc
