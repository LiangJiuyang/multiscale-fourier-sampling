#pragma once
// data_file_util.h -- LAMMPS data-file reader for the standalone tests (test code, not production).
// Copied verbatim from bench_fftbox.cpp's parse_data_file (lines 131-197), itself cribbed from
// rbdmk_benchmark/bench/force_variance.cpp: the Atoms section's style tag decides the charge
// column ("Atoms # full" -> id mol type q x y z); an untagged section is refused rather than
// guessed (the force_variance atom_style bug). Coordinates are shifted by lo and wrapped into
// [0, box). Namespaced so it cannot collide with tree_test_util.h's own Config.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace datafile {
struct Config {
  double box[3] = {0, 0, 0};
  int N = 0;
  std::vector<double> q, x;
};

inline bool parse_data_file(const std::string& path, Config& cfg) {
  std::ifstream in(path);
  if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(line);
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  int natoms = 0;
  size_t atoms_line = std::string::npos;
  for (size_t i = 0; i < lines.size(); ++i) {
    std::istringstream iss(lines[i]);
    std::vector<std::string> tok;
    std::string t;
    while (iss >> t) tok.push_back(t);
    if (tok.size() >= 2 && tok[1] == "atoms") natoms = std::atoi(tok[0].c_str());
    const char* ax[3][2] = {{"xlo", "xhi"}, {"ylo", "yhi"}, {"zlo", "zhi"}};
    for (int d = 0; d < 3; ++d)
      if (tok.size() >= 4 && tok[2] == ax[d][0] && tok[3] == ax[d][1]) {
        lo[d] = std::atof(tok[0].c_str());
        hi[d] = std::atof(tok[1].c_str());
      }
    if (!tok.empty() && tok[0] == "Atoms" && atoms_line == std::string::npos) atoms_line = i;
  }
  if (natoms <= 0 || atoms_line == std::string::npos) {
    std::fprintf(stderr, "no atoms / no Atoms section in %s\n", path.c_str());
    return false;
  }
  int qcol = 2;
  {
    const std::string& al = lines[atoms_line];
    const size_t h = al.find('#');
    if (h == std::string::npos) {
      std::fprintf(stderr, "UNTAGGED Atoms section in %s -- refusing to guess the style\n",
                   path.c_str());
      return false;
    }
    const std::string tag = al.substr(h + 1);
    if (tag.find("full") != std::string::npos || tag.find("molecular") != std::string::npos)
      qcol = 3;
    else if (tag.find("charge") != std::string::npos) qcol = 2;
    else { std::fprintf(stderr, "unsupported style '%s'\n", al.c_str()); return false; }
  }
  for (int d = 0; d < 3; ++d) cfg.box[d] = hi[d] - lo[d];
  cfg.N = natoms;
  cfg.q.assign(natoms, 0.0);
  cfg.x.assign(3 * (size_t) natoms, 0.0);
  int nread = 0;
  for (size_t i = atoms_line + 1; i < lines.size() && nread < natoms; ++i) {
    std::istringstream iss(lines[i]);
    std::vector<double> v;
    double d;
    while (iss >> d) v.push_back(d);
    if (v.size() < (size_t) qcol + 4) continue;
    const int idx = (int) std::lround(v[0]) - 1;
    if (idx < 0 || idx >= natoms) { std::fprintf(stderr, "bad id\n"); return false; }
    cfg.q[idx] = v[qcol];
    for (int k = 0; k < 3; ++k) {
      const double xx = v[qcol + 1 + k] - lo[k];
      cfg.x[3 * (size_t) idx + k] = xx - cfg.box[k] * std::floor(xx / cfg.box[k]);
    }
    ++nread;
  }
  if (nread != natoms) { std::fprintf(stderr, "read %d of %d atoms\n", nread, natoms); return false; }
  return true;
}

}    // namespace datafile
