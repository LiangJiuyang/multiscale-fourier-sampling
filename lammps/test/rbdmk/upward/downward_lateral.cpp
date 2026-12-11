#include "downward_lateral.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace upward {

namespace {

inline int checked_count(long long words, const char *what)
{
  if (words > 2000000000LL) {
    std::fprintf(stderr, "downward: %s block of %lld complex words exceeds "
                         "the int message count\n",
                 what, words);
    std::abort();
  }
  return (int)words;
}

}  // namespace

LateralExchange::~LateralExchange()
{
  if (graph_ != MPI_COMM_NULL) MPI_Comm_free(&graph_);
}

long long LateralExchange::unique_remote_blocks() const
{
  long long n = 0;
  for (const PeerList &r : recvs_) n += (long long)r.count();
  return n;
}

void LateralExchange::build(const Geometry &g, int lev, int me, int M,
                            MPI_Comm comm)
{
  lev_ = lev;
  me_ = me;
  M_ = M;
  owned_ = g.owned_box(lev, me);
  sends_.clear();
  recvs_.clear();
  srcdesc_.clear();
  rec_.clear();

  const int n[3] = {g.ncell(lev, 0), g.ncell(lev, 1), g.ncell(lev, 2)};

  // ---- what I need from whom -------------------------------------------
  // Unique remote source nodes, grouped by owner. A node may feed many of my
  // targets through different offsets; it still crosses the wire once.
  std::unordered_map<int, std::vector<long long>> need;
  for (int i = owned_.a[0].lo; i < owned_.a[0].hi; ++i)
    for (int j = owned_.a[1].lo; j < owned_.a[1].hi; ++j)
      for (int k = owned_.a[2].lo; k < owned_.a[2].hi; ++k)
        for (int s = 0; s < kStencil; ++s) {
          int dx, dy, dz, sx, sy, sz;
          stencil_offset(s, dx, dy, dz);
          const int bi = wrap_index(i + dx, n[0], sx);
          const int bj = wrap_index(j + dy, n[1], sy);
          const int bk = wrap_index(k + dz, n[2], sz);
          const int o = g.node_owner(lev, bi, bj, bk);
          if (o == me) continue;
          need[o].push_back(g.node_id(lev, bi, bj, bk));
        }
  auto finish_list = [&](std::unordered_map<int, std::vector<long long>> &src,
                         std::vector<PeerList> &out) {
    for (auto &kv : src) {
      std::vector<long long> &v = kv.second;
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
      PeerList p;
      p.peer = kv.first;
      p.ids = v;
      p.ijk.resize(3 * v.size());
      for (size_t t = 0; t < v.size(); ++t) {
        const long long id = v[t];
        p.ijk[3 * t + 2] = (int)(id % n[2]);
        p.ijk[3 * t + 1] = (int)((id / n[2]) % n[1]);
        p.ijk[3 * t + 0] = (int)(id / ((long long)n[2] * n[1]));
      }
      out.push_back(std::move(p));
    }
    std::sort(out.begin(), out.end(),
              [](const PeerList &a, const PeerList &b) { return a.peer < b.peer; });
  };
  finish_list(need, recvs_);

  // ---- what others need from me ----------------------------------------
  // Derived locally by the mirror rule: peer p needs my node B iff some target
  // A owned by p has B in its stencil, i.e. A = wrap(B - delta). Both sides
  // sort by node id, so the sender's list for p and p's list from me agree in
  // content and order with nothing exchanged.
  std::unordered_map<int, std::vector<long long>> give;
  for (int i = owned_.a[0].lo; i < owned_.a[0].hi; ++i)
    for (int j = owned_.a[1].lo; j < owned_.a[1].hi; ++j)
      for (int k = owned_.a[2].lo; k < owned_.a[2].hi; ++k)
        for (int s = 0; s < kStencil; ++s) {
          int dx, dy, dz, sx, sy, sz;
          stencil_offset(s, dx, dy, dz);
          const int ai = wrap_index(i - dx, n[0], sx);
          const int aj = wrap_index(j - dy, n[1], sy);
          const int ak = wrap_index(k - dz, n[2], sz);
          const int o = g.node_owner(lev, ai, aj, ak);
          if (o == me) continue;
          give[o].push_back(g.node_id(lev, i, j, k));
        }
  finish_list(give, sends_);

  size_t off = 0;
  for (PeerList &p : sends_) {
    p.offset = off;
    off += p.count() * (size_t)M;
  }
  sbuf_.assign(off, cplx(0.0, 0.0));
  off = 0;
  for (PeerList &p : recvs_) {
    p.offset = off;
    off += p.count() * (size_t)M;
  }
  rbuf_.assign(off, cplx(0.0, 0.0));
  reqs_.resize(sends_.size() + recvs_.size());

  // ---- source descriptors and interaction records ----------------------
  // node id -> index in srcdesc_. Setup only; the timed loop indexes directly.
  std::unordered_map<long long, int> srcmap;
  for (const PeerList &r : recvs_)
    for (size_t t = 0; t < r.count(); ++t) {
      SrcDesc d;
      d.local = false;
      d.offset = r.offset + t * (size_t)M;
      srcmap[r.ids[t]] = (int)srcdesc_.size();
      srcdesc_.push_back(d);
    }

  std::vector<Record> local_rec, remote_rec;
  const int e1 = owned_.a[1].extent(), e2 = owned_.a[2].extent();
  for (int i = owned_.a[0].lo; i < owned_.a[0].hi; ++i)
    for (int j = owned_.a[1].lo; j < owned_.a[1].hi; ++j)
      for (int k = owned_.a[2].lo; k < owned_.a[2].hi; ++k) {
        const int tgt = (int)(((long long)(i - owned_.a[0].lo) * e1 +
                               (j - owned_.a[1].lo)) *
                                  e2 +
                              (k - owned_.a[2].lo));
        for (int s = 0; s < kStencil; ++s) {
          int dx, dy, dz, sx, sy, sz;
          stencil_offset(s, dx, dy, dz);
          const int bi = wrap_index(i + dx, n[0], sx);
          const int bj = wrap_index(j + dy, n[1], sy);
          const int bk = wrap_index(k + dz, n[2], sz);
          const short shift = (short)stencil_index(sx, sy, sz);
          const long long id = g.node_id(lev, bi, bj, bk);
          Record r;
          r.tgt = tgt;
          r.soff = (short)s;
          r.shift = shift;
          if (g.node_owner(lev, bi, bj, bk) == me) {
            auto it = srcmap.find(id);
            if (it == srcmap.end()) {
              SrcDesc d;
              d.local = true;
              d.i = bi;
              d.j = bj;
              d.k = bk;
              it = srcmap.emplace(id, (int)srcdesc_.size()).first;
              srcdesc_.push_back(d);
            }
            r.src = it->second;
            local_rec.push_back(r);
          } else {
            r.src = srcmap.at(id);
            remote_rec.push_back(r);
          }
        }
      }
  nlocal_ = (long long)local_rec.size();
  rec_ = std::move(local_rec);
  rec_.insert(rec_.end(), remote_rec.begin(), remote_rec.end());
  srcptr_.resize(srcdesc_.size());

  // ---- neighbourhood collective ----------------------------------------
  // One static distributed graph per level over the unique remote peers.
  if (graph_ != MPI_COMM_NULL) MPI_Comm_free(&graph_);
  std::vector<int> src, dst, sw, dw;
  for (const PeerList &r : recvs_) { src.push_back(r.peer); sw.push_back(1); }
  for (const PeerList &p : sends_) { dst.push_back(p.peer); dw.push_back(1); }
  MPI_Dist_graph_create_adjacent(
      comm, (int)src.size(), src.empty() ? MPI_UNWEIGHTED : src.data(),
      sw.empty() ? MPI_UNWEIGHTED : sw.data(), (int)dst.size(),
      dst.empty() ? MPI_UNWEIGHTED : dst.data(),
      dw.empty() ? MPI_UNWEIGHTED : dw.data(), MPI_INFO_NULL, 0, &graph_);
  nb_sendcounts_.resize(sends_.size());
  nb_sdispls_.resize(sends_.size());
  nb_recvcounts_.resize(recvs_.size());
  nb_rdispls_.resize(recvs_.size());
  for (size_t t = 0; t < sends_.size(); ++t) {
    nb_sendcounts_[t] = checked_count((long long)sends_[t].count() * M, "nb send");
    nb_sdispls_[t] = (int)sends_[t].offset;
  }
  for (size_t t = 0; t < recvs_.size(); ++t) {
    nb_recvcounts_[t] = checked_count((long long)recvs_[t].count() * M, "nb recv");
    nb_rdispls_[t] = (int)recvs_[t].offset;
  }
}

void LateralExchange::resolve(const NodeField &Q)
{
  for (size_t t = 0; t < srcdesc_.size(); ++t) {
    const SrcDesc &d = srcdesc_[t];
    srcptr_[t] = d.local ? Q.at(d.i, d.j, d.k) : rbuf_.data() + d.offset;
  }
}

void LateralExchange::accumulate(const O2ITable &w, const ImagePhase &ph,
                                 NodeField &I, long long first, long long last)
{
  const int M = M_;
  const bool trivial = ph.trivial();
  for (long long t = first; t < last; ++t) {
    const Record &r = rec_[(size_t)t];
    cplx *acc = I.at_slot(r.tgt);
    const cplx *Q = srcptr_[(size_t)r.src];
    const cplx *W = w.w(lev_, r.soff);
    if (trivial) {
      // The image phase is exactly 1 for the commensurate mode set; skipping
      // it saves a complex multiply per mode per record. The general path
      // below stays in place for the incommensurate case.
      for (int m = 0; m < M; ++m) acc[m] += W[m] * Q[m];
    } else {
      const cplx *P = ph.p(r.shift);
      for (int m = 0; m < M; ++m) acc[m] += W[m] * P[m] * Q[m];
    }
  }
}

void LateralExchange::run(const O2ITable &w, const ImagePhase &ph,
                          const NodeField &Q, NodeField &I, MPI_Comm comm,
                          int tag, Exchange mode, LateralStats &st)
{
  const int M = M_;
  I.zero();
  resolve(Q);

  double t0 = MPI_Wtime();
  for (const PeerList &p : sends_) {
    cplx *out = sbuf_.data() + p.offset;
    size_t off = 0;
    for (size_t t = 0; t < p.count(); ++t) {
      const cplx *src = Q.at(p.ijk[3 * t], p.ijk[3 * t + 1], p.ijk[3 * t + 2]);
      for (int m = 0; m < M; ++m) out[off + m] = src[m];
      off += (size_t)M;
    }
  }
  st.t_pack += MPI_Wtime() - t0;

  int nreq = 0;
  if (mode == Exchange::P2P) {
    for (const PeerList &r : recvs_) {
      MPI_Irecv(rbuf_.data() + r.offset,
                checked_count((long long)r.count() * M, "recv"),
                MPI_C_DOUBLE_COMPLEX, r.peer, tag, comm, &reqs_[nreq++]);
      ++st.msgs_recv;
      st.words_recv += (long long)r.count() * M;
    }
    for (const PeerList &p : sends_) {
      MPI_Isend(sbuf_.data() + p.offset,
                checked_count((long long)p.count() * M, "send"),
                MPI_C_DOUBLE_COMPLEX, p.peer, tag, comm, &reqs_[nreq++]);
      ++st.msgs_sent;
      st.words_sent += (long long)p.count() * M;
    }
  }

  MPI_Request nbreq = MPI_REQUEST_NULL;
  if (mode == Exchange::Neighbor) {
    MPI_Ineighbor_alltoallv(sbuf_.data(), nb_sendcounts_.data(),
                            nb_sdispls_.data(), MPI_C_DOUBLE_COMPLEX,
                            rbuf_.data(), nb_recvcounts_.data(),
                            nb_rdispls_.data(), MPI_C_DOUBLE_COMPLEX, graph_,
                            &nbreq);
    for (const PeerList &r : recvs_) {
      ++st.msgs_recv;
      st.words_recv += (long long)r.count() * M;
    }
    for (const PeerList &p : sends_) {
      ++st.msgs_sent;
      st.words_sent += (long long)p.count() * M;
    }
  }

  // Local O2I while the exchange is in flight. Whether this actually overlaps
  // is measured, not assumed -- see the bench's overlap probe.
  t0 = MPI_Wtime();
  accumulate(w, ph, I, 0, nlocal_);
  st.t_local += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (mode == Exchange::P2P) {
    if (nreq) MPI_Waitall(nreq, reqs_.data(), MPI_STATUSES_IGNORE);
  } else {
    MPI_Wait(&nbreq, MPI_STATUS_IGNORE);
  }
  st.t_wait += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  accumulate(w, ph, I, nlocal_, (long long)rec_.size());
  st.t_remote += MPI_Wtime() - t0;

  st.peers_send += (int)sends_.size();
  st.peers_recv += (int)recvs_.size();
  if ((int)sends_.size() > st.max_peers_send)
    st.max_peers_send = (int)sends_.size();
  if ((int)recvs_.size() > st.max_peers_recv)
    st.max_peers_recv = (int)recvs_.size();
  st.unique_blocks_recv += unique_remote_blocks();
  st.records_local += nlocal_;
  st.records_remote += (long long)rec_.size() - nlocal_;
}


// ---------------------------------------------------------------------------
// Overlap probes (plan section 12).

double LateralExchange::probe_exchange_only(const NodeField &Q, MPI_Comm comm,
                                            int tag, Exchange mode)
{
  const int M = M_;
  MPI_Barrier(comm);
  const double t0 = MPI_Wtime();
  for (const PeerList &p : sends_) {
    cplx *out = sbuf_.data() + p.offset;
    size_t off = 0;
    for (size_t t = 0; t < p.count(); ++t) {
      const cplx *src = Q.at(p.ijk[3 * t], p.ijk[3 * t + 1], p.ijk[3 * t + 2]);
      for (int m = 0; m < M; ++m) out[off + m] = src[m];
      off += (size_t)M;
    }
  }
  if (mode == Exchange::P2P) {
    int nreq = 0;
    for (const PeerList &r : recvs_)
      MPI_Irecv(rbuf_.data() + r.offset, checked_count((long long)r.count() * M, "recv"),
                MPI_C_DOUBLE_COMPLEX, r.peer, tag, comm, &reqs_[nreq++]);
    for (const PeerList &p : sends_)
      MPI_Isend(sbuf_.data() + p.offset, checked_count((long long)p.count() * M, "send"),
                MPI_C_DOUBLE_COMPLEX, p.peer, tag, comm, &reqs_[nreq++]);
    if (nreq) MPI_Waitall(nreq, reqs_.data(), MPI_STATUSES_IGNORE);
  } else {
    MPI_Request req = MPI_REQUEST_NULL;
    MPI_Ineighbor_alltoallv(sbuf_.data(), nb_sendcounts_.data(),
                            nb_sdispls_.data(), MPI_C_DOUBLE_COMPLEX,
                            rbuf_.data(), nb_recvcounts_.data(),
                            nb_rdispls_.data(), MPI_C_DOUBLE_COMPLEX, graph_,
                            &req);
    MPI_Wait(&req, MPI_STATUS_IGNORE);
  }
  return MPI_Wtime() - t0;
}

double LateralExchange::probe_local_only(const O2ITable &w,
                                         const ImagePhase &ph,
                                         const NodeField &Q, NodeField &I)
{
  I.zero();
  resolve(Q);
  const double t0 = MPI_Wtime();
  accumulate(w, ph, I, 0, nlocal_);
  return MPI_Wtime() - t0;
}


double LateralExchange::probe_full(const O2ITable &w, const ImagePhase &ph,
                                   const NodeField &Q, NodeField &I,
                                   MPI_Comm comm, int tag, Exchange mode)
{
  LateralStats sink;
  MPI_Barrier(comm);
  const double t0 = MPI_Wtime();
  run(w, ph, Q, I, comm, tag, mode, sink);
  return MPI_Wtime() - t0;
}

}  // namespace upward
