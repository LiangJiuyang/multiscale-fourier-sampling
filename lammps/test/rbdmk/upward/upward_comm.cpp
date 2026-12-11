#include "upward_comm.h"

#include <cstdio>
#include <cstdlib>

namespace upward {

namespace {

template <class F>
inline void for_box(const Box3 &b, F f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

// Blocks are addressed as MPI_C_DOUBLE_COMPLEX counts; guard the int cast.
inline int checked_count(long long words, const char *what)
{
  if (words > 2000000000LL) {
    std::fprintf(stderr, "upward: %s block of %lld complex words exceeds the "
                         "int message count\n",
                 what, words);
    std::abort();
  }
  return (int)words;
}

// Lay peer blocks out back to back and size the buffer.
size_t assign_offsets(std::vector<PeerBlock> &blocks, int M)
{
  size_t off = 0;
  for (PeerBlock &b : blocks) {
    b.offset = off;
    off += (size_t)b.count * M;
  }
  return off;
}

}  // namespace

// ---------------------------------------------------------------------------

void ReduceExchange::build(const Geometry &g, int lev, int me, int M)
{
  lev_ = lev;
  me_ = me;
  M_ = M;
  owned_ = g.owned_box(lev, me);
  touch_ = g.touch_box(lev, me);
  local_ = intersect(touch_, owned_);
  sends_.clear();
  recvs_.clear();

  // O(P) scan, setup only. The peer sets are in fact rank-space boxes (the
  // per-axis owner index is monotone in the cell index), so this could be
  // O(peers); the scan is kept because it is obviously correct and never runs
  // on a timed path.
  const int nr = g.nranks();
  for (int q = 0; q < nr; ++q) {
    if (q == me) continue;
    const Box3 s = intersect(touch_, g.owned_box(lev, q));
    if (!s.empty()) sends_.push_back(PeerBlock{q, s, 0, s.count()});
    const Box3 r = intersect(owned_, g.touch_box(lev, q));
    if (!r.empty()) recvs_.push_back(PeerBlock{q, r, 0, r.count()});
  }

  sbuf_.resize(assign_offsets(sends_, M));
  rbuf_.resize(assign_offsets(recvs_, M));
  reqs_.resize(sends_.size() + recvs_.size());

  // Fan-in: distinct remote producers of the node that has the most of them.
  max_fanin_ = 0;
  for_box(owned_, [&](int i, int j, int k) {
    const Box3 pb = g.producer_box(lev, i, j, k);
    int n = (int)pb.count();
    int mc[3];
    g.rank_coords(me, mc);
    if (pb.contains(mc[0], mc[1], mc[2])) --n;
    if (n > max_fanin_) max_fanin_ = n;
  });
}

void ReduceExchange::run(const NodeField &src, NodeField &dst, MPI_Comm comm,
                         int tag, CommStats &st)
{
  const int M = M_;
  double t0 = MPI_Wtime();
  dst.zero();

  // Contributions I both produce and own never touch the wire.
  for_box(local_, [&](int i, int j, int k) {
    cplx *d = dst.at(i, j, k);
    const cplx *s = src.at(i, j, k);
    for (int m = 0; m < M; ++m) d[m] += s[m];
  });
  st.t_local += MPI_Wtime() - t0;

  int nreq = 0;
  for (const PeerBlock &r : recvs_) {
    MPI_Irecv(rbuf_.data() + r.offset, checked_count(r.count * M, "recv"),
              MPI_C_DOUBLE_COMPLEX, r.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_recv;
    st.words_recv += r.count * M;
    st.nodes_recv += r.count;
  }

  t0 = MPI_Wtime();
  for (const PeerBlock &s : sends_) {
    cplx *out = sbuf_.data() + s.offset;
    size_t w = 0;
    for_box(s.nodes, [&](int i, int j, int k) {
      const cplx *p = src.at(i, j, k);
      bool allzero = true;
      for (int m = 0; m < M; ++m) {
        out[w + m] = p[m];
        if (p[m] != cplx(0.0, 0.0)) allzero = false;
      }
      if (allzero) ++st.zero_nodes_sent;
      w += M;
    });
    MPI_Isend(out, checked_count(s.count * M, "send"), MPI_C_DOUBLE_COMPLEX,
              s.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_sent;
    st.words_sent += s.count * M;
    st.nodes_sent += s.count;
  }
  st.t_pack += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (nreq) MPI_Waitall(nreq, reqs_.data(), MPI_STATUSES_IGNORE);
  st.t_wait += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  for (const PeerBlock &r : recvs_) {
    const cplx *in = rbuf_.data() + r.offset;
    size_t w = 0;
    for_box(r.nodes, [&](int i, int j, int k) {
      cplx *d = dst.at(i, j, k);
      for (int m = 0; m < M; ++m) d[m] += in[w + m];
      w += M;
    });
  }
  st.t_unpack += MPI_Wtime() - t0;

  st.peers_sent += (int)sends_.size();
  st.peers_recv += (int)recvs_.size();
  if (max_fanin_ > st.max_fanin) st.max_fanin = max_fanin_;
}

// ---------------------------------------------------------------------------

void UpwardExchange::build(const Geometry &g, int plev, int me, int M)
{
  plev_ = plev;
  me_ = me;
  M_ = M;
  childbox_ = g.owned_box(plev + 1, me);
  pbox_ = parent_box(childbox_);
  owned_ = g.owned_box(plev, me);
  local_ = intersect(pbox_, owned_);
  ppart_.init(pbox_, M);
  sends_.clear();
  recvs_.clear();

  const int nr = g.nranks();
  for (int q = 0; q < nr; ++q) {
    if (q == me) continue;
    // I send peer q the parent partials for parents q owns and I have a child of.
    const Box3 s = intersect(pbox_, g.owned_box(plev, q));
    if (!s.empty()) sends_.push_back(PeerBlock{q, s, 0, s.count()});
    // I receive from q the parents I own that q has a child of. Derived from
    // q's owned child box by the same deterministic rule -- no metadata is
    // exchanged, which is the point of plan section 7.
    const Box3 r = intersect(owned_, parent_box(g.owned_box(plev + 1, q)));
    if (!r.empty()) recvs_.push_back(PeerBlock{q, r, 0, r.count()});
  }

  sbuf_.resize(assign_offsets(sends_, M));
  rbuf_.resize(assign_offsets(recvs_, M));
  reqs_.resize(sends_.size() + recvs_.size());

  // Fan-in: distinct remote owners among a parent's 8 children. This is the
  // quantity plan section 13 claims stays bounded by 8.
  max_fanin_ = 0;
  for_box(owned_, [&](int i, int j, int k) {
    int seen[8];
    int n = 0;
    for (int bx = 0; bx < 2; ++bx)
      for (int by = 0; by < 2; ++by)
        for (int bz = 0; bz < 2; ++bz) {
          const int o = g.node_owner(plev + 1, 2 * i + bx, 2 * j + by, 2 * k + bz);
          if (o == me) continue;
          bool dup = false;
          for (int t = 0; t < n; ++t)
            if (seen[t] == o) dup = true;
          if (!dup) seen[n++] = o;
        }
    if (n > max_fanin_) max_fanin_ = n;
  });
}

void UpwardExchange::run(const Geometry &g, const PhaseTables &ph,
                         const NodeField &children, NodeField &parent,
                         MPI_Comm comm, int tag, CommStats &st)
{
  (void)g;
  const int M = M_;
  double t0 = MPI_Wtime();
  ppart_.zero();

  // Translate my owned children and pre-sum siblings into one partial per
  // parent, so what goes on the wire is one parent partial per source rank
  // rather than one message per child (plan section 6).
  const cplx *T = ph.translate(plev_);
  for_box(childbox_, [&](int ci, int cj, int ck) {
    const int oct = ((ci & 1) << 2) | ((cj & 1) << 1) | (ck & 1);
    const cplx *t = T + (size_t)oct * M;
    const cplx *q = children.at(ci, cj, ck);
    cplx *acc = ppart_.at(ci >> 1, cj >> 1, ck >> 1);
    for (int m = 0; m < M; ++m) acc[m] += t[m] * q[m];
  });

  parent.zero();
  for_box(local_, [&](int i, int j, int k) {
    cplx *d = parent.at(i, j, k);
    const cplx *s = ppart_.at(i, j, k);
    for (int m = 0; m < M; ++m) d[m] += s[m];
  });
  st.t_local += MPI_Wtime() - t0;

  int nreq = 0;
  for (const PeerBlock &r : recvs_) {
    MPI_Irecv(rbuf_.data() + r.offset, checked_count(r.count * M, "recv"),
              MPI_C_DOUBLE_COMPLEX, r.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_recv;
    st.words_recv += r.count * M;
    st.nodes_recv += r.count;
  }

  t0 = MPI_Wtime();
  for (const PeerBlock &s : sends_) {
    cplx *out = sbuf_.data() + s.offset;
    size_t w = 0;
    for_box(s.nodes, [&](int i, int j, int k) {
      const cplx *p = ppart_.at(i, j, k);
      bool allzero = true;
      for (int m = 0; m < M; ++m) {
        out[w + m] = p[m];
        if (p[m] != cplx(0.0, 0.0)) allzero = false;
      }
      if (allzero) ++st.zero_nodes_sent;
      w += M;
    });
    MPI_Isend(out, checked_count(s.count * M, "send"), MPI_C_DOUBLE_COMPLEX,
              s.peer, tag, comm, &reqs_[nreq++]);
    ++st.msgs_sent;
    st.words_sent += s.count * M;
    st.nodes_sent += s.count;
  }
  st.t_pack += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (nreq) MPI_Waitall(nreq, reqs_.data(), MPI_STATUSES_IGNORE);
  st.t_wait += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  for (const PeerBlock &r : recvs_) {
    const cplx *in = rbuf_.data() + r.offset;
    size_t w = 0;
    for_box(r.nodes, [&](int i, int j, int k) {
      cplx *d = parent.at(i, j, k);
      for (int m = 0; m < M; ++m) d[m] += in[w + m];
      w += M;
    });
  }
  st.t_unpack += MPI_Wtime() - t0;

  st.peers_sent += (int)sends_.size();
  st.peers_recv += (int)recvs_.size();
  if (max_fanin_ > st.max_fanin) st.max_fanin = max_fanin_;
}

}  // namespace upward
