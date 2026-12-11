#include "check.h"
#include "rbdmk_tree.h"
#include <stdexcept>
#include <vector>
using namespace LAMMPS_NS;

// Helper: does out contain an Image for the given atom index with the given
// shift? (linear scan; test-sized lists only)
static bool has_image(const std::vector<Image>& out, int atom, int sx, int sy, int sz) {
  for (const auto& im : out)
    if (im.atom == atom && im.shift[0] == sx && im.shift[1] == sy && im.shift[2] == sz) return true;
  return false;
}
static int count_for_atom(const std::vector<Image>& out, int atom) {
  int c = 0;
  for (const auto& im : out) if (im.atom == atom) ++c;
  return c;
}

int main(){
  RbdmkTree T; double box[3]={12,12,12};
  T.init_topology(box,4.0,/*N*/27*200,/*n_per_leaf*/200); // N/(27*200)=1 => L=0
  CHECK_TRUE(T.nroot[0]==3&&T.nroot[1]==3&&T.nroot[2]==3);
  CHECK_TRUE(T.L==0);
  CHECK_TRUE(T.leaf_dims[0]==3 && T.leaf_dims[1]==3 && T.leaf_dims[2]==3);
  CHECK_TRUE(T.nleaf()==27);
  CHECK_CLOSE(T.hL, 4.0, 1e-12);

  RbdmkTree T2; T2.init_topology(box,4.0,27*200*8,200);   // ratio 8 => L=1
  CHECK_TRUE(T2.L==1 && T2.leaf_dims[0]==6);
  CHECK_TRUE(T2.leaf_dims[1]==6 && T2.leaf_dims[2]==6);
  CHECK_TRUE(T2.nleaf()==216);
  CHECK_CLOSE(T2.hL, 2.0, 1e-12);

  double x[3]={0.1,0.1,0.1}; CHECK_TRUE(T2.leaf_index(x)==0);

  // A point in the middle of leaf (1,0,0): leaf width = 12/6 = 2.
  double x2[3]={3.0,0.1,0.1};
  CHECK_TRUE(T2.leaf_index(x2) == (1*6 + 0)*6 + 0);

  // Periodic wrap: negative coordinate wraps into [0,box); -0.1 -> 11.9,
  // leaf width = 2 -> leaf coord 5 on each axis -> row-major (5*6+5)*6+5.
  double x3[3]={-0.1,-0.1,-0.1};
  CHECK_TRUE(T2.leaf_index(x3) == (5*6+5)*6+5);

  double x4[3]={12.0,12.0,12.0}; // exactly at box edge wraps to 0
  CHECK_TRUE(T2.leaf_index(x4) == 0);

  // leaf_coord round-trips with leaf_index for an interior point.
  int coord[3];
  T2.leaf_coord( (2*6+3)*6+4, coord );
  CHECK_TRUE(coord[0]==2 && coord[1]==3 && coord[2]==4);

  bool threw=false; try{ RbdmkTree T3; double b2[3]={10,12,12}; T3.init_topology(b2,4.0,1000,200);}catch(...){threw=true;}
  CHECK_TRUE(threw); // 10/4 noninteger

  bool threw2=false; try{ RbdmkTree T4; double b3[3]={8,8,8}; T4.init_topology(b3,4.0,1000,200);}catch(...){threw2=true;}
  CHECK_TRUE(threw2); // nroot=2 < 3

  // --- Task 6: image halo I_E enumeration -----------------------------
  // T has box=[12,12,12], rc=4 => E = [-4,16) on every axis.
  //   atom 0: interior           (6,6,6)       -> only shift {0,0,0}
  //   atom 1: near x=0 face      (0.5,6,6)     -> {0,0,0} and {+1,0,0}
  //   atom 2: near x=0,y=0 edge  (0.5,0.5,6)   -> the 4 combos of shift in {0,+1}^2 on x,y
  //   atom 3: near (0,0,0) corner(0.5,0.5,0.5) -> the 8 combos of shift in {0,+1}^3
  double xs[4*3] = {
    6.0,6.0,6.0,
    0.5,6.0,6.0,
    0.5,0.5,6.0,
    0.5,0.5,0.5,
  };
  std::vector<Image> imgs;
  T.build_images(xs, 4, imgs);

  // Every original (shift {0,0,0}) is present for every atom.
  for (int a = 0; a < 4; ++a) CHECK_TRUE(has_image(imgs, a, 0,0,0));

  // atom 0: interior -> exactly 1 image (itself only).
  CHECK_TRUE(count_for_atom(imgs, 0) == 1);

  // atom 1: face -> exactly 2 images: {0,0,0} and {+1,0,0}. The {+1,0,0}
  // image should land at y=(12.5,6,6), which is inside E=[-4,16)^3.
  CHECK_TRUE(count_for_atom(imgs, 1) == 2);
  CHECK_TRUE(has_image(imgs, 1, 1,0,0));
  CHECK_TRUE(!has_image(imgs, 1, -1,0,0));
  for (const auto& im : imgs) {
    if (im.atom == 1 && im.shift[0]==1 && im.shift[1]==0 && im.shift[2]==0) {
      CHECK_CLOSE(im.y[0], 12.5, 1e-12);
      CHECK_CLOSE(im.y[1], 6.0, 1e-12);
      CHECK_CLOSE(im.y[2], 6.0, 1e-12);
    }
  }

  // atom 2: edge -> exactly 4 images: {0,0}x{0,0}, {1,0}, {0,1}, {1,1} on (x,y); z shift always 0.
  CHECK_TRUE(count_for_atom(imgs, 2) == 4);
  CHECK_TRUE(has_image(imgs, 2, 0,0,0));
  CHECK_TRUE(has_image(imgs, 2, 1,0,0));
  CHECK_TRUE(has_image(imgs, 2, 0,1,0));
  CHECK_TRUE(has_image(imgs, 2, 1,1,0));

  // atom 3: corner -> exactly 8 images: all combos of shift in {0,+1}^3.
  CHECK_TRUE(count_for_atom(imgs, 3) == 8);
  for (int sx = 0; sx <= 1; ++sx)
    for (int sy = 0; sy <= 1; ++sy)
      for (int sz = 0; sz <= 1; ++sz)
        CHECK_TRUE(has_image(imgs, 3, sx,sy,sz));
  // Negative shifts on any axis must be rejected for the corner atom.
  CHECK_TRUE(!has_image(imgs, 3, -1,0,0));
  CHECK_TRUE(!has_image(imgs, 3, 0,-1,0));
  CHECK_TRUE(!has_image(imgs, 3, 0,0,-1));

  // Total image count matches hand enumeration: 1 + 2 + 4 + 8 = 15.
  CHECK_TRUE((long)imgs.size() == 15);

  // --- Task 6 review fix: pin the half-open acceptance boundary --------
  // The predicate accepts an image iff y[d] in [-rc, box[d]+rc) i.e.
  // closed at the lower end and OPEN at the upper end. None of the atoms
  // above ever produce a y exactly equal to -4 or 16, so an off-by-one
  // (<= instead of <, or > instead of >=) in build_images would slip
  // through undetected. These two atoms land exactly on those boundaries
  // on the x axis (y,z held at mid-cell = 6 so only x is near a boundary).
  double xs_boundary[2*3] = {
    4.0, 6.0, 6.0,   // atom 0: shift {+1,0,0} -> y[0] = 4+12  = 16  (== box+rc, must be REJECTED)
    8.0, 6.0, 6.0,   // atom 1: shift {-1,0,0} -> y[0] = 8-12  = -4  (== -rc,     must be ACCEPTED)
  };
  std::vector<Image> imgs_boundary;
  T.build_images(xs_boundary, 2, imgs_boundary);

  // Upper boundary is open: y == box+rc == 16 must NOT be accepted.
  CHECK_TRUE(!has_image(imgs_boundary, 0, 1,0,0));
  // Lower boundary is closed: y == -rc == -4 must be accepted.
  CHECK_TRUE(has_image(imgs_boundary, 1, -1,0,0));
  for (const auto& im : imgs_boundary) {
    if (im.atom == 1 && im.shift[0]==-1 && im.shift[1]==0 && im.shift[2]==0) {
      CHECK_CLOSE(im.y[0], -4.0, 1e-12);
    }
  }

  // --- Task 7: per-level box binning + colleague enumeration on the E-grid --
  // Reuse T: box=[12,12,12], rc=4, nroot=[3,3,3]. E=[-4,16) per axis.
  // level 0: level_dims = nroot+2 = 5 per axis, h(0) = rc     = 4.
  // level 1: level_dims = (nroot+2)*2 = 10 per axis, h(1) = rc/2 = 2.
  CHECK_TRUE(T.level_dims(0,0)==5 && T.level_dims(0,1)==5 && T.level_dims(0,2)==5);
  CHECK_TRUE(T.level_dims(1,0)==10 && T.level_dims(1,1)==10 && T.level_dims(1,2)==10);

  // box_index: hand-computed ids (row-major x-outermost/z-innermost, same
  // convention as leaf_index).
  // level 0, y=(6,6,6): ib=floor((6+4)/4)=floor(2.5)=2 on each axis ->
  // id (2*5+2)*5+2 = 62.
  double yA[3] = {6.0,6.0,6.0};
  CHECK_TRUE(T.box_index(0, yA) == (2L*5+2)*5+2);

  // level 1, same y=(6,6,6): ib=floor((6+4)/2)=5 on each axis -> id
  // (5*10+5)*10+5 = 555 (an interior box of the level-1 E-grid, dims=10^3).
  CHECK_TRUE(T.box_index(1, yA) == (5L*10+5)*10+5);

  // level 1, corner of E: y=(-4,-4,-4) -> ib=(0,0,0) -> id 0.
  double yCorner[3] = {-4.0,-4.0,-4.0};
  CHECK_TRUE(T.box_index(1, yCorner) == 0);

  // level 1, face (x=0 boundary, y,z interior): y=(-4,6,6) -> ib=(0,5,5) ->
  // id (0*10+5)*10+5 = 55.
  double yFace[3] = {-4.0,6.0,6.0};
  CHECK_TRUE(T.box_index(1, yFace) == 55);

  // level 1, edge (x=0,y=0 boundary, z interior): y=(-4,-4,6) -> ib=(0,0,5)
  // -> id (0*10+0)*10+5 = 5.
  double yEdge[3] = {-4.0,-4.0,6.0};
  CHECK_TRUE(T.box_index(1, yEdge) == 5);

  // colleagues: interior box (555, coord (5,5,5)) at level 1 has the full 27
  // neighbors, all in-range and unique (no periodic wrap needed here, but we
  // check range/uniqueness on every colleagues() call below regardless).
  {
    long out[27]; int count=0;
    T.colleagues(1, 555, out, count);
    CHECK_TRUE(count==27);
    long dimprod = (long)T.level_dims(1,0)*T.level_dims(1,1)*T.level_dims(1,2);
    for (int i=0;i<count;++i) {
      CHECK_TRUE(out[i]>=0 && out[i]<dimprod);
      for (int j=i+1;j<count;++j) CHECK_TRUE(out[i]!=out[j]);
    }
  }

  // corner box (id 0, coord (0,0,0)) at level 1: each axis clipped to {0,+1}
  // (offset -1 is out of range, NOT wrapped) -> 2*2*2 = 8 neighbors.
  {
    long out[27]; int count=0;
    T.colleagues(1, 0, out, count);
    CHECK_TRUE(count==8);
    long dimprod = (long)T.level_dims(1,0)*T.level_dims(1,1)*T.level_dims(1,2);
    for (int i=0;i<count;++i) {
      CHECK_TRUE(out[i]>=0 && out[i]<dimprod);
      for (int j=i+1;j<count;++j) CHECK_TRUE(out[i]!=out[j]);
    }
  }

  // face box (id 55, coord (0,5,5)) at level 1: x clipped to {0,+1} (2
  // choices), y,z interior (3 choices each) -> 2*3*3 = 18 neighbors.
  {
    long out[27]; int count=0;
    T.colleagues(1, 55, out, count);
    CHECK_TRUE(count==18);
    long dimprod = (long)T.level_dims(1,0)*T.level_dims(1,1)*T.level_dims(1,2);
    for (int i=0;i<count;++i) {
      CHECK_TRUE(out[i]>=0 && out[i]<dimprod);
      for (int j=i+1;j<count;++j) CHECK_TRUE(out[i]!=out[j]);
    }
  }

  // edge box (id 5, coord (0,0,5)) at level 1: x,y clipped to {0,+1} (2
  // choices each), z interior (3 choices) -> 2*2*3 = 12 neighbors.
  {
    long out[27]; int count=0;
    T.colleagues(1, 5, out, count);
    CHECK_TRUE(count==12);
    long dimprod = (long)T.level_dims(1,0)*T.level_dims(1,1)*T.level_dims(1,2);
    for (int i=0;i<count;++i) {
      CHECK_TRUE(out[i]>=0 && out[i]<dimprod);
      for (int j=i+1;j<count;++j) CHECK_TRUE(out[i]!=out[j]);
    }
  }

  REPORT();
}
