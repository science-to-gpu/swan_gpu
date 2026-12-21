#pragma once
#include "core/fn.h"
#include <type_traits>

namespace swg::adj {
// ADR-0009 §2.5. Device use is confined to reductions and table planes.
using adj_acc_t = double;
using AdjReal = double;

template<class F, bool Anchor> struct Scalar;
using tan = Scalar<float, false>;
using anc = Scalar<float, true>;

template<class F, bool Anchor> struct Payload;
template<class F> struct Payload<F, false> { double d; };
template<class F> struct Payload<F, true> { double delta; };

// Preserve SWAN DOUBLE sites with the same perturbation payload. Casts change
// only the anchor. No implicit conversion to arithmetic (would detach tangents).
template<class F, bool A> struct Scalar : Payload<F,A> {
  F v;
  constexpr Scalar(F x = 0, double dx = 0) : Payload<F,A>{dx}, v(x) {}
  template<class G> explicit constexpr Scalar(Scalar<G,A> x)
      : Scalar(static_cast<F>(x.v), x.dx()) {}
  explicit operator int() const { return static_cast<int>(v); }
  constexpr double dx() const {
    if constexpr (A) return this->delta;
    else return this->d;
  }
  constexpr double shifted() const { return double(v) + dx(); }
  friend Scalar operator-(Scalar x) { return {-x.v,-x.dx()}; }
  friend Scalar operator+(Scalar x, Scalar y) {
    double d;
    if constexpr (A) d = (x.shifted()+y.shifted()) - (double(x.v)+y.v);
    else d = x.dx()+y.dx();
    return {x.v+y.v,d};
  }
  friend Scalar operator-(Scalar x, Scalar y) {
    double d;
    if constexpr (A) d = (x.shifted()-y.shifted()) - (double(x.v)-y.v);
    else d = x.dx()-y.dx();
    return {x.v-y.v,d};
  }
  friend Scalar operator*(Scalar x, Scalar y) {
    double d;
    if constexpr (A) d = (x.shifted()*y.shifted()) - (double(x.v)*y.v);
    else d = x.dx()*y.v + x.v*y.dx();
    return {x.v*y.v,d};
  }
  friend Scalar operator/(Scalar x, Scalar y) {
    double d;
    if constexpr (A) d = x.shifted()/y.shifted() - double(x.v)/y.v;
    else d = x.dx()/y.v - x.v*y.dx()/(double(y.v)*y.v);
    return {x.v/y.v,d};
  }
  friend bool operator<(Scalar x, Scalar y) { return x.v<y.v; }
  friend bool operator<=(Scalar x, Scalar y) { return x.v<=y.v; }
  friend bool operator>(Scalar x, Scalar y) { return x.v>y.v; }
  friend bool operator>=(Scalar x, Scalar y) { return x.v>=y.v; }
  friend bool operator==(Scalar x, Scalar y) { return x.v==y.v; }
  friend bool operator!=(Scalar x, Scalar y) { return x.v!=y.v; }
};
template<class T> struct Wide;
template<> struct Wide<float> { using type = double; };
template<bool A> struct Wide<Scalar<float,A>> { using type = Scalar<double,A>; };
template<class T> using WideT = typename Wide<T>::type;
inline float value(float x) { return x; }
inline double value(double x) { return x; }
template<class F,bool A> F value(Scalar<F,A> x) { return x.v; }
inline double perturb(float) { return 0; }
template<class F,bool A> double perturb(Scalar<F,A> x) { return x.dx(); }
template<class T> T seed(float x, double d) {
  if constexpr (std::is_same_v<T,float>) return x;
  else return T(x,d);
}
} // namespace swg::adj
