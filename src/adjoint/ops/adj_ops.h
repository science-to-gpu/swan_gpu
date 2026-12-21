#pragma once
#include "adjoint/contract/adj_types.h"
#include "adjoint/trace/adj_trace.h"
#include "math/strict.h"
#include "phys/m1pos_sbot.h"

namespace swg::adj {
// ADR-0009 §1, §3. Strict elementary functions define v, never their slopes.
template<class T> struct ops {
  using wide = WideT<T>;
  template<class Fun, class Slope>
  static T unary(T x, float y, Fun f, Slope slope) {
    if constexpr (std::is_same_v<T,float>) return y;
    else if constexpr (std::is_same_v<T,anc>) return {y, f(x.shifted()) - f(double(x.v))};
    else return {y, x.d * slope(double(x.v))};
  }
  static T sqrt_r(T x) {
    if (x==T(0) && perturb(x)==0) return T(std::sqrt(value(x)));
    return unary(x,std::sqrt(value(x)), [](double z){return std::sqrt(z);},
                 [](double z){return 0.5/std::sqrt(z);});
  }
  static T sinh(T x) {
    return unary(x,std::sinh(value(x)), [](double z){return std::sinh(z);},
                 [](double z){return std::cosh(z);});
  }
  static T expf(T x) {
    auto f = [](double z){return std::exp(z);};
    return unary(x,math::strict::expf(value(x)),f,f);
  }
  static T tanhf(T x) {
    return unary(x,math::strict::tanhf(value(x)),[](double z){return std::tanh(z);},
                 [](double z){double s=1/std::cosh(z); return s*s;});
  }
  static T atan2(T y,T x,float rounded) {
    if constexpr(std::is_same_v<T,float>) return rounded;
    else {
      double a=y.v,b=x.v;
      if constexpr(std::is_same_v<T,anc>)
        return {rounded,std::remainder(std::atan2(y.shifted(),x.shifted())-std::atan2(a,b),
                                       2.*std::acos(-1.))};
      else return {rounded,(b*y.d-a*x.d)/(a*a+b*b)};
    }
  }
  static T cosf(T x) {
    return unary(x,std::cos(value(x)),[](double z){return std::cos(z);},
                 [](double z){return -std::sin(z);});
  }
  static T sin_host(T x) {
    return unary(x,std::sin(value(x)),[](double z){return std::sin(z);},
                 [](double z){return std::cos(z);});
  }
  static T sinf(T x) {
    return unary(x,math::strict::sinf(value(x)),[](double z){return std::sin(z);},
                 [](double z){return std::cos(z);});
  }
  static T log10f(T x) {
    return unary(x,phys::m1_log10f(value(x)),[](double z){return std::log10(z);},
                 [](double z){return 1/(z*std::log(10.));});
  }
  static T powf(T x,T y) {
    float z=math::strict::powf(value(x),value(y));
    if constexpr (std::is_same_v<T,float>) return z;
    else {
      double a=x.v,b=y.v;
      if (a==0 && b>0 && x.dx()==0) return T(z);
      if constexpr (std::is_same_v<T,anc>) return {z,std::pow(x.shifted(),y.shifted())-std::pow(a,b)};
      else return {z, b*std::pow(a,b-1)*x.d + (y.d==0 ? 0 : std::pow(a,b)*std::log(a)*y.d)};
    }
  }
  static T abs(T x) { return std::signbit(value(x)) ? -x : x; }
  static T add_f(T a,T b) { return a+b; }
  static T sub_f(T a,T b) { return a-b; }
  static T mul_f(T a,T b) { return a*b; }
  static T div_f(T a,T b) { return a/b; }
};
} // namespace swg::adj
