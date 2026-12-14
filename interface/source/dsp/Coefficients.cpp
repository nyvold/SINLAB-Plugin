#include "coefficients.h"
#include <cmath>
#include <numbers>

Coefficients peakingCoefficients (double gainDb, double freq, double q, double sampleRate){
    double A = std::pow (10.0, gainDb / 40.0);
    double w0 = 2.0 * std::numbers::pi * freq / sampleRate;
    double alpha = std::sin (w0) / (2.0 * q);
    double cos_w0 = std::cos (w0);

    double a0 = 1.0 + alpha / A;

    Coefficients c;
    c.b0 = (1.0 + alpha) / a0;
    c.b1 = (-2.0 * cos_w0) / a0;
    c.b2 = (1.0 - alpha * A) / a0;
    c.a1 = (-2.0 * cos_w0) / a0;
    c.a2 = (1.0 - alpha / A) / a0;
    return c;
}