#include "Coefficients.h"
#include <cmath>
#include <numbers>

// Formulas from R. Bristow-Johnson, "Audio EQ Cookbook" (W3C version):
// https://webaudio.github.io/Audio-EQ-Cookbook/audio-eq-cookbook.html

Coefficients peakingCoefficients (double gainDb, double freq, double q, double sampleRate){
    double A = std::pow (10.0, gainDb / 40.0);
    double w0 = 2.0 * std::numbers::pi * freq / sampleRate;
    double alpha = std::sin (w0) / (2.0 * q);
    double cos_w0 = std::cos (w0);

    double a0 = 1.0 + alpha / A;

    Coefficients c;
    c.b0 = (1.0 + alpha * A) / a0;
    c.b1 = (-2.0 * cos_w0) / a0;
    c.b2 = (1.0 - alpha * A) / a0;
    c.a1 = (-2.0 * cos_w0) / a0;
    c.a2 = (1.0 - alpha / A) / a0;
    return c;
}

Coefficients lowShelfCoefficients (double gainDb, double freq, double q, double sampleRate){
    double A = std::pow (10.0, gainDb / 40.0);
    double w0 = 2.0 * std::numbers::pi * freq / sampleRate;
    double alpha = std::sin(w0) / (2.0 * q);
    double cos_w0 = std::cos(w0);
    double sqrt_A = std::sqrt(A);

    double a0 = (A + 1.0) + (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha;

    Coefficients c;
    c.b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha) / a0;
    c.b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0) / a0;
    c.b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha) / a0;
    c.a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0) / a0;
    c.a2 = ((A + 1.0) + (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha) / a0;
    return c;
}

Coefficients highShelfCoefficients (double gainDb, double freq, double q, double sampleRate){
    double A = std::pow (10.0, gainDb / 40.0);
    double w0 = 2.0 * std::numbers::pi * freq / sampleRate;
    double alpha = std::sin(w0) / (2.0 * q);
    double cos_w0 = std::cos(w0);
    double sqrt_A = std::sqrt(A);

    double a0 = (A + 1.0) - (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha;

    Coefficients c;
    c.b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha) / a0;
    c.b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0) / a0;
    c.b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha) / a0;
    c.a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0) / a0;
    c.a2 = ((A + 1.0) - (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha) / a0;
    return c;
}
