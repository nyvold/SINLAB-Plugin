#pragma once

struct Coefficients
{
    double b0;
    double b1;
    double b2;
    double a1;
    double a2;
};

Coefficients peakingCoefficients (double gainDb, double freq, double q, double sampleRate);
