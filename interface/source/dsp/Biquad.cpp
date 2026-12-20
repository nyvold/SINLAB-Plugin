#include "Biquad.h"

void Biquad::setCoefficients(Coefficients newCoefficients){
    c = newCoefficients;
}
void Biquad::reset(){
    x1 = 0.0;
    x2 = 0.0;
    y1 = 0.0;
    y2 = 0.0;
}
void Biquad::process(float* samples, int numSamples){
    for(int i = 0; i < numSamples; ++i){
        // x is input signal, sound coming into filter
        double x = samples[i];

        double fromInputs = c.b0 * x + c.b1 * x1 + c.b2 * x2;
        double fromOutputs = c.a1 * y1 + c.a2 * y2;
        // y is output signal, sound going out of the filter
        double y = fromInputs - fromOutputs;

        x2 = x1;
        x1 = x;

        y2 = y1;
        y1 = y;

        samples[i] = static_cast<float>(y);
    }
}