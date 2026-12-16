#pragma once

#include "Coefficients.h"

class Biquad {  
    public:
    void setCoefficients(Coefficients newCoefficients);
    void reset();
    void process(float* samples, int numSamples);

    private:
    // starts as a pass through filter, output=input
    Coefficients c {1.0, 0.0, 0.0, 0.0, 0.0};
    
    // x = previous inputs, 
    // y = previous outputs
    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;
};