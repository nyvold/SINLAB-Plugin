#include "Biquad.h"

void Biquad::setCoefficients(Coefficients newCoefficients){
    coefficients = newCoefficients;
}
void Biquad::reset(){
    x1 = 0.0;
    x2 = 0.0;
    y1 = 0.0;
    y2 = 0.0;
}
void Biquad::process(float* samples, int numSamples){

}