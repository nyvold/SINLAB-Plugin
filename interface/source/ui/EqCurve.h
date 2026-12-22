#pragma once

#include "../PluginProcessor.h"
#include "../dsp/Coefficients.h"

#include <juce_dsp/juce_dsp.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <vector>

// The EQ curve editor: a frequency response curve over a live spectrum analyzer.
//
//   - the white line is what the 6 bands do together (the frequency response)
//   - each band is a dot on the line: drag sideways = frequency, up/down = gain,
//     scroll (or option + drag) = Q (width), double-click = gain back to 0 dB
//   - behind it, the spectrum of the audio: grey = going in, blue = coming out
//
// It shows the processor's parameters and changes them like the knobs did (with gestures, so the
// DAW records automation). When a text query sets a new setting, the sound changes at once, but
// the picture glides there in 0.7 s so you can see what changed.
class EqCurve : public juce::Component, private juce::Timer
{
public:
    explicit EqCurve (PluginProcessor&);
    ~EqCurve() override;

    void paint (juce::Graphics&) override;

    void mouseMove (const juce::MouseEvent&) override;
    void mouseExit (const juce::MouseEvent&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override;
    void mouseDoubleClick (const juce::MouseEvent&) override;
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails&) override;

private:
    static const int GAIN = 0;
    static const int FREQ = 1;
    static const int Q = 2;

    void timerCallback() override; // 60 times a second: animation + spectrum

    // what the display shows
    void readParameters (float values[NUM_BANDS][3]) const;
    void updateShownValues();
    Coefficients shownCoefficients (int band) const;
    double bandResponseDb (int band, double freq) const;
    double totalResponseDb (double freq) const;
    double displaySampleRate() const;

    // changing parameters from the mouse
    void setParameter (int band, int knob, float value);

    // spectrum analyzer
    void updateSpectrum (AudioTap& tap, std::vector<float>& history, std::vector<float>& spectrumDb);
    juce::Path spectrumPath (const std::vector<float>& spectrumDb) const;

    // coordinates: frequency on a log axis (20 Hz - 20 kHz), gain from -30 to +30 dB
    juce::Rectangle<float> plotArea() const;
    float freqToX (double freq) const;
    double xToFreq (float x) const;
    float gainToY (double gainDb) const;
    double yToGain (float y) const;
    juce::Point<float> nodePosition (int band) const;
    int findNode (juce::Point<float> position) const;

    PluginProcessor& processorRef;
    juce::RangedAudioParameter* parameters[NUM_BANDS][3];

    // the values on screen, and the glide after a query
    float shown[NUM_BANDS][3];
    float glideFrom[NUM_BANDS][3];
    float glideTo[NUM_BANDS][3];
    double glideStart = 0.0;
    bool gliding = false;
    int lastQueryCount = 0;

    int hovered = -1;  // band under the mouse, or -1
    int selected = -1; // band being dragged / last clicked, or -1
    bool dragging = false;
    float dragStartQ = 1.0f; // the Q when the mouse went down (for option + drag)

    // spectrum analyzer: the last FFT_SIZE samples, and the smoothed spectrum in dB per FFT bin
    static const int FFT_ORDER = 12;
    static const int FFT_SIZE = 1 << FFT_ORDER; // 4096 samples, ~11 Hz per bin at 44.1 kHz
    juce::dsp::FFT fft { FFT_ORDER };
    juce::dsp::WindowingFunction<float> window { (size_t) FFT_SIZE, juce::dsp::WindowingFunction<float>::hann };
    std::vector<float> inputHistory;
    std::vector<float> outputHistory;
    std::vector<float> inputSpectrumDb;
    std::vector<float> outputSpectrumDb;
    std::vector<float> fftData;
    std::vector<float> incoming;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (EqCurve)
};
