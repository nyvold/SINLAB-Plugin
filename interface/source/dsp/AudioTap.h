#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <vector>

// Lock-free ring buffer that copies audio from the audio thread to the UI.
// When it is full, new audio is dropped.
class AudioTap
{
public:
    AudioTap();

    // audio thread: mixes to mono and stores the samples
    void push (const juce::AudioBuffer<float>& buffer, int numChannels);

    // UI thread: copies up to maxSamples into dest, returns how many
    int pull (float* dest, int maxSamples);

private:
    static const int CAPACITY = 32768; // about 0.7 s at 48 kHz

    juce::AbstractFifo fifo { CAPACITY };
    std::vector<float> samples; // allocated once, in the constructor
};
