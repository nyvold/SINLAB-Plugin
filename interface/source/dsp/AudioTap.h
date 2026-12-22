#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <vector>

// Copies audio from the audio thread to the UI (for the spectrum analyzer) without locks.
//
// A fixed-size ring buffer with one writer (the audio thread) and one reader (the UI timer).
// juce::AbstractFifo keeps track of the read and write positions with atomics, so neither side
// ever waits. If the UI falls behind and the buffer is full, new audio is simply dropped:
// the picture misses a few samples, but the sound is never affected.
class AudioTap
{
public:
    AudioTap();

    // Audio thread: mixes the first numChannels channels to mono and stores them. Real-time safe.
    void push (const juce::AudioBuffer<float>& buffer, int numChannels);

    // UI thread: copies up to maxSamples of the oldest stored samples into dest. Returns how many.
    int pull (float* dest, int maxSamples);

private:
    static const int CAPACITY = 32768; // about 0.7 s at 48 kHz

    juce::AbstractFifo fifo { CAPACITY };
    std::vector<float> samples; // allocated once, in the constructor
};
