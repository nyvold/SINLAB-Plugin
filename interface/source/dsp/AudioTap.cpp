#include "AudioTap.h"

AudioTap::AudioTap()
    : samples ((size_t) CAPACITY, 0.0f)
{
}

void AudioTap::push (const juce::AudioBuffer<float>& buffer, int numChannels)
{
    int numSamples = buffer.getNumSamples();
    if (numChannels <= 0 || numSamples > fifo.getFreeSpace())
        return; // the UI is behind (or closed): drop this block

    // The free space may be split in two parts (the end and the start of the ring).
    int start1, size1, start2, size2;
    fifo.prepareToWrite (numSamples, start1, size1, start2, size2);

    float scale = 1.0f / (float) numChannels;
    for (int i = 0; i < size1 + size2; ++i)
    {
        float mono = 0.0f;
        for (int channel = 0; channel < numChannels; ++channel)
            mono += buffer.getSample (channel, i);

        int position = (i < size1) ? start1 + i : start2 + (i - size1);
        samples[(size_t) position] = mono * scale;
    }

    fifo.finishedWrite (size1 + size2);
}

int AudioTap::pull (float* dest, int maxSamples)
{
    int start1, size1, start2, size2;
    fifo.prepareToRead (maxSamples, start1, size1, start2, size2);

    for (int i = 0; i < size1; ++i)
        dest[i] = samples[(size_t) (start1 + i)];
    for (int i = 0; i < size2; ++i)
        dest[size1 + i] = samples[(size_t) (start2 + i)];

    fifo.finishedRead (size1 + size2);
    return size1 + size2;
}
