#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include "dsp/Biquad.h"

#if (MSVC)
#include "ipps.h"
#endif

const int NUM_BANDS = 6; // low shelf band, 4 peaking band, high shelf band
const int NUM_CHANNELS = 2; // stereo
class PluginProcessor : public juce::AudioProcessor
{
public:
    PluginProcessor();
    ~PluginProcessor() override;
    juce::AudioProcessorValueTreeState parameters;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;

    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;

    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    const juce::String getName() const override;

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram (int index) override;
    const juce::String getProgramName (int index) override;
    void changeProgramName (int index, const juce::String& newName) override;

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

private:
    Biquad filters[NUM_CHANNELS][NUM_BANDS]; // 2 channels x 6 bands (lowshelf, 4 peaking, highshelf)

    std::atomic<float>* gainKnobs[NUM_BANDS];
    std::atomic<float>* freqKnobs[NUM_BANDS];
    std::atomic<float>* qKnobs[NUM_BANDS];

    void updateFilters(double sampleRate);
    
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    static BusesProperties createBusesProperties();
    
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginProcessor)
};
