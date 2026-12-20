#include "PluginProcessor.h"
#include "PluginEditor.h"

struct Band
{
    const char* name;
    float minFreq;
    float maxFreq;
};

const Band bands[NUM_BANDS] = {
    { "low_shelf", 20.0f, 2000.0f },
    { "band0", 80.0f, 2000.0f },
    { "band1", 2000.0f, 8000.0f },
    { "band2", 8000.0f, 12000.0f },
    { "band3", 12000.0f, 21050.0f },
    { "high_shelf", 4000.0f, 21050.0f },
};

//==============================================================================

juce::AudioProcessorValueTreeState::ParameterLayout PluginProcessor::createParameterLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    for (int band = 0; band < NUM_BANDS; ++band)
    {
        juce::String name = bands[band].name;
        float minFreq = bands[band].minFreq;
        float maxFreq = bands[band].maxFreq;

        // gain
        layout.add (std::make_unique<juce::AudioParameterFloat> (
            juce::ParameterID { name + "_gain_db", 1 },
            name + " gain",
            juce::NormalisableRange<float> (-20.0f, 20.0f),
            0.0f));

        // frequency
        float centre = std::sqrt (minFreq * maxFreq);
        juce::NormalisableRange<float> freqRange (minFreq, maxFreq);
        freqRange.setSkewForCentre (centre);

        layout.add (std::make_unique<juce::AudioParameterFloat> (
            juce::ParameterID { name + "_cutoff_freq", 1 },
            name + " freq",
            freqRange,
            centre));

        layout.add (std::make_unique<juce::AudioParameterFloat> (
            juce::ParameterID { name + "_q_factor", 1 },
            name + " Q",
            juce::NormalisableRange<float> (0.1f, 6.0f),
            0.71f));
    }

    return layout;
}

juce::AudioProcessor::BusesProperties PluginProcessor::createBusesProperties()
{
    return BusesProperties()
        .withInput ("Input", juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true);
}

PluginProcessor::PluginProcessor()
    : AudioProcessor (createBusesProperties()),
      parameters (*this, nullptr, "Parameters", createParameterLayout())
{
    for (int band = 0; band < NUM_BANDS; ++band)
    {
        juce::String name = bands[band].name;

        gainKnobs[band] = parameters.getRawParameterValue (name + "_gain_db");
        freqKnobs[band] = parameters.getRawParameterValue (name + "_cutoff_freq");
        qKnobs[band] = parameters.getRawParameterValue (name + "_q_factor");

        jassert (gainKnobs[band] != nullptr && freqKnobs[band] != nullptr && qKnobs[band] != nullptr);
    }
}

PluginProcessor::~PluginProcessor()
{
}

//==============================================================================
const juce::String PluginProcessor::getName() const
{
    return JucePlugin_Name;
}

bool PluginProcessor::acceptsMidi() const
{
#if JucePlugin_WantsMidiInput
    return true;
#else
    return false;
#endif
}

bool PluginProcessor::producesMidi() const
{
#if JucePlugin_ProducesMidiOutput
    return true;
#else
    return false;
#endif
}

bool PluginProcessor::isMidiEffect() const
{
#if JucePlugin_IsMidiEffect
    return true;
#else
    return false;
#endif
}

double PluginProcessor::getTailLengthSeconds() const
{
    return 0.0;
}

int PluginProcessor::getNumPrograms()
{
    return 1; // NB: some hosts don't cope very well if you tell them there are 0 programs,
    // so this should be at least 1, even if you're not really implementing programs.
}

int PluginProcessor::getCurrentProgram()
{
    return 0;
}

void PluginProcessor::setCurrentProgram (int index)
{
    juce::ignoreUnused (index);
}

const juce::String PluginProcessor::getProgramName (int index)
{
    juce::ignoreUnused (index);
    // Steinberg's VST3 validator fails plugins whose single default program has no name
    return "Default";
}

void PluginProcessor::changeProgramName (int index, const juce::String& newName)
{
    juce::ignoreUnused (index, newName);
}

void PluginProcessor::updateFilters (double sampleRate)
{
    for (int band = 0; band < NUM_BANDS; ++band)
    {
        double gainDb = gainKnobs[band]->load();
        double freq = freqKnobs[band]->load();
        double q = qKnobs[band]->load();

        freq = std::min (freq, 0.49 * sampleRate);

        Coefficients c;
        if (band == 0)
        {
            c = lowShelfCoefficients (gainDb, freq, q, sampleRate);
        }
        else if (band == NUM_BANDS - 1)
        {
            c = highShelfCoefficients (gainDb, freq, q, sampleRate);
        }
        else
        {
            c = peakingCoefficients (gainDb, freq, q, sampleRate);
        }

        for (int channel = 0; channel < NUM_CHANNELS; ++channel){
            filters[channel][band].setCoefficients(c);
        }
    }
}

//==============================================================================
void PluginProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    // Use this method as the place to do any pre-playback
    // initialisation that you need..
    juce::ignoreUnused (samplesPerBlock);

    double setting[6][3] = {
        // temporary
        { 19.62693691253662, 345.45431196689606, 5.516409140825272 }, // low shelf
        { 18.56018304824829, 857.8790092468262, 4.101186621189117 }, // band0(peaking)
        { -0.1922285556793213, 7635.002136230469, 2.3660577148199082 }, // band1(peaking)
        { 4.73646879196167, 10888.925313949585, 4.522211629152298 }, // band2(peaking)
        { -13.372185230255127, 19753.16253900528, 0.7200199648737907 }, // band3(peaking)
        { 18.508338928222656, 4092.3337534070015, 4.651356208324432 }, // high shelf
    };

    for (int band = 0; band < NUM_BANDS; ++band)
    {
        double gainDb = setting[band][0];
        double freq = setting[band][1];
        double q = setting[band][2];

        freq = std::min (freq, 0.49 * sampleRate);

        Coefficients c;
        if (band == 0)
            c = lowShelfCoefficients (gainDb, freq, q, sampleRate);
        else if (band == 5)
            c = highShelfCoefficients (gainDb, freq, q, sampleRate);
        else
            c = peakingCoefficients (gainDb, freq, q, sampleRate);

        for (int channel = 0; channel < NUM_CHANNELS; ++channel)
        {
            filters[channel][band].setCoefficients (c);
            filters[channel][band].reset();
        }
    }
}

void PluginProcessor::releaseResources()
{
    // When playback stops, you can use this as an opportunity to free up any
    // spare memory, etc.
}

bool PluginProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
#if JucePlugin_IsMidiEffect
    juce::ignoreUnused (layouts);
    return true;
#else
    // This is the place where you check if the layout is supported.
    // In this template code we only support mono or stereo.
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::mono()
        && layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    // This checks if the input layout matches the output layout
    #if !JucePlugin_IsSynth
    if (layouts.getMainOutputChannelSet() != layouts.getMainInputChannelSet())
        return false;
    #endif

    return true;
#endif
}

void PluginProcessor::processBlock (juce::AudioBuffer<float>& buffer,
    juce::MidiBuffer& midiMessages)
{
    juce::ignoreUnused (midiMessages);

    juce::ScopedNoDenormals noDenormals;
    auto totalNumInputChannels = getTotalNumInputChannels();
    auto totalNumOutputChannels = getTotalNumOutputChannels();

    // In case we have more outputs than inputs, this code clears any output
    // channels that didn't contain input data, (because these aren't
    // guaranteed to be empty - they may contain garbage).
    // This is here to avoid people getting screaming feedback
    // when they first compile a plugin, but obviously you don't need to keep
    // this code if your algorithm always overwrites all the output channels.
    for (auto i = totalNumInputChannels; i < totalNumOutputChannels; ++i)
        buffer.clear (i, 0, buffer.getNumSamples());

    int numChannels = std::min (totalNumInputChannels, NUM_CHANNELS);
    int numSamples = buffer.getNumSamples();

    for (int channel = 0; channel < numChannels; ++channel)
    {
        float* samples = buffer.getWritePointer (channel);

        for (int band = 0; band < NUM_BANDS; ++band)
        {
            filters[channel][band].process (samples, numSamples);
        }
    }
    buffer.applyGain (0.1f); // TEMPORARY, here before testing for safety
}

//==============================================================================
bool PluginProcessor::hasEditor() const
{
    return true; // (change this to false if you choose to not supply an editor)
}

juce::AudioProcessorEditor* PluginProcessor::createEditor()
{
    // TEMPORARY: JUCE's generic editor shows a slider for every parameter.
    // Switch back to our own PluginEditor once the real UI is designed.
    return new juce::GenericAudioProcessorEditor (*this);
    // return new PluginEditor (*this);
}

//==============================================================================
void PluginProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    // You should use this method to store your parameters in the memory block.
    // You could do that either as raw data, or use the XML or ValueTree classes
    // as intermediaries to make it easy to save and load complex data.
    juce::ignoreUnused (destData);
}

void PluginProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    // You should use this method to restore your parameters from this memory block,
    // whose contents will have been created by the getStateInformation() call.
    juce::ignoreUnused (data, sizeInBytes);
}

//==============================================================================
// This creates new instances of the plugin..
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new PluginProcessor();
}
