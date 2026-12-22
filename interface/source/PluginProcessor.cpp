#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "juce_core/juce_core.h"
#include <memory>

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

    // Keep the output as loud as the input, like the pool's renders (loudness-normalised).
    layout.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "auto_gain", 1 },
        "Auto gain",
        true));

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
    autoGainSwitch = parameters.getRawParameterValue ("auto_gain");
    jassert (autoGainSwitch != nullptr);

    // Text -> EQ: load the pool and the text model on a background thread, then wait for prompts.
    textQuery.checkPool = [this] (const Pool& pool) { return checkPoolKnobs (pool); };
    textQuery.onResult = [this] (const std::vector<Knob>& knobs, const std::vector<float>& values) {
        applyKnobs (knobs, values);
    };
    textQuery.start (poolFolder());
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

        for (int channel = 0; channel < NUM_CHANNELS; ++channel)
        {
            filters[channel][band].setCoefficients (c);
        }
    }
}

juce::String PluginProcessor::bandName (int band)
{
    return bands[band].name;
}

// DEMO: prefer the big speech-only pool (8192 settings) when it has been built, else the 500 pool.
juce::File PluginProcessor::poolFolder()
{
    juce::File exports (ANEQ_EXPORTS_DIR);
    juce::File big = exports.getChildFile ("eq-8192-laion-speech");
    if (big.getChildFile ("manifest.json").existsAsFile())
        return big;
    return exports.getChildFile ("eq-500-laion");
}

// The pool's knobs must be the plugin's parameters, with the same ranges, or a setting means
// something different here than when the pool was scored. Runs on the query's background thread
// (the parameter ranges never change after the constructor, so reading them there is safe).
juce::String PluginProcessor::checkPoolKnobs (const Pool& pool) const
{
    for (const Knob& knob : pool.knobs)
    {
        juce::RangedAudioParameter* parameter = parameters.getParameter (knob.name);
        if (parameter == nullptr)
            return "the plugin has no knob called " + knob.name;

        juce::NormalisableRange<float> range = parameter->getNormalisableRange();
        if (std::abs (range.start - knob.min) > 0.001f || std::abs (range.end - knob.max) > 0.001f)
            return knob.name + " has a different range in the pool";
    }
    return "";
}

// Runs on the message thread when a query has picked a setting: turn the 18 knobs to it.
// setValueNotifyingHost also tells the DAW (automation, undo) and moves the knobs in the editor.
void PluginProcessor::applyKnobs (const std::vector<Knob>& knobs, const std::vector<float>& values)
{
    ++queryCount;

    for (size_t k = 0; k < knobs.size(); ++k)
    {
        juce::RangedAudioParameter* parameter = parameters.getParameter (knobs[k].name);
        if (parameter == nullptr)
            continue;

        parameter->beginChangeGesture();
        parameter->setValueNotifyingHost (parameter->convertTo0to1 (values[k]));
        parameter->endChangeGesture();
    }
}

//==============================================================================
void PluginProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    // Use this method as the place to do any pre-playback
    // initialisation that you need..
    juce::ignoreUnused (samplesPerBlock);

    updateFilters (sampleRate);

    for (int channel = 0; channel < NUM_CHANNELS; ++channel)
    {
        for (int band = 0; band < NUM_BANDS; ++band)
        {
            filters[channel][band].reset();
        }
    }

    inputPower = 0.0;
    outputPower = 0.0;
    autoGain = 1.0f;
}

// Sum of squares of the first numChannels channels: how much energy this block has.
static double blockEnergy (const juce::AudioBuffer<float>& buffer, int numChannels)
{
    double energy = 0.0;
    for (int channel = 0; channel < numChannels; ++channel)
    {
        const float* samples = buffer.getReadPointer (channel);
        for (int i = 0; i < buffer.getNumSamples(); ++i)
            energy += (double) samples[i] * samples[i];
    }
    return energy;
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

    updateFilters (getSampleRate());

    double energyIn = blockEnergy (buffer, numChannels);
    inputTap.push (buffer, numChannels);

    for (int channel = 0; channel < numChannels; ++channel)
    {
        float* samples = buffer.getWritePointer (channel);

        for (int band = 0; band < NUM_BANDS; ++band)
        {
            filters[channel][band].process (samples, numSamples);
        }
    }

    // Auto gain: follow the loudness in and out (smoothed over ~0.5 s) and scale the output
    // so it is as loud as the input (within ~1 dB on the speech clip), as the pool's renders were.
    // Without it, a +20 dB band can make the result clip.
    double energyOut = blockEnergy (buffer, numChannels);
    double smoothing = 1.0 - std::exp (-numSamples / (0.5 * getSampleRate()));
    inputPower += smoothing * (energyIn - inputPower);
    outputPower += smoothing * (energyOut - outputPower);

    float targetGain = 1.0f;
    bool autoGainOn = autoGainSwitch->load() > 0.5f;
    if (autoGainOn && inputPower > 1e-9 && outputPower > 1e-9)
    {
        targetGain = (float) std::sqrt (inputPower / outputPower);
        targetGain = juce::jlimit (0.03f, 4.0f, targetGain); // -30 dB to +12 dB
    }
    else if (autoGainOn)
    {
        targetGain = autoGain; // silence: keep the last gain
    }

    for (int channel = 0; channel < numChannels; ++channel)
        buffer.applyGainRamp (channel, 0, numSamples, autoGain, targetGain); // ramp, so no clicks
    autoGain = targetGain;

    outputTap.push (buffer, numChannels);
}

//==============================================================================
bool PluginProcessor::hasEditor() const
{
    return true; // (change this to false if you choose to not supply an editor)
}

juce::AudioProcessorEditor* PluginProcessor::createEditor()
{
    return new PluginEditor (*this);
}

//==============================================================================
void PluginProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    // You should use this method to store your parameters in the memory block.
    // You could do that either as raw data, or use the XML or ValueTree classes
    // as intermediaries to make it easy to save and load complex data.
    std::unique_ptr<juce::XmlElement> xml (parameters.copyState().createXml());
    copyXmlToBinary (*xml, destData);
}

void PluginProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    // You should use this method to restore your parameters from this memory block,
    // whose contents will have been created by the getStateInformation() call.
    std::unique_ptr<juce::XmlElement> xml (getXmlFromBinary (data, sizeInBytes));
    if (xml != nullptr && xml->hasTagName (parameters.state.getType()))
    {
        parameters.replaceState (juce::ValueTree::fromXml (*xml));
    }
}

//==============================================================================
// This creates new instances of the plugin..
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new PluginProcessor();
}
