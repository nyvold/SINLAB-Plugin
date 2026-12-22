#pragma once

#include "PluginProcessor.h"
#include "ui/EqCurve.h"

// ANEQ's window: a text box on top, the EQ curve underneath.
class PluginEditor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit PluginEditor (PluginProcessor&);
    ~PluginEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override; // refreshes the status line
    void sendPrompt();

    PluginProcessor& processorRef;

    juce::TextEditor promptBox;
    juce::TextButton goButton { "Go" };
    juce::ToggleButton autoGainButton { "Auto gain" };
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoGainAttachment;
    juce::Label statusLabel;

    EqCurve curve;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PluginEditor)
};
