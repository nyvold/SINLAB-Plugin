#pragma once

#include "PluginProcessor.h"
#include "ui/EqCurve.h"

// ANEQ's window: a text box on top, the EQ curve underneath.
//
//   [ describe a sound...                              ] [Go] [x] Auto gain
//   status line
//   +-----------------------------------------------------------------------+
//   |  spectrum of the audio, the EQ curve, and a draggable dot per band    |
//   +-----------------------------------------------------------------------+
//
// Holds no audio state: the curve shows and changes the processor's parameters, and the text goes
// to the processor's TextQuery. The host may close and reopen this window at any time.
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
