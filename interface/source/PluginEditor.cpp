#include "PluginEditor.h"

const int MARGIN = 12;
const int PROMPT_HEIGHT = 32;
const int STATUS_HEIGHT = 22;

PluginEditor::PluginEditor (PluginProcessor& p)
    : AudioProcessorEditor (&p), processorRef (p), curve (p)
{
    // the text box
    promptBox.setTextToShowWhenEmpty ("describe a sound", juce::Colours::grey);
    promptBox.setFont (juce::FontOptions (17.0f));
    promptBox.setIndents (8, 7);
    promptBox.onReturnKey = [this] { sendPrompt(); };
    addAndMakeVisible (promptBox);

    goButton.onClick = [this] { sendPrompt(); };
    addAndMakeVisible (goButton);

    addAndMakeVisible (autoGainButton);
    autoGainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (
        processorRef.parameters, "auto_gain", autoGainButton);

    statusLabel.setFont (juce::FontOptions (13.0f));
    statusLabel.setColour (juce::Label::textColourId, juce::Colours::lightgrey);
    addAndMakeVisible (statusLabel);

    // the EQ curve with the spectrum behind it
    addAndMakeVisible (curve);

    timerCallback();
    startTimerHz (10);

    setResizable (true, true);
    setResizeLimits (600, 380, 1600, 1000);
    setSize (820, 480);
}

PluginEditor::~PluginEditor()
{
    stopTimer();
}

void PluginEditor::sendPrompt()
{
    juce::String prompt = promptBox.getText().trim();
    if (prompt.isEmpty())
        return;

    if (! processorRef.textQuery.isReady())
    {
        statusLabel.setText ("still loading, try again in a moment", juce::dontSendNotification);
        return;
    }
    processorRef.textQuery.ask (prompt, processorRef.clipName);
}

void PluginEditor::timerCallback()
{
    statusLabel.setText (processorRef.textQuery.getStatus(), juce::dontSendNotification);
}

void PluginEditor::paint (juce::Graphics& g)
{
    g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
}

void PluginEditor::resized()
{
    juce::Rectangle<int> area = getLocalBounds().reduced (MARGIN);

    juce::Rectangle<int> promptRow = area.removeFromTop (PROMPT_HEIGHT);
    autoGainButton.setBounds (promptRow.removeFromRight (100));
    promptRow.removeFromRight (6);
    goButton.setBounds (promptRow.removeFromRight (60));
    promptRow.removeFromRight (6);
    promptBox.setBounds (promptRow);

    area.removeFromTop (6);
    statusLabel.setBounds (area.removeFromTop (STATUS_HEIGHT));
    area.removeFromTop (6);

    curve.setBounds (area);
}
