#pragma once

#include "Pool.h"
#include "TextEncoder.h"
#include "Tokenizer.h"

#include <juce_events/juce_events.h>
#include <functional>

// Prompt -> EQ knob values, on a background thread.
//
// The audio thread must never wait for this (loading takes about a second, a query ~10 ms),
// so the work happens on a thread of its own:
//   message thread: ask ("airline pilot")        -> wakes the background thread
//   background:     tokenize -> text model -> search the pool -> knob values
//   message thread: onResult (values)             -> the processor sets the 18 parameters
class TextQuery : private juce::Thread, private juce::AsyncUpdater
{
public:
    TextQuery();
    ~TextQuery() override;

    // Starts the background thread, which first loads the pool and the encoder.
    void start (const juce::File& poolFolder);

    // Call from the message thread. A newer prompt replaces one that has not started yet.
    void ask (const juce::String& prompt, const juce::String& clip);

    bool isReady() const;
    juce::String getStatus() const; // e.g. "loading the text model...", or what the last query picked

    // Runs on the background thread after loading, before isReady() turns true.
    // Return "" if the pool fits the plugin, or a description of the problem.
    std::function<juce::String (const Pool&)> checkPool;

    // Runs on the message thread with the chosen setting's real knob values, in pool.knobs order.
    std::function<void (const std::vector<Knob>&, const std::vector<float>&)> onResult;

private:
    void run() override;
    void handleAsyncUpdate() override;
    void setStatus (const juce::String& newStatus);

    juce::File folder;
    Pool pool;
    Tokenizer tokenizer;
    TextEncoder encoder;
    std::atomic<bool> ready { false };

    // Shared between the threads, always used while holding `lock` (never on the audio thread).
    juce::CriticalSection lock;
    juce::String status { "not started" };
    juce::String pendingPrompt;
    juce::String pendingClip;
    bool hasPending = false;
    std::vector<float> resultValues;
    bool hasResult = false;
};
