#include "TextQuery.h"

TextQuery::TextQuery()
    : juce::Thread ("ANEQ text query")
{
}

TextQuery::~TextQuery()
{
    cancelPendingUpdate();
    signalThreadShouldExit();
    notify();             // wake it if it is waiting for a prompt
    stopThread (10000);   // loading can take a moment
}

void TextQuery::start (const juce::File& poolFolder)
{
    folder = poolFolder;
    startThread();
}

void TextQuery::ask (const juce::String& prompt, const juce::String& clip)
{
    {
        const juce::ScopedLock scoped (lock);
        pendingPrompt = prompt;
        pendingClip = clip;
        hasPending = true;
    }
    notify();
}

bool TextQuery::isReady() const
{
    return ready.load();
}

juce::String TextQuery::getStatus() const
{
    const juce::ScopedLock scoped (lock);
    return status;
}

void TextQuery::setStatus (const juce::String& newStatus)
{
    const juce::ScopedLock scoped (lock);
    status = newStatus;
}

void TextQuery::run()
{
    // 1. Load everything once.
    juce::String error;
    setStatus ("loading the pool...");
    if (! pool.load (folder, error))
    {
        setStatus ("error: " + error);
        return;
    }
    if (checkPool)
    {
        juce::String problem = checkPool (pool);
        if (problem.isNotEmpty())
        {
            setStatus ("error: " + problem);
            return;
        }
    }
    if (! tokenizer.load (pool.encoderFolder, error))
    {
        setStatus ("error: " + error);
        return;
    }
    setStatus ("loading the text model...");
    juce::int64 loadStart = juce::Time::currentTimeMillis();
    if (! encoder.load (pool.encoderFolder, error))
    {
        setStatus ("error: " + error);
        return;
    }
    ready = true;
    setStatus ("ready (loaded in " + juce::String (juce::Time::currentTimeMillis() - loadStart) + " ms)");

    // 2. Answer prompts until the plugin closes.
    while (! threadShouldExit())
    {
        juce::String prompt;
        juce::String clipName;
        {
            const juce::ScopedLock scoped (lock);
            if (hasPending)
            {
                prompt = pendingPrompt;
                clipName = pendingClip;
                hasPending = false;
            }
        }

        if (prompt.isEmpty())
        {
            wait (-1); // sleep until ask() or the destructor calls notify()
            continue;
        }

        int clip = pool.findClip (clipName);
        if (clip < 0)
        {
            setStatus ("error: the pool has no clip called " + clipName);
            continue;
        }

        juce::int64 queryStart = juce::Time::currentTimeMillis();
        juce::String text = pool.promptTemplate.replace ("{}", prompt);  // "this sound is airline pilot"
        std::vector<long long> tokenIds = tokenizer.encode (text);
        std::vector<float> embedding = encoder.embed (tokenIds, error);
        if (embedding.size() != (size_t) pool.embeddingSize)
        {
            setStatus ("error: " + error);
            continue;
        }
        int best = pool.bestSetting (embedding, clip);
        juce::int64 took = juce::Time::currentTimeMillis() - queryStart;

        {
            const juce::ScopedLock scoped (lock);
            resultValues = pool.knobValues (best);
            hasResult = true;
            status = "\"" + prompt + "\" on " + clipName + ": setting " + juce::String (best)
                     + " of " + juce::String (pool.numSettings) + " (" + juce::String (took) + " ms)";
        }
        triggerAsyncUpdate(); // -> handleAsyncUpdate() on the message thread
    }
}

void TextQuery::handleAsyncUpdate()
{
    std::vector<float> values;
    {
        const juce::ScopedLock scoped (lock);
        if (! hasResult)
            return;
        values = resultValues;
        hasResult = false;
    }
    if (onResult)
        onResult (pool.knobs, values);
}
