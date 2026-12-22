// The C++ query must give Python's answers (exports/eq-500-laion/parity/, made by engine/export/export.py).
// Needs the git-ignored exports/ folder; skipped when it is missing.
#include <catch2/catch_test_macros.hpp>
#include <juce_core/juce_core.h>

#include "PluginProcessor.h"
#include "query/Pool.h"
#include "query/TextEncoder.h"
#include "query/Tokenizer.h"

static juce::File bundleFolder()
{
    return juce::File (ANEQ_EXPORTS_DIR).getChildFile ("eq-500-laion");
}

static juce::var readParity (const juce::String& name)
{
    return juce::JSON::parse (bundleFolder().getChildFile ("parity").getChildFile (name));
}

static double cosine (const std::vector<float>& a, const std::vector<float>& b)
{
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        dot += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return dot / std::sqrt (aa * bb);
}

TEST_CASE ("query matches Python", "[query]")
{
    if (! bundleFolder().getChildFile ("manifest.json").existsAsFile())
        SKIP ("no exports/eq-500-laion bundle on this machine");

    juce::String error;
    Pool pool;
    REQUIRE (pool.load (bundleFolder(), error));
    REQUIRE (pool.numSettings == 500);
    REQUIRE (pool.knobs.size() == 18);

    Tokenizer tokenizer;
    REQUIRE (tokenizer.load (pool.encoderFolder, error));

    SECTION ("token ids are exact")
    {
        juce::var cases = readParity ("tokens.json")["cases"];
        REQUIRE (cases.size() > 0);
        for (int i = 0; i < cases.size(); ++i)
        {
            juce::String text = cases[i]["text"].toString();
            std::vector<long long> expected;
            for (int k = 0; k < cases[i]["input_ids"].size(); ++k)
                expected.push_back ((long long) (int) cases[i]["input_ids"][k]);

            INFO (text);
            CHECK (tokenizer.encode (text) == expected);
        }
    }

    SECTION ("embeddings and picks match")
    {
        TextEncoder encoder;
        REQUIRE (encoder.load (pool.encoderFolder, error));

        juce::var textCases = readParity ("text.json")["cases"];
        for (int i = 0; i < textCases.size(); ++i)
        {
            juce::String text = textCases[i]["text"].toString();
            std::vector<float> expected;
            for (int k = 0; k < textCases[i]["embedding"].size(); ++k)
                expected.push_back ((float) (double) textCases[i]["embedding"][k]);

            std::vector<float> embedding = encoder.embed (tokenizer.encode (text), error);
            normalise (embedding);
            INFO (text);
            REQUIRE (embedding.size() == 512);
            CHECK (cosine (embedding, expected) > 0.9999);
        }

        juce::var queryCases = readParity ("query.json")["cases"];
        REQUIRE (queryCases.size() > 0);
        for (int i = 0; i < queryCases.size(); ++i)
        {
            juce::var c = queryCases[i];
            juce::String text = c["text"].toString();
            int clip = pool.findClip (c["clip"].toString());
            int expected = (int) c["best"];
            bool closeCall = (double) c["margin_to_second"] < 1e-4;
            int second = (int) c["top5"][1][0];

            int best = pool.bestSetting (encoder.embed (tokenizer.encode (text), error), clip);
            INFO (text << " on " << c["clip"].toString());
            CHECK ((best == expected || (closeCall && best == second)));
        }
    }
}

// The whole chain inside the real plugin: prompt -> background thread -> message thread -> 18 parameters.
TEST_CASE ("plugin turns the knobs for a prompt", "[query]")
{
    if (! bundleFolder().getChildFile ("manifest.json").existsAsFile())
        SKIP ("no exports/eq-500-laion bundle on this machine");

    PluginProcessor plugin;
    for (int i = 0; i < 300 && ! plugin.textQuery.isReady(); ++i)
        juce::MessageManager::getInstance()->runDispatchLoopUntil (100);
    INFO (plugin.textQuery.getStatus());
    REQUIRE (plugin.textQuery.isReady());

    // The expected pick, computed directly from the pool the plugin loads (195 of 500 in the 500 pool, as Python)
    Pool pool;
    juce::String error;
    REQUIRE (pool.load (PluginProcessor::poolFolder(), error));
    Tokenizer tokenizer;
    REQUIRE (tokenizer.load (pool.encoderFolder, error));
    TextEncoder encoder;
    REQUIRE (encoder.load (pool.encoderFolder, error));
    int expectedSetting = pool.bestSetting (encoder.embed (tokenizer.encode (pool.promptTemplate.replace ("{}", "airline pilot")), error), pool.findClip ("speech"));
    if (pool.numSettings == 500)
        CHECK (expectedSetting == 195);

    plugin.textQuery.ask ("airline pilot", "speech");
    juce::RangedAudioParameter* gain = plugin.parameters.getParameter ("band1_gain_db");
    float before = gain->convertFrom0to1 (gain->getValue());
    for (int i = 0; i < 100 && juce::exactlyEqual (gain->convertFrom0to1 (gain->getValue()), before); ++i)
        juce::MessageManager::getInstance()->runDispatchLoopUntil (20);
    INFO (plugin.textQuery.getStatus());
    CHECK (plugin.textQuery.getStatus().contains ("setting " + juce::String (expectedSetting) + " of " + juce::String (pool.numSettings)));

    std::vector<float> expected = pool.knobValues (expectedSetting);
    for (size_t k = 0; k < pool.knobs.size(); ++k)
    {
        juce::RangedAudioParameter* parameter = plugin.parameters.getParameter (pool.knobs[k].name);
        float value = parameter->convertFrom0to1 (parameter->getValue());
        INFO (pool.knobs[k].name << ": " << value << " vs " << expected[k]);
        CHECK (std::abs (value - expected[k]) <= 0.001f * (pool.knobs[k].max - pool.knobs[k].min));
    }
}
