#pragma once

#include <juce_core/juce_core.h>
#include <vector>

// One knob of the effect chain, as the manifest describes it (e.g. "band0_gain_db", -20 to 20).
struct Knob
{
    juce::String name;
    float min;
    float max;
};

// The pool bundle (exports/eq-500-laion/): 500 EQ settings and what each one does to each clip
// in CLAP space. Loaded once, then only read, so several threads may read it at the same time.
// C++ version of Bundle, query() and knob_values() in engine/export/check_bundle.py.
class Pool
{
public:
    // Reads manifest.json and the .f32 files. Returns false and fills `error` if something is wrong.
    bool load (const juce::File& folder, juce::String& error);

    // Prompt -> the index of the setting whose change best matches the prompt's direction.
    // textEmbedding: CLAP's text embedding of the full prompt (512 numbers, normalised or not).
    int bestSetting (const std::vector<float>& textEmbedding, int clip) const;

    // Setting -> real knob values (dB, Hz, Q), in the manifest's knob order.
    std::vector<float> knobValues (int setting) const;

    int findClip (const juce::String& clipName) const; // -1 if the pool has no such clip

    juce::String promptTemplate; // "this sound is {}"
    juce::File encoderFolder;    // where the CLAP encoder for this pool lives
    juce::StringArray clips;     // "guitar", "lounge_loop", "salsa_piano", "speech"
    std::vector<Knob> knobs;     // 18 knobs
    int numSettings = 0;         // 500
    int embeddingSize = 0;       // 512

private:
    std::vector<float> settings; // numSettings x knobs, normalised 0-1
    std::vector<float> changes;  // clips x numSettings x embeddingSize, each row already unit length
    std::vector<float> textMean; // embeddingSize, the mean anchor
};

// Scales a vector to length 1.
void normalise (std::vector<float>& v);
