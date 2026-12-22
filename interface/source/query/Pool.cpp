#include "Pool.h"

#include <cmath>
#include <cstring>

// Reads a raw little-endian float32 file that must hold exactly `count` numbers.
static bool readFloats (const juce::File& file, size_t count, std::vector<float>& out, juce::String& error)
{
    juce::MemoryBlock data;
    if (! file.loadFileAsData (data))
    {
        error = "cannot read " + file.getFullPathName();
        return false;
    }
    if (data.getSize() != count * sizeof (float))
    {
        error = file.getFileName() + " has the wrong size";
        return false;
    }
    out.resize (count);
    std::memcpy (out.data(), data.getData(), data.getSize()); // this Mac is little-endian, like the file
    return true;
}

// The number of values in an array of the given shape, e.g. [4, 500, 512] -> 1024000.
static size_t shapeSize (const juce::var& shape)
{
    size_t count = 1;
    for (int i = 0; i < shape.size(); ++i)
        count *= (size_t) (int) shape[i];
    return count;
}

void normalise (std::vector<float>& v)
{
    double sumOfSquares = 0.0;
    for (float x : v)
        sumOfSquares += (double) x * x;

    double length = std::sqrt (sumOfSquares);
    if (length > 0.0)
        for (float& x : v)
            x = (float) (x / length);
}

bool Pool::load (const juce::File& folder, juce::String& error)
{
    juce::var manifest = juce::JSON::parse (folder.getChildFile ("manifest.json"));
    if (manifest["format"].toString() != "sinlab-pool-bundle")
    {
        error = "no pool bundle in " + folder.getFullPathName();
        return false;
    }

    promptTemplate = manifest["query"]["prompt_template"].toString();
    encoderFolder = folder.getChildFile (manifest["encoder"]["folder"].toString());
    embeddingSize = (int) manifest["encoder"]["embedding_dim"];
    numSettings = (int) manifest["pool"]["num_settings"];

    clips.clear();
    juce::var clipList = manifest["pool"]["clips"];
    for (int i = 0; i < clipList.size(); ++i)
        clips.add (clipList[i].toString());

    // The knobs of the first (and for now only) effect: the 6-band EQ.
    knobs.clear();
    juce::var params = manifest["effects"]["chain"][0]["params"];
    for (int i = 0; i < params.size(); ++i)
    {
        Knob knob;
        knob.name = params[i]["name"].toString();
        knob.min = (float) (double) params[i]["min"];
        knob.max = (float) (double) params[i]["max"];
        knobs.push_back (knob);
    }

    juce::var files = manifest["files"];
    if (! readFloats (folder.getChildFile (files["settings"]["file"].toString()),
            shapeSize (files["settings"]["shape"]), settings, error))
        return false;
    if (! readFloats (folder.getChildFile (files["changes"]["file"].toString()),
            shapeSize (files["changes"]["shape"]), changes, error))
        return false;
    if (! readFloats (folder.getChildFile (files["text_mean"]["file"].toString()),
            shapeSize (files["text_mean"]["shape"]), textMean, error))
        return false;

    // The shapes must agree with each other.
    if (settings.size() != (size_t) numSettings * knobs.size()
        || changes.size() != (size_t) clips.size() * (size_t) numSettings * (size_t) embeddingSize
        || textMean.size() != (size_t) embeddingSize)
    {
        error = "the bundle's files do not match its manifest";
        return false;
    }

    return true;
}

int Pool::bestSetting (const std::vector<float>& textEmbedding, int clip) const
{
    // direction = unit(unit(embedding) - text_mean)
    std::vector<float> direction = textEmbedding;
    normalise (direction);
    for (int i = 0; i < embeddingSize; ++i)
        direction[(size_t) i] -= textMean[(size_t) i];
    normalise (direction);

    // score[setting] = dot(direction, changes[clip, setting]); keep the best.
    const float* clipChanges = changes.data() + (size_t) clip * (size_t) numSettings * (size_t) embeddingSize;
    int best = 0;
    double bestScore = -1e9;

    for (int setting = 0; setting < numSettings; ++setting)
    {
        const float* change = clipChanges + (size_t) setting * (size_t) embeddingSize;
        double score = 0.0;
        for (int i = 0; i < embeddingSize; ++i)
            score += (double) direction[(size_t) i] * change[i];

        if (score > bestScore)
        {
            bestScore = score;
            best = setting;
        }
    }
    return best;
}

std::vector<float> Pool::knobValues (int setting) const
{
    // real value = min + normalised * (max - min), linear, as knob_values() in check_bundle.py
    std::vector<float> values;
    for (size_t k = 0; k < knobs.size(); ++k)
    {
        float normalised = settings[(size_t) setting * knobs.size() + k];
        values.push_back (knobs[k].min + normalised * (knobs[k].max - knobs[k].min));
    }
    return values;
}

int Pool::findClip (const juce::String& clipName) const
{
    return clips.indexOf (clipName);
}
