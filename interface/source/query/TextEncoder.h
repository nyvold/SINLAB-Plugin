#pragma once

#include <juce_core/juce_core.h>
#include <memory>
#include <vector>

// Forward declarations, so files that include this header don't need ONNX Runtime's headers.
namespace Ort
{
    struct Env;
    struct Session;
}

// CLAP's text model run with ONNX Runtime: token ids -> 512 numbers.
// Slow, so only use it from a background thread.
class TextEncoder
{
public:
    TextEncoder();
    ~TextEncoder();

    bool load (const juce::File& encoderFolder, juce::String& error);

    // Token ids -> text embedding (512 numbers, not normalised yet). Empty if it failed.
    std::vector<float> embed (const std::vector<long long>& tokenIds, juce::String& error);

private:
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
};
