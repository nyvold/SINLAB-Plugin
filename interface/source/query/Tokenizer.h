#pragma once

#include <juce_core/juce_core.h>
#include <string>
#include <unordered_map>
#include <vector>

// RoBERTa's tokenizer (byte-level BPE), the one CLAP's text model was trained with.
// Turns text into token ids, e.g. "this sound is warm" -> 0 9226 2369 16 3279 2.
// Must give exactly the ids of Hugging Face's `tokenizers` (checked by parity/tokens.json).
//
// The three steps:
//   1. split the text into words, punctuation and spaces (GPT-2's pre-tokenizer rules)
//   2. write each piece's UTF-8 bytes as printable characters (a space becomes "Ġ")
//   3. glue characters together using the merge list (BPE), then look each part up in the vocabulary
class Tokenizer
{
public:
    // Reads vocab.json and merges.txt from the encoder folder.
    bool load (const juce::File& encoderFolder, juce::String& error);

    // Text -> token ids, starting with <s> (0) and ending with </s> (2), at most 77 ids.
    std::vector<long long> encode (const juce::String& text) const;

private:
    std::vector<std::string> splitIntoPieces (const juce::String& text) const;
    std::vector<std::string> bytePairMerge (const std::string& piece) const;

    std::unordered_map<std::string, int> vocabulary; // "Ġsound" -> 2369
    std::unordered_map<std::string, int> mergeRank;  // "Ġ t" -> 0 (lower = merged first)
    std::string byteToCharacter[256];                // byte -> printable character, as UTF-8
};
