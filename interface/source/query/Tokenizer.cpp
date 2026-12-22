#include "Tokenizer.h"

const int START_TOKEN = 0;  // <s>
const int END_TOKEN = 2;    // </s>
const int MAX_TOKENS = 77;  // laion-clap cuts longer prompts here

//==============================================================================
// Character classes for step 1. Hugging Face uses Unicode's full tables; these cover ASCII
// exactly and approximate everything else (most non-ASCII characters are letters).

static bool isSpace (char32_t c)
{
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680
           || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F
           || c == 0x205F || c == 0x3000;
}

static bool isNumber (char32_t c)
{
    return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
}

static bool isLetter (char32_t c)
{
    if (c < 0x80)
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');

    if (c == 0xAA || c == 0xB5 || c == 0xBA)
        return true; // ª µ º
    if (c <= 0xBF || c == 0xD7 || c == 0xF7)
        return false; // Latin-1 punctuation and symbols, × and ÷
    if (c >= 0x0300 && c <= 0x036F)
        return false; // combining accents
    if ((c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F) || (c >= 0xFF00 && c <= 0xFF0F)
        || c >= 0x1F000)
        return false; // punctuation, currency, arrows, symbols, emoji
    return ! isSpace (c) && ! isNumber (c);
}

// Code points -> UTF-8 bytes.
static std::string toUtf8 (const std::u32string& text)
{
    std::string out;
    for (char32_t c : text)
    {
        if (c < 0x80)
        {
            out += (char) c;
        }
        else if (c < 0x800)
        {
            out += (char) (0xC0 | (c >> 6));
            out += (char) (0x80 | (c & 0x3F));
        }
        else if (c < 0x10000)
        {
            out += (char) (0xE0 | (c >> 12));
            out += (char) (0x80 | ((c >> 6) & 0x3F));
            out += (char) (0x80 | (c & 0x3F));
        }
        else
        {
            out += (char) (0xF0 | (c >> 18));
            out += (char) (0x80 | ((c >> 12) & 0x3F));
            out += (char) (0x80 | ((c >> 6) & 0x3F));
            out += (char) (0x80 | (c & 0x3F));
        }
    }
    return out;
}

// Reads vocab.json, one flat object of 50265 "token": id pairs, e.g. {"<s>": 0, "Ġsound": 2369, ...}.
// A small reader of our own: juce::JSON gets very slow with this many keys (20 s instead of 0.1 s).
static bool readVocabulary (const juce::File& file, std::unordered_map<std::string, int>& vocabulary)
{
    juce::MemoryBlock data;
    if (! file.loadFileAsData (data))
        return false;

    const char* text = (const char*) data.getData();
    size_t size = data.getSize();
    size_t i = 0;
    vocabulary.clear();

    while (i < size)
    {
        // find the next key's opening quote
        while (i < size && text[i] != '"')
            ++i;
        if (i >= size)
            break;
        ++i;

        // the key, with JSON escapes: \" \\ \/ and \uXXXX (two of them for characters above U+FFFF)
        std::string plain;
        while (i < size && text[i] != '"')
        {
            if (text[i] == '\\' && i + 1 < size)
            {
                char escaped = text[i + 1];
                if (escaped == 'u' && i + 5 < size)
                {
                    char32_t code = (char32_t) std::stoul (std::string (text + i + 2, 4), nullptr, 16);
                    i += 6;
                    if (code >= 0xD800 && code <= 0xDBFF && i + 5 < size && text[i] == '\\' && text[i + 1] == 'u')
                    {
                        char32_t low = (char32_t) std::stoul (std::string (text + i + 2, 4), nullptr, 16);
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                        i += 6;
                    }
                    plain += toUtf8 (std::u32string (1, code));
                }
                else
                {
                    plain += (escaped == 'n') ? '\n' : (escaped == 't') ? '\t' : (escaped == 'r') ? '\r' : escaped;
                    i += 2;
                }
            }
            else
            {
                plain += text[i]; // UTF-8 bytes are copied as they are
                ++i;
            }
        }
        ++i; // closing quote

        // the colon and the id
        while (i < size && (text[i] == ':' || text[i] == ' '))
            ++i;
        int id = 0;
        while (i < size && text[i] >= '0' && text[i] <= '9')
        {
            id = id * 10 + (text[i] - '0');
            ++i;
        }
        vocabulary[plain] = id;
    }
    return vocabulary.size() > 50000;
}

//==============================================================================

bool Tokenizer::load (const juce::File& encoderFolder, juce::String& error)
{
    if (! readVocabulary (encoderFolder.getChildFile ("vocab.json"), vocabulary))
    {
        error = "cannot read vocab.json in " + encoderFolder.getFullPathName();
        return false;
    }

    // merges.txt: a "#version" line, then one merge per line, most common first: "Ġ t"
    juce::StringArray lines;
    encoderFolder.getChildFile ("merges.txt").readLines (lines);
    if (lines.size() < 2)
    {
        error = "cannot read merges.txt in " + encoderFolder.getFullPathName();
        return false;
    }
    mergeRank.clear();
    int rank = 0;
    for (int i = 1; i < lines.size(); ++i)
    {
        if (lines[i].isEmpty())
            continue;
        mergeRank[lines[i].toStdString()] = rank;
        ++rank;
    }

    // Step 2's byte -> character table (GPT-2's bytes_to_unicode): printable bytes keep their
    // own character, the other 68 bytes get the characters 256, 257, ... (so a space is "Ġ").
    int nextUnused = 256;
    for (int b = 0; b < 256; ++b)
    {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        char32_t character = printable ? (char32_t) b : (char32_t) nextUnused++;
        byteToCharacter[b] = toUtf8 (std::u32string (1, character));
    }

    return true;
}

// Step 1, GPT-2's pre-tokenizer. The rule, tried in this order at each position:
//   's 't 're 've 'm 'll 'd  |  optional space + letters  |  optional space + numbers
//   |  optional space + other symbols  |  spaces not followed by text  |  spaces
std::vector<std::string> Tokenizer::splitIntoPieces (const juce::String& text) const
{
    std::u32string s;
    juce::CharPointer_UTF8 p = text.getCharPointer();
    while (! p.isEmpty())
        s += (char32_t) p.getAndAdvance();

    std::vector<std::string> pieces;
    size_t n = s.size();
    size_t i = 0;

    while (i < n)
    {
        size_t end = i;

        // contractions
        if (s[i] == '\'' && i + 1 < n)
        {
            char32_t a = s[i + 1];
            char32_t b = i + 2 < n ? s[i + 2] : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd')
                end = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
                end = i + 3;
        }

        // optional space, then a run of letters, numbers or other symbols
        if (end == i)
        {
            size_t j = (s[i] == ' ') ? i + 1 : i;
            if (j < n)
            {
                if (isLetter (s[j]))
                {
                    while (j < n && isLetter (s[j]))
                        ++j;
                    end = j;
                }
                else if (isNumber (s[j]))
                {
                    while (j < n && isNumber (s[j]))
                        ++j;
                    end = j;
                }
                else if (! isSpace (s[j]))
                {
                    while (j < n && ! isSpace (s[j]) && ! isLetter (s[j])
                           && ! isNumber (s[j]))
                        ++j;
                    end = j;
                }
            }
        }

        // spaces: all of them at the end of the text, otherwise leave the last one for the next word
        if (end == i)
        {
            size_t j = i;
            while (j < n && isSpace (s[j]))
                ++j;

            if (j == n || j - i == 1)
                end = j;
            else
                end = j - 1;
        }

        pieces.push_back (toUtf8 (s.substr (i, end - i)));
        i = end;
    }

    return pieces;
}

// Step 3: start with single characters, then keep merging the neighbouring pair with the
// lowest rank in merges.txt, until no pair is in the list.
std::vector<std::string> Tokenizer::bytePairMerge (const std::string& piece) const
{
    // step 2: bytes -> printable characters, one symbol each
    std::vector<std::string> symbols;
    for (char byte : piece)
        symbols.push_back (byteToCharacter[(unsigned char) byte]);

    while (symbols.size() > 1)
    {
        int bestRank = -1;
        size_t bestIndex = 0;
        for (size_t k = 0; k + 1 < symbols.size(); ++k)
        {
            auto found = mergeRank.find (symbols[k] + " " + symbols[k + 1]);
            if (found != mergeRank.end() && (bestRank < 0 || found->second < bestRank))
            {
                bestRank = found->second;
                bestIndex = k;
            }
        }
        if (bestRank < 0)
            break;

        // merge every occurrence of that pair, left to right
        std::string first = symbols[bestIndex];
        std::string second = symbols[bestIndex + 1];
        std::vector<std::string> merged;
        size_t k = 0;
        while (k < symbols.size())
        {
            if (k + 1 < symbols.size() && symbols[k] == first && symbols[k + 1] == second)
            {
                merged.push_back (first + second);
                k += 2;
            }
            else
            {
                merged.push_back (symbols[k]);
                k += 1;
            }
        }
        symbols = merged;
    }

    return symbols;
}

std::vector<long long> Tokenizer::encode (const juce::String& text) const
{
    std::vector<long long> ids;
    ids.push_back (START_TOKEN);

    for (const std::string& piece : splitIntoPieces (text))
    {
        for (const std::string& symbol : bytePairMerge (piece))
        {
            auto found = vocabulary.find (symbol);
            if (found != vocabulary.end())
                ids.push_back (found->second);
        }
    }

    if (ids.size() > (size_t) MAX_TOKENS - 1)
        ids.resize ((size_t) MAX_TOKENS - 1);
    ids.push_back (END_TOKEN);
    return ids;
}
