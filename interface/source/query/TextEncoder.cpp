#include "TextEncoder.h"

#include <onnxruntime_cxx_api.h>

TextEncoder::TextEncoder()
{
}

TextEncoder::~TextEncoder()
{
}

bool TextEncoder::load (const juce::File& encoderFolder, juce::String& error)
{
    juce::File modelFile = encoderFolder.getChildFile ("text_model.onnx");
    if (! modelFile.existsAsFile())
    {
        error = "no text model at " + modelFile.getFullPathName();
        return false;
    }

    // ONNX Runtime reports errors by throwing Ort::Exception
    try
    {
        env = std::make_unique<Ort::Env> (ORT_LOGGING_LEVEL_WARNING, "aneq");

        Ort::SessionOptions options;
        options.SetIntraOpNumThreads (2); // leave the other cores to the DAW
        options.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);

        session = std::make_unique<Ort::Session> (*env, modelFile.getFullPathName().toRawUTF8(), options);
    }
    catch (const Ort::Exception& e)
    {
        error = juce::String ("cannot load the text model: ") + e.what();
        session.reset();
        return false;
    }
    return true;
}

std::vector<float> TextEncoder::embed (const std::vector<long long>& tokenIds, juce::String& error)
{
    std::vector<float> embedding;
    if (session == nullptr)
    {
        error = "the text model is not loaded";
        return embedding;
    }

    try
    {
        // Two inputs of shape [1, tokens]: the ids, and an attention mask of ones (every token is real).
        std::vector<int64_t> ids (tokenIds.begin(), tokenIds.end());
        std::vector<int64_t> mask (ids.size(), 1);
        std::vector<int64_t> shape = { 1, (int64_t) ids.size() };

        Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        inputs.push_back (Ort::Value::CreateTensor<int64_t> (memory, ids.data(), ids.size(), shape.data(), shape.size()));
        inputs.push_back (Ort::Value::CreateTensor<int64_t> (memory, mask.data(), mask.size(), shape.data(), shape.size()));

        const char* inputNames[] = { "input_ids", "attention_mask" };
        const char* outputNames[] = { "text_embeds" };

        std::vector<Ort::Value> outputs = session->Run (Ort::RunOptions { nullptr },
            inputNames, inputs.data(), inputs.size(), outputNames, 1);

        // Output shape [1, 512]
        const float* data = outputs[0].GetTensorData<float>();
        size_t size = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        embedding.assign (data, data + size);
    }
    catch (const Ort::Exception& e)
    {
        error = juce::String ("the text model failed: ") + e.what();
        embedding.clear();
    }
    return embedding;
}
