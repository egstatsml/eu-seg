// inspect_layer_precision.cpp
//
// Walks every layer of a serialized TensorRT 8.4 engine and prints the
// precision (data type / tensor format) of each layer's inputs and outputs.
//
// Build (adjust paths to your TensorRT / CUDA install):
//   g++ -std=c++14 -O2 inspect_layer_precision.cpp -o inspect_layer_precision \
//       -I/usr/local/TensorRT-8.4/include -I/usr/local/cuda/include \
//       -L/usr/local/TensorRT-8.4/lib -L/usr/local/cuda/lib64 \
//       -lnvinfer -lnvinfer_plugin -lcudart
//
// Usage:
//   ./inspect_layer_precision model.engine            # table view
//   ./inspect_layer_precision model.engine --json     # also dump raw per-layer JSON
//
// IMPORTANT: Per-layer precision is only recorded in the engine if it was built
// with detailed profiling verbosity:
//   C++:     config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
//   Python:  config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
//   trtexec: --profilingVerbosity=detailed
// The TensorRT 8.4 default (kLAYER_NAMES_ONLY) stores only layer names.

#include <NvInfer.h>
#include <NvInferPlugin.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace nvinfer1;

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------
class Logger : public ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TRT] " << msg << std::endl;
    }
};

// TensorRT 8.x objects can be released with plain delete.
template <typename T>
struct TrtDeleter
{
    void operator()(T* obj) const { delete obj; }
};
template <typename T>
using TrtUniquePtr = std::unique_ptr<T, TrtDeleter<T>>;

// ---------------------------------------------------------------------------
// Minimal JSON helpers (avoids a third-party JSON dependency).
// ---------------------------------------------------------------------------

// Returns the string value for the first occurrence of "key":"value" at or
// after `from`. Sets `pos` to just past the value. Returns "" if not found.
static std::string findStringValue(const std::string& json, const std::string& key,
                                   size_t from, size_t* pos = nullptr)
{
    const std::string pattern = "\"" + key + "\"";
    size_t k = json.find(pattern, from);
    if (k == std::string::npos)
        return "";
    size_t colon = json.find(':', k + pattern.size());
    if (colon == std::string::npos)
        return "";
    size_t q1 = json.find('"', colon + 1);
    if (q1 == std::string::npos)
        return "";
    std::string out;
    size_t i = q1 + 1;
    for (; i < json.size(); ++i)
    {
        if (json[i] == '\\' && i + 1 < json.size())
        {
            out += json[++i];
            continue;
        }
        if (json[i] == '"')
            break;
        out += json[i];
    }
    if (pos)
        *pos = i + 1;
    return out;
}

// Returns the substring for the JSON array that follows "key": [ ... ].
static std::string findArray(const std::string& json, const std::string& key)
{
    const std::string pattern = "\"" + key + "\"";
    size_t k = json.find(pattern);
    if (k == std::string::npos)
        return "";
    size_t start = json.find('[', k + pattern.size());
    if (start == std::string::npos)
        return "";
    int depth = 0;
    bool inStr = false;
    for (size_t i = start; i < json.size(); ++i)
    {
        char c = json[i];
        if (inStr)
        {
            if (c == '\\')
                ++i;
            else if (c == '"')
                inStr = false;
            continue;
        }
        if (c == '"')
            inStr = true;
        else if (c == '[')
            ++depth;
        else if (c == ']' && --depth == 0)
            return json.substr(start, i - start + 1);
    }
    return "";
}

// Collects every "Format/Datatype" value within a JSON fragment.
static std::vector<std::string> collectFormats(const std::string& fragment)
{
    std::vector<std::string> formats;
    size_t pos = 0;
    while (true)
    {
        size_t next = 0;
        std::string v = findStringValue(fragment, "Format/Datatype", pos, &next);
        if (v.empty())
            break;
        formats.push_back(v);
        pos = next;
    }
    return formats;
}

// Maps TensorRT's descriptive format string to a short precision tag, e.g.
// "Row major linear FP32"                                  -> FP32
// "Channel major FP16 format where channel % 8 == 0"       -> FP16
// "Thirty-two wide channel vectorized row major Int8 format" -> INT8
static std::string precisionTag(const std::string& format)
{
    std::string f = format;
    std::transform(f.begin(), f.end(), f.begin(), ::toupper);
    if (f.find("FP32") != std::string::npos || f.find("FLOAT") != std::string::npos)
        return "FP32";
    if (f.find("FP16") != std::string::npos || f.find("HALF") != std::string::npos)
        return "FP16";
    if (f.find("INT8") != std::string::npos)
        return "INT8";
    if (f.find("INT32") != std::string::npos)
        return "INT32";
    if (f.find("BOOL") != std::string::npos)
        return "BOOL";
    if (f.find("UINT8") != std::string::npos)
        return "UINT8";
    return "?";
}

static std::string joinTags(const std::vector<std::string>& formats)
{
    if (formats.empty())
        return "-";
    std::set<std::string> uniq;
    for (const auto& f : formats)
        uniq.insert(precisionTag(f));
    std::string out;
    for (const auto& t : uniq)
        out += (out.empty() ? "" : "/") + t;
    return out;
}

static std::vector<char> readFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        return {};
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    file.read(buffer.data(), size);
    return buffer;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <model.engine> [--json]" << std::endl;
        return 1;
    }
    const std::string enginePath = argv[1];
    const bool dumpJson = (argc > 2 && std::string(argv[2]) == "--json");

    Logger logger;

    // Register the built-in plugins in case the engine uses any.
    initLibNvInferPlugins(&logger, "");

    std::vector<char> engineData = readFile(enginePath);
    if (engineData.empty())
    {
        std::cerr << "Failed to read engine file: " << enginePath << std::endl;
        return 1;
    }

    TrtUniquePtr<IRuntime> runtime{createInferRuntime(logger)};
    if (!runtime)
    {
        std::cerr << "Failed to create TensorRT runtime." << std::endl;
        return 1;
    }

    TrtUniquePtr<ICudaEngine> engine{
        runtime->deserializeCudaEngine(engineData.data(), engineData.size())};
    if (!engine)
    {
        std::cerr << "Failed to deserialize engine. Was it built with the same "
                     "TensorRT version and on the same GPU type?"
                  << std::endl;
        return 1;
    }

    TrtUniquePtr<IEngineInspector> inspector{engine->createEngineInspector()};
    if (!inspector)
    {
        std::cerr << "Failed to create engine inspector." << std::endl;
        return 1;
    }

    // Optional: attaching an execution context lets the inspector report
    // the actual shapes for the context's chosen optimization profile.
    TrtUniquePtr<IExecutionContext> context{engine->createExecutionContext()};
    if (context)
        inspector->setExecutionContext(context.get());

    const int32_t nbLayers = engine->getNbLayers();
    std::cout << "Engine: " << enginePath << "\n"
              << "Layers: " << nbLayers << "\n\n";

    // Tensor-level I/O precisions (always available).
    std::cout << "Engine I/O bindings:\n";
    for (int32_t b = 0; b < engine->getNbBindings(); ++b)
    {
        static const char* dtypeNames[] = {"FP32", "FP16", "INT8", "INT32", "BOOL", "UINT8"};
        int32_t dt = static_cast<int32_t>(engine->getBindingDataType(b));
        std::cout << "  [" << (engine->bindingIsInput(b) ? "in " : "out") << "] "
                  << engine->getBindingName(b) << " : "
                  << (dt >= 0 && dt < 6 ? dtypeNames[dt] : "?") << " ("
                  << engine->getBindingFormatDesc(b) << ")\n";
    }
    std::cout << "\n";

    bool detailedAvailable = false;
    std::map<std::string, int> precisionCounts;

    const int idxW = 5, typeW = 22, inW = 12, outW = 12;
    std::cout << std::left << std::setw(idxW) << "#" << std::setw(typeW) << "LayerType"
              << std::setw(inW) << "InPrec" << std::setw(outW) << "OutPrec"
              << "Name\n";
    std::cout << std::string(idxW + typeW + inW + outW + 40, '-') << "\n";

    for (int32_t i = 0; i < nbLayers; ++i)
    {
        const char* info = inspector->getLayerInformation(i, LayerInformationFormat::kJSON);
        const std::string json = info ? info : "";

        std::string name = findStringValue(json, "Name", 0);
        std::string type = findStringValue(json, "LayerType", 0);
        std::vector<std::string> inFormats = collectFormats(findArray(json, "Inputs"));
        std::vector<std::string> outFormats = collectFormats(findArray(json, "Outputs"));

        if (!inFormats.empty() || !outFormats.empty())
            detailedAvailable = true;

        // With kLAYER_NAMES_ONLY the JSON is just a quoted name string.
        if (name.empty())
        {
            name = json;
            name.erase(std::remove(name.begin(), name.end(), '"'), name.end());
        }

        const std::string outTag = joinTags(outFormats);
        precisionCounts[outTag]++;

        std::cout << std::left << std::setw(idxW) << i
                  << std::setw(typeW) << (type.empty() ? "-" : type)
                  << std::setw(inW) << joinTags(inFormats)
                  << std::setw(outW) << outTag
                  << name << "\n";

        if (dumpJson)
            std::cout << "      " << json << "\n";
    }

    std::cout << "\nSummary (by layer output precision):\n";
    for (const auto& kv : precisionCounts)
        std::cout << "  " << std::setw(12) << kv.first << kv.second << " layer(s)\n";

    if (!detailedAvailable)
    {
        std::cerr << "\nWARNING: No per-layer precision information found in this engine.\n"
                     "It was most likely built with the default ProfilingVerbosity::kLAYER_NAMES_ONLY.\n"
                     "Rebuild it with detailed verbosity, e.g.:\n"
                     "  config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);\n"
                     "  or: trtexec --onnx=model.onnx --saveEngine=model.engine --profilingVerbosity=detailed\n";
        return 2;
    }

    return 0;
}
