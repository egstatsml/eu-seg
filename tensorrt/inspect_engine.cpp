#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <string>

#include "NvInfer.h"

using namespace nvinfer1;

class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kINFO)
            std::cout << msg << std::endl;
    }
};

int main(int argc, char** argv)
{
    Logger logger;

   if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <engine.plan>" << std::endl;
        return 1;
    }

    const char* engine_path = argv[1];

    std::ifstream file(engine_path, std::ios::binary);
    if (!file)
    {
        std::cerr << "Failed to open "
                  << engine_path << std::endl;
        return 1;
    }

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> data(size);
    file.read(data.data(), size);

    auto runtime = std::unique_ptr<IRuntime>(
        createInferRuntime(logger));

    auto engine = std::unique_ptr<ICudaEngine>(
        runtime->deserializeCudaEngine(data.data(), size));

    auto inspector = std::unique_ptr<IEngineInspector>(
        engine->createEngineInspector());

    std::cout
        << inspector->getEngineInformation(
               LayerInformationFormat::kJSON)
        << std::endl;

    return 0;
}
