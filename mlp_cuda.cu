#include <cuda_runtime.h>
#include <libpq-fe.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

namespace {

constexpr int kInput = 3;
constexpr int kHidden1 = 16;
constexpr int kHidden2 = 12;
constexpr int kClasses = 4;
constexpr int kW1 = 0;
constexpr int kB1 = kW1 + kHidden1 * kInput;
constexpr int kW2 = kB1 + kHidden1;
constexpr int kB2 = kW2 + kHidden2 * kHidden1;
constexpr int kW3 = kB2 + kHidden2;
constexpr int kB3 = kW3 + kClasses * kHidden2;
constexpr int kParameterCount = kB3 + kClasses;
constexpr int kBatchSize = 128;
constexpr int kEpochs = 100;
constexpr float kLearningRate = 0.03F;

struct Example {
    std::array<float, kInput> features{};
    int label = 0;
};

struct Evaluation {
    int correct = 0;
    float mean_loss = 0.0F;
};

struct ResourceStats {
    double system_cpu_percent = 0.0;
    double process_cpu_percent = 0.0;
    double gpu_utilization_sum = 0.0;
    unsigned long long gpu_utilization_peak = 0;
    unsigned long long gpu_samples = 0;
    unsigned long long cpu_samples = 0;
};

class ResourceMonitor {
public:
    explicit ResourceMonitor(unsigned int gpu_index) {
        const nvmlReturn_t init_result = nvmlInit_v2();
        if (init_result != NVML_SUCCESS) {
            gpu_error_ = nvmlErrorString(init_result);
            return;
        }
        nvml_initialized_ = true;
        const nvmlReturn_t handle_result = nvmlDeviceGetHandleByIndex_v2(gpu_index, &gpu_);
        if (handle_result != NVML_SUCCESS) {
            gpu_error_ = nvmlErrorString(handle_result);
            return;
        }
        gpu_available_ = true;
    }

    ~ResourceMonitor() {
        stop();
        if (nvml_initialized_) {
            nvmlShutdown();
        }
    }

    ResourceMonitor(const ResourceMonitor&) = delete;
    ResourceMonitor& operator=(const ResourceMonitor&) = delete;

    void start() {
        stop_requested_.store(false);
        sampler_ = std::thread([this] {
            while (!stop_requested_.load()) {
                sample();
                std::unique_lock<std::mutex> lock(wait_mutex_);
                wait_condition_.wait_for(lock, std::chrono::milliseconds(200),
                                         [this] { return stop_requested_.load(); });
            }
            sample();
        });
    }

    void stop() {
        stop_requested_.store(true);
        wait_condition_.notify_all();
        if (sampler_.joinable()) {
            sampler_.join();
        }
    }

    bool gpu_available() const { return gpu_available_; }
    const std::string& gpu_error() const { return gpu_error_; }

    ResourceStats stats() const {
        ResourceStats result = stats_;
        if (stats_.cpu_samples != 0) {
            result.system_cpu_percent /= stats_.cpu_samples;
            result.process_cpu_percent /= stats_.cpu_samples;
        }
        if (stats_.gpu_samples != 0) {
            result.gpu_utilization_sum /= static_cast<double>(stats_.gpu_samples);
        }
        return result;
    }

private:
    static bool read_system_cpu(unsigned long long& total, unsigned long long& idle) {
        std::ifstream stat_file("/proc/stat");
        std::string cpu_label;
        unsigned long long user, nice, system, idle_ticks, iowait, irq, softirq, steal;
        if (!(stat_file >> cpu_label >> user >> nice >> system >> idle_ticks
                         >> iowait >> irq >> softirq >> steal)) {
            return false;
        }
        total = user + nice + system + idle_ticks + iowait + irq + softirq + steal;
        idle = idle_ticks + iowait;
        return true;
    }

    static double process_cpu_seconds() {
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0) {
            return 0.0;
        }
        return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1.0e6 +
               usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1.0e6;
    }

    void sample() {
        const auto now = std::chrono::steady_clock::now();
        unsigned long long total = 0, idle = 0;
        if (read_system_cpu(total, idle)) {
            const double process_seconds = process_cpu_seconds();
            if (has_previous_cpu_) {
                const unsigned long long total_delta = total - previous_total_;
                const unsigned long long idle_delta = idle - previous_idle_;
                const double elapsed = std::chrono::duration<double>(now - previous_time_).count();
                if (total_delta != 0 && elapsed > 0.0) {
                    stats_.system_cpu_percent +=
                        100.0 * (total_delta - idle_delta) / total_delta;
                    stats_.process_cpu_percent +=
                        100.0 * (process_seconds - previous_process_seconds_) / elapsed;
                    ++stats_.cpu_samples;
                }
            }
            previous_total_ = total;
            previous_idle_ = idle;
            previous_process_seconds_ = process_seconds;
            previous_time_ = now;
            has_previous_cpu_ = true;
        }

        if (gpu_available_) {
            nvmlUtilization_t utilization{};
            if (nvmlDeviceGetUtilizationRates(gpu_, &utilization) == NVML_SUCCESS) {
                stats_.gpu_utilization_sum += utilization.gpu;
                stats_.gpu_utilization_peak =
                    std::max<unsigned long long>(stats_.gpu_utilization_peak, utilization.gpu);
                ++stats_.gpu_samples;
            }
        }
    }

    nvmlDevice_t gpu_{};
    bool nvml_initialized_ = false;
    bool gpu_available_ = false;
    std::string gpu_error_;
    std::atomic<bool> stop_requested_{false};
    std::thread sampler_;
    std::mutex wait_mutex_;
    std::condition_variable wait_condition_;
    ResourceStats stats_;
    bool has_previous_cpu_ = false;
    unsigned long long previous_total_ = 0;
    unsigned long long previous_idle_ = 0;
    double previous_process_seconds_ = 0.0;
    std::chrono::steady_clock::time_point previous_time_{};
};

void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

std::string env_or_default(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return value == nullptr ? fallback : value;
}

std::vector<Example> load_examples() {
    const std::string host = env_or_default("PGHOST", "127.0.0.1");
    const std::string port = env_or_default("PGPORT", "5432");
    const std::string database = env_or_default("PGDATABASE", "network_logs");
    const std::string user = env_or_default("PGUSER", "app");
    const std::string password = env_or_default("PGPASSWORD", "");
    const char* keywords[] = {"host", "port", "dbname", "user", "password", "connect_timeout", nullptr};
    const char* values[] = {host.c_str(), port.c_str(), database.c_str(), user.c_str(),
                            password.c_str(), "5", nullptr};

    PGconn* connection = PQconnectdbParams(keywords, values, 0);
    if (PQstatus(connection) != CONNECTION_OK) {
        const std::string message = PQerrorMessage(connection);
        PQfinish(connection);
        throw std::runtime_error("Koneksi PostgreSQL gagal: " + message);
    }

    const char* query = R"SQL(
        SELECT
            CASE category
                WHEN 'normal' THEN 0
                WHEN 'ddos' THEN 1
                WHEN 'bruteforce' THEN 2
                WHEN 'exploit' THEN 3
            END AS label,
            destination_port,
            bytes_sent,
            CASE protocol WHEN 'TCP' THEN 1 ELSE 0 END AS protocol_tcp
        FROM network_log
        ORDER BY log_id
    )SQL";

    PGresult* result = PQexec(connection, query);
    if (PQresultStatus(result) != PGRES_TUPLES_OK) {
        const std::string message = PQerrorMessage(connection);
        PQclear(result);
        PQfinish(connection);
        throw std::runtime_error("Query dataset gagal: " + message);
    }

    std::vector<Example> examples;
    examples.reserve(static_cast<std::size_t>(PQntuples(result)));
    for (int row = 0; row < PQntuples(result); ++row) {
        Example example;
        example.label = std::stoi(PQgetvalue(result, row, 0));
        // Fitur: port dan jumlah byte diskalakan ke [0, 1], protokol di-encode 0/1.
        example.features = {
            std::stof(PQgetvalue(result, row, 1)) / 65535.0F,
            std::stof(PQgetvalue(result, row, 2)) / 65535.0F,
            std::stof(PQgetvalue(result, row, 3)),
        };
        examples.push_back(example);
    }

    PQclear(result);
    PQfinish(connection);

    if (examples.size() < 20) {
        throw std::runtime_error("Dataset terlalu kecil; diperlukan setidaknya 20 baris.");
    }
    return examples;
}

__device__ float relu(float value) {
    return value > 0.0F ? value : 0.0F;
}

__device__ float relu_derivative(float value) {
    return value > 0.0F ? 1.0F : 0.0F;
}

__device__ void forward(const float* input, const float* parameters,
                        float* hidden1, float* hidden2, float* logits) {
    for (int h = 0; h < kHidden1; ++h) {
        float value = parameters[kB1 + h];
        for (int i = 0; i < kInput; ++i) {
            value += parameters[kW1 + h * kInput + i] * input[i];
        }
        hidden1[h] = relu(value);
    }

    for (int h = 0; h < kHidden2; ++h) {
        float value = parameters[kB2 + h];
        for (int i = 0; i < kHidden1; ++i) {
            value += parameters[kW2 + h * kHidden1 + i] * hidden1[i];
        }
        hidden2[h] = relu(value);
    }

    for (int c = 0; c < kClasses; ++c) {
        float value = parameters[kB3 + c];
        for (int i = 0; i < kHidden2; ++i) {
            value += parameters[kW3 + c * kHidden2 + i] * hidden2[i];
        }
        logits[c] = value;
    }
}

__device__ void softmax(const float* logits, float* probabilities) {
    float max_logit = logits[0];
    for (int c = 1; c < kClasses; ++c) {
        max_logit = fmaxf(max_logit, logits[c]);
    }
    float sum = 0.0F;
    for (int c = 0; c < kClasses; ++c) {
        probabilities[c] = expf(logits[c] - max_logit);
        sum += probabilities[c];
    }
    for (int c = 0; c < kClasses; ++c) {
        probabilities[c] /= sum;
    }
}

__global__ void compute_gradients(const float* inputs, const int* labels,
                                 const float* parameters, int batch_count,
                                 float* per_example_gradients) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= batch_count) {
        return;
    }

    const float* input = inputs + sample * kInput;
    float hidden1[kHidden1], hidden2[kHidden2], logits[kClasses], probabilities[kClasses];
    forward(input, parameters, hidden1, hidden2, logits);
    softmax(logits, probabilities);

    float delta3[kClasses];
    for (int c = 0; c < kClasses; ++c) {
        delta3[c] = probabilities[c] - (c == labels[sample] ? 1.0F : 0.0F);
    }

    float delta2[kHidden2] = {};
    for (int h = 0; h < kHidden2; ++h) {
        for (int c = 0; c < kClasses; ++c) {
            delta2[h] += parameters[kW3 + c * kHidden2 + h] * delta3[c];
        }
        float pre_activation = parameters[kB2 + h];
        for (int i = 0; i < kHidden1; ++i) {
            pre_activation += parameters[kW2 + h * kHidden1 + i] * hidden1[i];
        }
        delta2[h] *= relu_derivative(pre_activation);
    }

    float delta1[kHidden1] = {};
    for (int h = 0; h < kHidden1; ++h) {
        for (int next = 0; next < kHidden2; ++next) {
            delta1[h] += parameters[kW2 + next * kHidden1 + h] * delta2[next];
        }
        float pre_activation = parameters[kB1 + h];
        for (int i = 0; i < kInput; ++i) {
            pre_activation += parameters[kW1 + h * kInput + i] * input[i];
        }
        delta1[h] *= relu_derivative(pre_activation);
    }

    float* gradient = per_example_gradients + sample * kParameterCount;
    for (int h = 0; h < kHidden1; ++h) {
        for (int i = 0; i < kInput; ++i) {
            gradient[kW1 + h * kInput + i] = delta1[h] * input[i];
        }
        gradient[kB1 + h] = delta1[h];
    }
    for (int h = 0; h < kHidden2; ++h) {
        for (int i = 0; i < kHidden1; ++i) {
            gradient[kW2 + h * kHidden1 + i] = delta2[h] * hidden1[i];
        }
        gradient[kB2 + h] = delta2[h];
    }
    for (int c = 0; c < kClasses; ++c) {
        for (int i = 0; i < kHidden2; ++i) {
            gradient[kW3 + c * kHidden2 + i] = delta3[c] * hidden2[i];
        }
        gradient[kB3 + c] = delta3[c];
    }
}

__global__ void apply_batch_update(float* parameters, const float* per_example_gradients,
                                   int batch_count, float learning_rate) {
    const int parameter = blockIdx.x * blockDim.x + threadIdx.x;
    if (parameter >= kParameterCount) {
        return;
    }
    float gradient_sum = 0.0F;
    for (int sample = 0; sample < batch_count; ++sample) {
        gradient_sum += per_example_gradients[sample * kParameterCount + parameter];
    }
    parameters[parameter] -= learning_rate * gradient_sum / batch_count;
}

__global__ void evaluate_model(const float* inputs, const int* labels,
                               const float* parameters, int count,
                               int* predictions, float* losses) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= count) {
        return;
    }

    float hidden1[kHidden1], hidden2[kHidden2], logits[kClasses], probabilities[kClasses];
    forward(inputs + sample * kInput, parameters, hidden1, hidden2, logits);
    softmax(logits, probabilities);

    int best = 0;
    for (int c = 1; c < kClasses; ++c) {
        if (probabilities[c] > probabilities[best]) {
            best = c;
        }
    }
    predictions[sample] = best;
    losses[sample] = -logf(fmaxf(probabilities[labels[sample]], 1.0e-7F));
}

Evaluation evaluate(const std::vector<Example>& examples, const std::vector<int>& indices,
                    const float* device_parameters) {
    const int count = static_cast<int>(indices.size());
    std::vector<float> host_inputs(static_cast<std::size_t>(count) * kInput);
    std::vector<int> host_labels(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const Example& example = examples[indices[static_cast<std::size_t>(i)]];
        std::copy(example.features.begin(), example.features.end(),
                  host_inputs.begin() + static_cast<std::size_t>(i) * kInput);
        host_labels[static_cast<std::size_t>(i)] = example.label;
    }

    float* device_inputs = nullptr;
    int* device_labels = nullptr;
    int* device_predictions = nullptr;
    float* device_losses = nullptr;
    check_cuda(cudaMalloc(&device_inputs, host_inputs.size() * sizeof(float)), "cudaMalloc inputs");
    check_cuda(cudaMalloc(&device_labels, host_labels.size() * sizeof(int)), "cudaMalloc labels");
    check_cuda(cudaMalloc(&device_predictions, host_labels.size() * sizeof(int)), "cudaMalloc predictions");
    check_cuda(cudaMalloc(&device_losses, host_labels.size() * sizeof(float)), "cudaMalloc losses");

    check_cuda(cudaMemcpy(device_inputs, host_inputs.data(), host_inputs.size() * sizeof(float), cudaMemcpyHostToDevice), "copy inputs");
    check_cuda(cudaMemcpy(device_labels, host_labels.data(), host_labels.size() * sizeof(int), cudaMemcpyHostToDevice), "copy labels");
    constexpr int threads = 128;
    evaluate_model<<<(count + threads - 1) / threads, threads>>>(
        device_inputs, device_labels, device_parameters, count, device_predictions, device_losses);
    check_cuda(cudaGetLastError(), "launch evaluate_model");

    std::vector<int> predictions(static_cast<std::size_t>(count));
    std::vector<float> losses(static_cast<std::size_t>(count));
    check_cuda(cudaMemcpy(predictions.data(), device_predictions, predictions.size() * sizeof(int), cudaMemcpyDeviceToHost), "copy predictions");
    check_cuda(cudaMemcpy(losses.data(), device_losses, losses.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy losses");

    Evaluation evaluation;
    for (int i = 0; i < count; ++i) {
        evaluation.correct += predictions[static_cast<std::size_t>(i)] == host_labels[static_cast<std::size_t>(i)];
        evaluation.mean_loss += losses[static_cast<std::size_t>(i)];
    }
    evaluation.mean_loss /= count;

    cudaFree(device_losses);
    cudaFree(device_predictions);
    cudaFree(device_labels);
    cudaFree(device_inputs);
    return evaluation;
}

}  // namespace

int main() {
    try {
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count == 0) {
            throw std::runtime_error("Tidak ada GPU CUDA yang terdeteksi.");
        }
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        std::cout << "GPU: " << properties.name << '\n';

        const std::vector<Example> examples = load_examples();
        std::cout << "Jumlah data dari network_log: " << examples.size() << '\n';

        std::vector<int> indices(examples.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::mt19937 rng(42);
        std::shuffle(indices.begin(), indices.end(), rng);
        const std::size_t train_count = examples.size() * 80 / 100;
        std::vector<int> train_indices(indices.begin(), indices.begin() + train_count);
        std::vector<int> test_indices(indices.begin() + train_count, indices.end());

        std::array<float, kParameterCount> initial_parameters{};
        std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
        auto initialize_layer = [&](int weight_offset, int bias_offset, int fan_in, int fan_out) {
            const float limit = std::sqrt(6.0F / (fan_in + fan_out));
            for (int i = 0; i < fan_in * fan_out; ++i) {
                initial_parameters[static_cast<std::size_t>(weight_offset + i)] = unit(rng) * limit;
            }
            for (int i = 0; i < fan_out; ++i) {
                initial_parameters[static_cast<std::size_t>(bias_offset + i)] = 0.0F;
            }
        };
        initialize_layer(kW1, kB1, kInput, kHidden1);
        initialize_layer(kW2, kB2, kHidden1, kHidden2);
        initialize_layer(kW3, kB3, kHidden2, kClasses);

        float* device_parameters = nullptr;
        check_cuda(cudaMalloc(&device_parameters, kParameterCount * sizeof(float)), "cudaMalloc parameters");
        check_cuda(cudaMemcpy(device_parameters, initial_parameters.data(),
                              kParameterCount * sizeof(float), cudaMemcpyHostToDevice), "copy parameters");

        std::vector<float> batch_inputs(static_cast<std::size_t>(kBatchSize) * kInput);
        std::vector<int> batch_labels(kBatchSize);
        float* device_batch_inputs = nullptr;
        int* device_batch_labels = nullptr;
        float* device_gradients = nullptr;
        check_cuda(cudaMalloc(&device_batch_inputs, batch_inputs.size() * sizeof(float)), "cudaMalloc batch inputs");
        check_cuda(cudaMalloc(&device_batch_labels, batch_labels.size() * sizeof(int)), "cudaMalloc batch labels");
        check_cuda(cudaMalloc(&device_gradients,
                              static_cast<std::size_t>(kBatchSize) * kParameterCount * sizeof(float)), "cudaMalloc gradients");

        std::cout << "MLP: " << kInput << " -> " << kHidden1 << " -> " << kHidden2
                  << " -> " << kClasses << ", train=" << train_indices.size()
                  << ", test=" << test_indices.size() << '\n';

        ResourceMonitor monitor(0);
        if (!monitor.gpu_available()) {
            std::cerr << "Peringatan: utilisasi GPU tidak tersedia melalui NVML: "
                      << monitor.gpu_error() << '\n';
        }
        const auto training_start = std::chrono::steady_clock::now();
        monitor.start();

        for (int epoch = 1; epoch <= kEpochs; ++epoch) {
            std::shuffle(train_indices.begin(), train_indices.end(), rng);
            for (std::size_t start = 0; start < train_indices.size(); start += kBatchSize) {
                const int batch_count = static_cast<int>(
                    std::min<std::size_t>(kBatchSize, train_indices.size() - start));
                for (int i = 0; i < batch_count; ++i) {
                    const Example& example = examples[static_cast<std::size_t>(
                        train_indices[start + static_cast<std::size_t>(i)])];
                    std::copy(example.features.begin(), example.features.end(),
                              batch_inputs.begin() + static_cast<std::size_t>(i) * kInput);
                    batch_labels[static_cast<std::size_t>(i)] = example.label;
                }

                check_cuda(cudaMemcpy(device_batch_inputs, batch_inputs.data(),
                                      static_cast<std::size_t>(batch_count) * kInput * sizeof(float), cudaMemcpyHostToDevice), "copy batch inputs");
                check_cuda(cudaMemcpy(device_batch_labels, batch_labels.data(),
                                      static_cast<std::size_t>(batch_count) * sizeof(int), cudaMemcpyHostToDevice), "copy batch labels");
                constexpr int threads = 128;
                compute_gradients<<<(batch_count + threads - 1) / threads, threads>>>(
                    device_batch_inputs, device_batch_labels, device_parameters,
                    batch_count, device_gradients);
                check_cuda(cudaGetLastError(), "launch compute_gradients");
                apply_batch_update<<<(kParameterCount + threads - 1) / threads, threads>>>(
                    device_parameters, device_gradients, batch_count, kLearningRate);
                check_cuda(cudaGetLastError(), "launch apply_batch_update");
            }

            if (epoch == 1 || epoch % 10 == 0 || epoch == kEpochs) {
                const Evaluation training = evaluate(examples, train_indices, device_parameters);
                std::cout << "Epoch " << epoch << '/' << kEpochs
                          << " | train loss=" << training.mean_loss
                          << " | train accuracy="
                          << (100.0F * training.correct / train_indices.size()) << "%\n";
            }
        }

        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize training");
        const auto training_end = std::chrono::steady_clock::now();
        monitor.stop();
        const double training_seconds =
            std::chrono::duration<double>(training_end - training_start).count();
        const ResourceStats resource_stats = monitor.stats();
        std::cout << std::fixed << std::setprecision(2)
                  << "Waktu training: " << training_seconds << " detik\n";
        if (resource_stats.cpu_samples != 0) {
            std::cout << "CPU sistem rata-rata: " << resource_stats.system_cpu_percent << "%\n"
                      << "CPU proses rata-rata (100% = 1 logical core): "
                      << resource_stats.process_cpu_percent << "%\n";
        } else {
            std::cout << "Utilisasi CPU: tidak tersedia\n";
        }
        if (resource_stats.gpu_samples != 0) {
            std::cout << "GPU rata-rata: " << resource_stats.gpu_utilization_sum << "%\n"
                      << "GPU puncak: " << resource_stats.gpu_utilization_peak << "%\n";
        } else {
            std::cout << "Utilisasi GPU: tidak tersedia (tidak ada sampel NVML)\n";
        }

        const Evaluation testing = evaluate(examples, test_indices, device_parameters);
        std::cout << "Test loss: " << testing.mean_loss << '\n'
                  << "Test accuracy: " << (100.0F * testing.correct / test_indices.size())
                  << "% (" << testing.correct << '/' << test_indices.size() << ")\n";

        cudaFree(device_gradients);
        cudaFree(device_batch_labels);
        cudaFree(device_batch_inputs);
        cudaFree(device_parameters);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
