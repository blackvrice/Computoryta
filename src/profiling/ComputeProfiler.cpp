// ComputeProfiler
#include <algorithm>
#include <format>
#include <map>

#include <computoryta/profiling/ComputeProfiler.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

void ComputeProfiler::record(ProfileRecord record) {
    std::lock_guard lock(m_mutex);
    m_records.push_back(std::move(record));
}

std::vector<ProfileRecord> ComputeProfiler::records() const {
    std::lock_guard lock(m_mutex);
    return m_records;
}

void ComputeProfiler::clear() {
    std::lock_guard lock(m_mutex);
    m_records.clear();
}

std::vector<ProfileSummary> ComputeProfiler::summary() const {
    std::lock_guard lock(m_mutex);
    std::map<std::string, ProfileSummary> byName;
    std::map<std::string, std::pair<u64, u64>> gpu; // 합, 수
    std::map<std::string, std::pair<u64, u64>> volume; // 원소, 바이트
    for (const auto& r : m_records) {
        auto& s = byName[r.name];
        if (s.count == 0) {
            s.name = r.name;
            s.minNs = r.totalNs;
            s.maxNs = r.totalNs;
        }
        ++s.count;
        s.totalNs += r.totalNs;
        s.minNs = std::min(s.minNs, r.totalNs);
        s.maxNs = std::max(s.maxNs, r.totalNs);
        s.kernelCount += r.kernelCount;
        if (r.gpuNs) {
            gpu[r.name].first += *r.gpuNs;
            gpu[r.name].second += 1;
        }
        volume[r.name].first += r.elements;
        volume[r.name].second += r.bytes;
    }
    std::vector<ProfileSummary> out;
    out.reserve(byName.size());
    for (auto& [name, s] : byName) {
        s.averageNs = static_cast<f64>(s.totalNs) / static_cast<f64>(s.count);
        if (auto it = gpu.find(name); it != gpu.end() && it->second.second > 0) {
            s.averageGpuNs = static_cast<f64>(it->second.first) / static_cast<f64>(it->second.second);
        }
        const f64 seconds = static_cast<f64>(s.totalNs) * 1e-9;
        if (seconds > 0.0) {
            s.elementsPerSecond = static_cast<f64>(volume[name].first) / seconds;
            s.bytesPerSecond = static_cast<f64>(volume[name].second) / seconds;
        }
        out.push_back(std::move(s));
    }
    return out;
}

std::string ComputeProfiler::toCsv() const {
    std::string csv = "name,backend,simd,total_ns,cpu_ns,gpu_ns,queue_wait_ns,transfer_bytes,elements,bytes,kernels\n";
    std::lock_guard lock(m_mutex);
    for (const auto& r : m_records) {
        csv += std::format("{},{},{},{},{},{},{},{},{},{},{}\n", r.name, toString(r.backend), r.simd ? toString(*r.simd) : "",
            r.totalNs, r.cpuNs, r.gpuNs ? std::to_string(*r.gpuNs) : std::string(), r.queueWaitNs, r.transferBytes, r.elements, r.bytes,
            r.kernelCount);
    }
    return csv;
}

#if COMPUTORYTA_PROFILING_ENABLED
void profileSubmission(ComputeProfiler* profiler, std::string name, const ComputeEvent& event, ProfileTags tags) {
    if (profiler == nullptr || !event.valid()) {
        return;
    }
    ComputeEvent ev = event;
    event.onComplete([profiler, name = std::move(name), tags, ev](const Status&) {
        ProfileRecord r;
        r.name = name;
        r.backend = tags.backend;
        r.simd = tags.simd;
        r.elements = tags.elements;
        r.bytes = tags.bytes;
        if (auto t = ev.timings()) {
            r.totalNs = t->totalNs;
            r.cpuNs = t->executionNs;
            r.gpuNs = t->deviceNs;
            r.queueWaitNs = t->queueWaitNs;
            r.transferBytes = t->bytesUploaded + t->bytesDownloaded;
            r.kernelCount = t->dispatchCount;
        }
        profiler->record(std::move(r));
    });
}
#endif

COMPUTORYTA_NAMESPACE_END
