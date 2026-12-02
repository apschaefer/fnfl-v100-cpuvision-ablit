// VISH (--fnfl-vision-host-cpus N): see host_affinity.h for what this does and for the two limits that make
// it a measured knob rather than a promise.
#include "fn/vision/host_affinity.h"


#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fn {
namespace vision {
namespace host {
namespace {

// "0-7,16,20-23" -> {0..7, 16, 20..23}. Anything unparsable yields an empty set, which callers treat as
// "no information", never as "nowhere to run".
std::set<int> parse_cpu_list(const std::string & s) {
    std::set<int> out;
    size_t        i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(unsigned(s[i]))) {
            ++i;
        }
        if (i >= s.size()) {
            break;
        }
        int lo = 0;
        while (i < s.size() && std::isdigit(unsigned(s[i]))) {
            lo = lo * 10 + (s[i++] - '0');
        }
        int hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && std::isdigit(unsigned(s[i]))) {
                hi = hi * 10 + (s[i++] - '0');
            }
        }
        for (int c = lo; c <= hi && c < 4096; ++c) {
            out.insert(c);
        }
    }
    return out;
}

std::string read_file(const char * path) {
    std::ifstream f(path);
    if (!f) {
        return std::string();
    }
    std::string line;
    std::getline(f, line);   // stream first, then the string: the other order is not a getline
    return line;
}

// The value of a "Field: value" line in a /proc file, or "" if the file or the field is missing.
std::string proc_field(const char * path, const char * field) {
    std::ifstream f(path);
    std::string   line;
    const size_t  n = std::strlen(field);
    while (std::getline(f, line)) {
        if (line.rfind(field, 0) == 0) {
            return line.size() > n ? line.substr(n) : std::string();
        }
    }
    return std::string();
}

// One entry per physical core we can actually run on: its (package, core) id and the lowest CPU number
// among its siblings, plus the rest of the siblings we are allowed to use.
struct core {
    int32_t pkg = 0, id = 0, primary = -1;
    std::vector<int> siblings;
};

}  // namespace

void request_cores(int32_t n, std::string & note, std::vector<int> & places) {
    note.clear();
    places.clear();
    if (n <= 0) {
        return;
    }
    if (const char * have = std::getenv("OMP_PLACES"); have != nullptr && have[0] != '\0') {
        note = "kept the environment's OMP_PLACES=";
        note += have;
        return;
    }
    const std::set<int> allowed = parse_cpu_list(proc_field("/proc/self/status", "Cpus_allowed_list:"));
    if (allowed.empty()) {
        note = "asked for ";
        note += std::to_string(n);
        note += " cores but could not read Cpus_allowed_list; threads go where the OS puts them";
        return;
    }

    // Distinct physical cores first: two threads on one core's two siblings do the work of about 1.15
    // cores, which is the difference between 8 and 16 threads on an 8-core box measuring slower, not faster.
    std::vector<core> cores;
    for (const int c : allowed) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        const std::string sib  = read_file((base + "thread_siblings_list").c_str());
        const std::string cid  = read_file((base + "core_id").c_str());
        const std::string pkg  = read_file((base + "physical_package_id").c_str());
        if (sib.empty() || cid.empty()) {
            note = "asked for ";
            note += std::to_string(n);
            note += " cores but /sys/devices/system/cpu topology is not readable here";
            return;
        }
        core one;
        one.id   = std::atoi(cid.c_str());
        one.pkg  = pkg.empty() ? 0 : std::atoi(pkg.c_str());
        one.primary = c;
        for (const int s : parse_cpu_list(sib)) {
            if (allowed.count(s)) {
                one.siblings.push_back(s);
            }
        }
        std::sort(one.siblings.begin(), one.siblings.end());
        bool same = false;
        for (auto & o : cores) {
            if (o.pkg == one.pkg && o.id == one.id) {
                same = true;
                break;
            }
        }
        if (!same) {
            cores.push_back(std::move(one));
        }
    }
    std::sort(cores.begin(), cores.end(), [](const core & a, const core & b) {
        return a.pkg != b.pkg ? a.pkg < b.pkg : a.id < b.id;
    });

    for (const core & c : cores) {
        if (int(places.size()) >= n) {
            break;
        }
        places.push_back(c.primary);
    }
    // More threads than whole cores: fill in the siblings we are allowed to use rather than stack threads.
    for (const core & c : cores) {
        if (int(places.size()) >= n) {
            break;
        }
        for (const int s : c.siblings) {
            if (s != c.primary && !std::count(places.begin(), places.end(), s)) {
                places.push_back(s);
                if (int(places.size()) >= n) {
                    break;
                }
            }
        }
    }
    std::sort(places.begin(), places.end());

    std::ostringstream list;
    for (size_t i = 0; i < places.size(); ++i) {
        list << (i ? "," : "") << places[i];
    }
    // No OMP_PLACES here: libgomp read its environment before this function could run, which is exactly how the
    // first version of this knob measured inert. The mask is applied by core_scope, on the encoding thread.
    note = "asked for ";
    note += std::to_string(places.size());
    note += " cores (";
    note += list.str();
    note += ") via sched_setaffinity on the encoding thread for the duration of each encode, restored after it; "
           "OpenMP worker threads inherit that mask";
}

std::vector<std::string> observed_masks() {
    std::vector<std::string> out;
    // /proc/self/task is a directory, not a file: an ifstream over it yields nothing, which is what this function
    // used to do — it printed "observed:" with no rows in a process that had eight worker threads alive.
    std::error_code             ec;
    std::vector<std::string>    tids;
    for (const auto & e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        std::string n = e.path().filename().string();
        if (!n.empty() && std::all_of(n.begin(), n.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; })) {
            tids.push_back(std::move(n));
        }
    }
    std::sort(tids.begin(), tids.end(), [](const std::string & a, const std::string & b) {
        return std::strtoull(a.c_str(), nullptr, 10) < std::strtoull(b.c_str(), nullptr, 10);
    });
    for (const auto & tid : tids) {
        const std::string path = "/proc/self/task/" + tid + "/status";
        const std::string m    = proc_field(path.c_str(), "Cpus_allowed_list:");
        if (!m.empty()) {
            out.push_back(tid + " " + m);
        }
        if (out.size() >= 96) {  // a 96-thread process is not the thing we are checking here
            break;
        }
    }
    return out;
}

core_scope::core_scope(int32_t n, const std::vector<int> & places) {
    if (n <= 0 || places.empty()) {
        return;  // --fnfl-vision-host-cpus unset: the thread keeps whatever the OS gave it
    }
    cpu_set_t want, allowed;
    CPU_ZERO(&want);
    CPU_ZERO(&allowed);
    for (const int c : places) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &want);
        }
    }
    if (CPU_COUNT(&want) == 0 || sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        note_ = "cores: could not read this thread's cpu mask";
        return;
    }
    CPU_AND(&want, &want, &allowed);  // a container that already took some cores away wins; we intersect, not fight
    if (CPU_COUNT(&want) == 0) {
        note_ = "cores: every requested core is outside this process's cpu mask";
        return;
    }
    saved_ = allowed;
    if (sched_setaffinity(0, sizeof(want), &want) != 0) {
        note_    = "cores: sched_setaffinity failed";
        return;
    }
    on_   = true;
    note_ = "confined the encoding thread to " + std::to_string(int(CPU_COUNT(&want))) + " cores";
    // Read our own mask back while confined. This is the only evidence that survives the OpenMP runtime
    // ignoring OMP_PLACES, and it is the number the load banner and the drive test print.
    const std::string tid = std::to_string(long(syscall(SYS_gettid)));
    seen_               = "tid " + tid + " -> " + proc_field(("/proc/self/task/" + tid + "/status").c_str(), "Cpus_allowed_list:");
}

core_scope::~core_scope() {
    if (on_) {
        // The encode is over. Hand the thread back: in the engine this is the queue worker that steps every
        // other slot, and a mask left behind here would tax decode between images.
        sched_setaffinity(0, sizeof(saved_), &saved_);
    }
}

}  // namespace host
}  // namespace vision
}  // namespace fn
