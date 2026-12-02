#pragma once

// VISH (--fnfl-vision-host-cpus N): which cores the host image encoder is allowed to use.
//
// The mechanism is sched_setaffinity on the thread that starts the encode, for the duration of the encode, not
// an environment variable. This build's CPU backend is threaded with OpenMP (the pinned ggml has no pool of its
// own: ggml_backend_cpu_set_n_threads only stores a count, and the parallel work is `#pragma omp` in ggml-cpu),
// and libgomp reads OMP_PLACES / OMP_PROC_BIND when the library initialises, before main has a chance to set
// them. We learned that the hard way: an earlier version of this file exported OMP_PLACES at encoder-init time
// and the verification read-back showed every thread still allowed 0-15, with identical encode times at 4, 8
// and 16 cores asked for.
//
// Confining the calling thread is enough because an OpenMP team inherits the affinity of the thread that
// creates it. Restoring on the way out matters as much as confining: in the engine, the thread that drives an
// encode is the queue worker that steps every other slot, and leaving it pinned would tax decode even between
// images.
//
// Cores are chosen from /sys/devices/system/cpu topology, distinct physical cores before their SMT siblings,
// and intersected with the mask this thread is already allowed to run on -- a container that has already taken
// some cores away wins, and we say so in the note rather than failing the load. An operator who set placement
// themselves is not overridden: N = 0 (the default) does nothing at all.

#include <sched.h>

#include <cstdint>
#include <string>
#include <vector>

namespace fn::vision {
namespace host {

// Ask for N cores (0: nothing to do). `note` gets a one-line summary for the banner; `places` gets the CPU
// numbers to confine to. Never fails a load: a box without /sys topology just gets a note saying so.
void request_cores(int32_t n, std::string & note, std::vector<int> & places);

// Confine the calling thread to `places` for the lifetime of the scope, then put its mask back. n <= 0 or an
// empty place list is a no-op, which is what an unset --fnfl-vision-host-cpus looks like by the time a host
// encode runs. note() says what it did or why it did not; observed() is this thread's own mask read back from
// /proc while confined, which is the only proof the operator's number took effect.
class core_scope {
public:
    core_scope() = default;
    core_scope(int32_t n, const std::vector<int> & places);
    core_scope(const core_scope &)            = delete;
    core_scope & operator=(const core_scope &) = delete;
    ~core_scope();

    bool                 applied() const { return on_; }
    const std::string &  note() const { return note_; }
    const std::string &  observed() const { return seen_; }

private:
    cpu_set_t   saved_{};
    bool        on_ = false;
    std::string note_, seen_;
};

// Verification, not policy: the affinity mask of every thread in this process, as "tid 0-7,16" style rows.
// A caller that asked for cores can check whether any thread actually landed on them.
std::vector<std::string> observed_masks();

}  // namespace host
}  // namespace fn::vision
