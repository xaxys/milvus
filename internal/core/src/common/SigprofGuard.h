// Copyright (C) 2019-2020 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License

#pragma once

#include <signal.h>

#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "folly/Executor.h"
#include "folly/executors/thread_factory/NamedThreadFactory.h"
#include "folly/executors/thread_factory/ThreadFactory.h"

namespace milvus {

// Go profiles C threads with the process-wide CPU profiling timer: SIGPROF is
// delivered to whichever thread is running, and the Go runtime answers it on the
// interrupted thread by walking the native stack with libgcc's
// _Unwind_Backtrace. A frame without usable unwind information makes that walk
// read a bogus address and takes the whole process down; the Go project closed
// the corresponding report as unfixable from its side (golang/go#31758).
//
// Continuous profilers scrape /debug/pprof/profile, so the timer keeps firing on
// a busy node and a long native load workload eventually gets sampled inside
// such a frame. Native workers therefore keep SIGPROF blocked for their whole
// lifetime: the Go runtime keeps sampling every thread it schedules, the
// profiler no longer sees native frames, and no unwinder ever runs on a native
// stack.
inline void
BlockSigprofInCurrentThread() {
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGPROF);
    // Failure leaves the mask untouched; the worker then stays sampleable.
    pthread_sigmask(SIG_BLOCK, &blocked, nullptr);
}

// Blocks SIGPROF for the current thread until the guard goes out of scope, then
// restores the previous mask. Threads started inside the scope inherit the
// blocked mask, which is how a pool built from a Go thread keeps the profiler
// out of its workers.
class ScopedSigprofBlock {
 public:
    ScopedSigprofBlock() {
        sigset_t blocked;
        sigemptyset(&blocked);
        sigaddset(&blocked, SIGPROF);
        active_ = pthread_sigmask(SIG_BLOCK, &blocked, &previous_) == 0;
    }

    ~ScopedSigprofBlock() {
        if (active_) {
            pthread_sigmask(SIG_SETMASK, &previous_, nullptr);
        }
    }

    ScopedSigprofBlock(const ScopedSigprofBlock&) = delete;
    ScopedSigprofBlock& operator=(const ScopedSigprofBlock&) = delete;

 private:
    sigset_t previous_{};
    bool active_{false};
};

// Decorates a thread factory so every worker blocks SIGPROF before it runs the
// task body, keeping priority and naming behavior of the wrapped factory.
class SigprofBlockingThreadFactory final : public folly::ThreadFactory {
 public:
    explicit SigprofBlockingThreadFactory(
        std::shared_ptr<folly::ThreadFactory> factory)
        : factory_(std::move(factory)) {
    }

    std::thread
    newThread(folly::Func&& func) override {
        return factory_->newThread([func = std::move(func)]() mutable {
            BlockSigprofInCurrentThread();
            func();
        });
    }

    const std::string&
    getNamePrefix() const override {
        return factory_->getNamePrefix();
    }

 private:
    std::shared_ptr<folly::ThreadFactory> factory_;
};

inline std::shared_ptr<folly::ThreadFactory>
WithSigprofBlocked(std::shared_ptr<folly::ThreadFactory> factory) {
    return std::make_shared<SigprofBlockingThreadFactory>(std::move(factory));
}

// Named factory whose workers keep SIGPROF blocked; the name prefix is kept so
// existing thread listings and dumps still identify the pool.
inline std::shared_ptr<folly::ThreadFactory>
MakeSigprofBlockedThreadFactory(std::string name) {
    return WithSigprofBlocked(
        std::make_shared<folly::NamedThreadFactory>(std::move(name)));
}

}  // namespace milvus
