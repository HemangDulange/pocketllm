#include "thread_pool.h"

#include <algorithm>

#include "error.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace pllm {
namespace {

void pause() {
#if defined(__x86_64__)
  _mm_pause();
#endif
}

// Jobs follow each other within microseconds while the model runs, so waiting threads first watch
// the variable for a moment. Going to sleep and waking up would take longer than most jobs.
template <class Done>
bool spin_until(const Done& done) {
  for (int i = 0; i < 4000; ++i) {
    if (done()) return true;
    pause();
  }
  // If there are more threads than processors, let the others run.
  for (int i = 0; i < 20; ++i) {
    if (done()) return true;
    std::this_thread::yield();
  }
  return false;
}

}  // namespace

int ThreadPool::default_size() {
#ifdef __EMSCRIPTEN__
  return 1;  // built without threads, because web hosts like GitHub Pages cannot send the headers they need
#endif
  return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
}

ThreadPool::ThreadPool(int threads) {
  if (threads < 1 || threads > 64) throw Error("the number of threads must be between 1 and 64");
  for (int i = 1; i < threads; ++i) workers_.emplace_back([this, i] { work(i); });
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
    ++generation_;
  }
  wake_.notify_all();
  for (std::thread& t : workers_) t.join();
}

void ThreadPool::take_tasks(int thread) {
  for (int i = next_.fetch_add(1, std::memory_order_relaxed); i < job_.tasks; i = next_.fetch_add(1, std::memory_order_relaxed)) job_.call(job_.body, i, thread);
}

void ThreadPool::start(const Job& job) {
  job_ = job;
  next_.store(0, std::memory_order_relaxed);
  busy_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
  {
    // The lock makes sure that no worker falls asleep between checking generation_ and waiting.
    const std::lock_guard lock(mutex_);
    generation_.fetch_add(1, std::memory_order_release);
  }
  wake_.notify_all();
  take_tasks(0);
  const auto finished = [&] { return busy_.load(std::memory_order_acquire) == 0; };
  while (!spin_until(finished)) {
  }
}

void ThreadPool::work(int thread) {
  std::uint32_t seen = 0;
  while (true) {
    const auto changed = [&] { return generation_.load(std::memory_order_acquire) != seen; };
    if (!spin_until(changed)) {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, changed);
    }
    ++seen;
    if (stop_) return;
    take_tasks(thread);
    busy_.fetch_sub(1, std::memory_order_release);
  }
}

}  // namespace pllm
