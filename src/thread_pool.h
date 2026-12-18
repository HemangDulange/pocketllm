#pragma once
// A fixed set of threads that split up one loop at a time.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace pllm {

class ThreadPool {
 public:
  // `threads` includes the calling thread, so 1 means no extra threads.
  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // Calls body(task, thread) for every task in [0, tasks) and returns when all are done. Tasks are
  // handed out one by one, so a thread that is held up by another program just does fewer of them.
  // The body must not throw.
  template <class Body>
  void run(int tasks, const Body& body) {
    if (workers_.empty() || tasks <= 1) {
      for (int i = 0; i < tasks; ++i) body(i, 0);
      return;
    }
    start({[](const void* b, int task, int thread) { (*static_cast<const Body*>(b))(task, thread); }, &body, tasks});
  }

  // One thread per processor, but at most 8: more do not help models of this size.
  static int default_size();

 private:
  struct Job {
    void (*call)(const void*, int, int) = nullptr;
    const void* body = nullptr;
    int tasks = 0;
  };
  void start(const Job& job);
  void work(int thread);
  void take_tasks(int thread);

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  Job job_;
  std::atomic<std::uint32_t> generation_ = 0;  // increases with every job
  std::atomic<int> next_ = 0;                  // the next task to hand out
  std::atomic<int> busy_ = 0;                  // workers that have not finished the current job
  std::atomic<bool> stop_ = false;
};

}  // namespace pllm
