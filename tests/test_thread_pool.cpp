#include <atomic>
#include <chrono>

#include "test.h"
#include "thread_pool.h"

static void body() {
  for (const int threads : {1, 2, 3, 8}) {
    pllm::ThreadPool pool(threads);
    CHECK(pool.size() == threads);
    // Many short jobs of changing size: every task must run exactly once.
    std::vector<int> count(100);
    std::vector<std::atomic<int>> in_use(static_cast<std::size_t>(threads));
    for (int job = 0; job < (test::kFewer ? 500 : 5000); ++job) {
      const int tasks = job % 101;
      pool.run(tasks, [&](int i, int thread) {
        ++count[static_cast<std::size_t>(i)];
        if (in_use[static_cast<std::size_t>(thread)].exchange(1) != 0) test::fail(__FILE__, __LINE__, "two tasks share a thread number");
        in_use[static_cast<std::size_t>(thread)] = 0;
      });
      for (int i = 0; i < 100; ++i) CHECK(count[static_cast<std::size_t>(i)] == (i < tasks));
      std::fill(count.begin(), count.end(), 0);
      if (job % 250 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));  // lets the workers fall asleep
    }
  }
  CHECK(test::throws([] { pllm::ThreadPool pool(0); }));
  CHECK(pllm::ThreadPool::default_size() >= 1);
}
TEST_MAIN(body)
